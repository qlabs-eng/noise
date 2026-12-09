"""Forward-only training of the 30M GPT speedrun model on 8xH100 (NVSwitch).

Builds on record #62 with two phases (717 total updates, 12,024 unique training sequences, <=1 epoch):
- Identity phase (225 updates = 195 narrow 8-row + 30 wide 16-row = 2,040 sequences):
  Zero-step readout moment model (degree-3 partition expansion over 1-in-4 hashed logits),
  single-step finite-difference MLP/query/key credits, and multimem P2P ANVIL updates.
- Cut phase (492 updates = 127 early-short + 233 short 16-row + 132 long 32-row = 9,984 sequences):
  - Tangent-hyperplane block-16 Walsh readout (`clean_anchor`), Root-6 terminal panels,
    Root-5 atom64 replay (`root5_replay`), Root-4 weight-Gram replay (`shared_frame`, `visit_chain3`),
    Block-5 Cross-KV replay (`cross_kv_replay`), and Block-1 single-step MLP tangent carry (`cut_mlp`).
  - Structural pruning & tying: Block-0 attention pruned and MLP capped; Block-2/3 MLPs pruned;
    Block-1 keys frozen in Cut; Block-3 attention rank-1; Block-7 Q/K tied into 3 groups ({0,1}, {2,3}, {4,5,6,7}).
  - NVSwitch multimem collectives (`cut_symm`), per-block fused ANVIL (`polar_kernels`),
    `lm_head` inverse-Gram preconditioning (`cut_update_graph`), and a clean depth-weighted
    SWA snapshot merge (`snapshot_merge`, 48 knots, linear depth weight `1 - 0.5 * block / 7`,
    uniform SWA snapshot blend).

Before `begin_training()`, all models, optimizers, frames, and CUDA graphs are warmed on random tokens
or zero gradients and restored to their fresh seed start; `train.pt` is read and split by seeded
permutations with no content statistics computed before the timer, and `utils/eval.py` runs after it.

    uv run torchrun --standalone --nproc_per_node=8 train/speedrun/run.py
"""
import argparse
from dataclasses import asdict, dataclass, field
import gc
import json
import math
import os
import sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import time
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
import torch.distributed as dist
import triton
import triton.language as tl
from triton.language.extra import libdevice
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from utils.model import GPT, GPTConfig, has_ve
sys.path.insert(0, str(Path(__file__).resolve().parent))
import visit_gluon_root  # noqa: E402  (next to this file)
import visit_chain  # noqa: E402
import visit_chain3  # noqa: E402
import query_factored_gluon  # noqa: E402
import moment_kernels  # noqa: E402
import receiver_tiles  # noqa: E402
import token_value  # noqa: E402
import root_carry  # noqa: E402
import initial_hub  # noqa: E402
import mlp_replicas  # noqa: E402
import snapshot_merge  # noqa: E402
import attention_wire  # noqa: E402
import id_kernels  # noqa: E402
import id_fast_kernels  # noqa: E402
import id_p2p_gather  # noqa: E402
import id_mlp_replay  # noqa: E402
import identity_lexical  # noqa: E402
import identity_spacing  # noqa: E402
import forward_kernels  # noqa: E402
import fixed_attention  # noqa: E402
import cut_mlp  # noqa: E402
import cut_update_graph  # noqa: E402
import clean_anchor  # noqa: E402
import identity_vocab  # noqa: E402
import identity_centers  # noqa: E402
import coordinate_gate  # noqa: E402
import scan_operands  # noqa: E402
import terminal_panels  # noqa: E402
import pair_sampling  # noqa: E402
import route_prepare  # noqa: E402
import bin_attention  # noqa: E402
import selected_payload  # noqa: E402
import query_context  # noqa: E402
import query_sampling  # noqa: E402
import polar_kernels  # noqa: E402
import word_qkv
import word_mlp
import document_selector
import plan_host
import identity_space
import shared_frame  # noqa: E402
import root5_replay  # noqa: E402
import cross_kv_replay  # noqa: E402
import cut_symm  # noqa: E402
TBL5_SHARD_MODE = 'r01237'

CROSS_KV_WLOCAL = 128
CROSS_KV_PROBES = 32
CROSS_KV_SHORT_SCALE = 2.0
CROSS_KV_LONG_SCALE = 2.5
CROSS_KV_TAIL_STOP = 495
CUT_OMIT_BATCHES = 164
EARLY_R4_STRIDE = 4
EARLY_R4_PHASE = 0
EARLY_R4_POSITIONS = 792
EARLY_R4_CORR_SCALE = 2.50
SL_R4_STRIDE = 2
SL_R4_PHASE = 0
SL_R4_POSITIONS = 792
SL_R4_CORR_SCALE = 1.65
LONG_R4_STRIDE = 4
LONG_R4_PHASE = 0
LONG_R4_CORR_SCALE = 2.50
R4_TAIL_STOP = 440
SHORT_CUT_UPDATES = 360


def kv_active_for_step(step):
    """Block-5 Cross-KV schedule: stride 2 on Early/Short/warmdown, stride 4 on Long (SHORT_CUT_UPDATES..R4_TAIL_STOP)."""
    if step > CROSS_KV_TAIL_STOP:
        return False
    if SHORT_CUT_UPDATES < step <= R4_TAIL_STOP:
        return step % 4 == 1
    return step % 2 == 1


def stage_modes_for(stage_start, stage_end, r4_stride, r4_phase):
    ms = set()
    for st in range(stage_start, stage_end + 1):
        ur4 = (st <= R4_TAIL_STOP) and ((r4_stride <= 1) or (st % r4_stride == r4_phase))
        ms.add((ur4, kv_active_for_step(st)))
    return tuple(sorted(ms))
from utils.prepare_data import TRAIN_ROWS, load_rows
from utils.eval import evaluate

BEGIN_MARKER = 'NOISE_TRAINING_BEGIN'
END_MARKER = 'NOISE_TRAINING_END'


def _boundary(marker: str) -> None:
    torch.cuda.synchronize()
    if torch.distributed.is_initialized():
        torch.distributed.barrier()
    if int(os.environ['RANK']) == 0:
        print(marker, flush=True)


def begin_training() -> None:
    """Call after the random-token warmup, with every training state built from or restored to its seed start."""
    _boundary(BEGIN_MARKER)


def end_training() -> None:
    """Call after the last update and the weight-average blend."""
    _boundary(END_MARKER)


SEED = 0
ROOT4_FRAME_REFRESH = 48  # the frame is rebuilt from the weights for the updates whose index is a multiple of this
IDENTITY_UPDATES = 255  # 195 narrow 8-row updates + 30 wide 16-row updates (2,040 rows)
EPS = torch.finfo(torch.float32).eps
torch._dynamo.config.cache_size_limit = 64


def model_config():
    return GPTConfig(sequence_len=2048, vocab_size=4096, n_layer=8, n_head=8,
      n_kv_head=8, n_embd=512, window_pattern='SSSL')


@dataclass
class Settings:
    model: GPTConfig = field(default_factory=model_config)
    batch_history_sign: int = -1
    average_knots: int = 48
    early_short_cut_updates: int = 127
    short_cut_updates: int = SHORT_CUT_UPDATES
    late_cut_decay_multiplier: float = 0.0  # ANVIL weight-decay factor after the first 275/1043 of Cut updates
    cut_batch: int = 8
    wide_rows: int = 16  # rows per Cut update from wide_from on (two per GPU, by one two-row estimate replay)
    wide_from: float = 0.0  # fraction of the Cut's cut_batch-row steps after which updates take wide_rows
    wide_lr_scale: float = 1.2  # AdamW's rates in the wide updates, relative to the schedule
    wide_anvil_scale: float = 1.2  # ANVIL's rate in the wide updates, relative to its schedule
    lr: float = 0.00336
    betas: tuple = (0.4, 0.98)
    warmdown: float = 0.70
    final: float = 0.35
    anvil_lr: float = 0.050
    anvil_wd: float = 2.25
    fast_weight: float = 0.65
    polar_margin: float = 1.1
    route_k_late: int = 64  # routes kept per token in each scored block
    depth_query_panel: int = 1024
    chain_sigma: float = 0.014
    chain_tokens: int = 2048
    query_keys: int = 16
    key_sigma: float = 0.0045
    emb_scale: float = 600.0
    lambda_scale: float = 15.0
    resid_rate_gain: float = math.sqrt(2 / 17)
    x0_rate_gain: float = 4 * math.sqrt(2 / 17)


def average_ranks(tensor):
    torch.distributed.all_reduce(tensor, op=torch.distributed.ReduceOp.SUM)
    tensor.div_(torch.distributed.get_world_size())
    return tensor


def capture_forward(model, idx, weights, compact, word_plan, buffers, need_r4_conc=True):
    """Run the clean bf16 forward pass and collect the residual streams, attention windows and MLP values used by the probes."""
    inputs, outputs, blocks = {}, {}, {}
    b, t = idx.shape
    m = b * t
    dev = idx.device
    L = model.config.n_layer
    cos, sin = model.cos[0, :t, 0], model.sin[0, :t, 0]
    n_win = tuple(map(len, attention_wire.CUT_WINDOWS))
    short_shape = (n_win[0], b, 8, t)
    q_win, k_win, v_win = ((torch.empty((*short_shape, 64), device=dev, dtype=torch.bfloat16), long)
                           for long in buffers.qkv)
    query_inv, key_inv, sq_win, lse_win = ((torch.empty(short_shape, device=dev, dtype=torch.float32), long)
                                           for long in buffers.stats)

    outputs['gate_squares'] = torch.empty((4, 2, m), device=dev, dtype=torch.float32)
    outputs['root4_concentration'] = torch.empty((b, 8, t), device=dev, dtype=torch.float32)
    xn_stack, n2_stack = (torch.empty((L, m, 512), device=dev, dtype=torch.bfloat16) for _ in range(2))
    y_stack = buffers.attention
    hid_stack = torch.empty((L, m, 2048), device=dev, dtype=torch.float8_e4m3fn)
    act_stack = torch.empty((L, m, 2048), device=dev, dtype=torch.bfloat16)

    word_inputs = torch.empty_like(n2_stack[0])
    emb5, x0, blk, xn_bf16 = cut_update_graph.gather_cut_embeddings(
        model.transformer.wte.weight, idx, model.resid_lambdas, model.x0_lambdas,
        n2_stack[0].view(b, t, 512), word_plan=word_plan, word_inputs=word_inputs)
    e = emb5[0]
    inputs['transformer.wte'], outputs['transformer.wte'] = idx, e
    outputs['x0'] = x0
    xn_gate = None
    for i, block in enumerate(model.transformer.h):
        if i == 2:
            continue
        p = f'transformer.h.{i}.'
        has_v = str(i) in model.value_embeds
        ve = None
        w_gate = None
        if has_v:
            ve = model.value_embeds[str(i)].weight
            outputs[f'value_embeds.{i}'] = ve
            inputs[p + 'attn.ve_gate'] = xn_gate
            w_gate = weights[p + 'attn.ve_gate']
        blocks[i] = blk
        if i == 0:
            mid = blk
        else:
            inputs[p + 'attn.c_q'] = xn_bf16
            y = y_stack[i].view(b, t, 512)
            window = model.window_sizes[i][0]
            wi = 1 if i % 4 == 3 else 0
            slot = attention_wire.CUT_WINDOWS[wi].index(i)
            project = forward_kernels.qkv_proj_prep_slot
            projection_args = {}
            if i == 1:
                project = word_qkv.qkv_proj_word
                projection_args = {'word_plan': word_plan}
            elif i == 3:
                projection_args = {'gate_out': buffers.gate, 'clear_tail': False}
            gate_z = project(
                xn_bf16, weights[p + 'attn.qkv'], ve, w_gate, cos, sin,
                q_win[wi], k_win[wi], v_win[wi], query_inv[wi], key_inv[wi], sq_win[wi], slot, keep=1 if compact and i == 3 else 8,
                token_ids=idx if has_v else None, **projection_args)
            if has_v:
                outputs[p + 'attn.ve_gate'] = gate_z
            fixed_attention.attention_lse_slot(q_win[wi], k_win[wi], v_win[wi], lse_win[wi], slot, window,
                out=y, concentration=outputs['root4_concentration'] if (i == 5 and need_r4_conc) else None,
                keep=(1 if compact else 2) if i == 3 else 8, clear_tail=i != 3)
            inputs[p + 'attn.c_proj'] = y
            writer = weights[p + 'attn.c_proj']
            if compact and i == 3:
                attn_out = F.linear(y.view(m, 512)[:, :64], writer[:, :64]).view(b, t, 512)
            else:
                attn_out = F.linear(y, writer)
            if i == 3:
                x, blk, xn_bf16, xn_gate = forward_kernels.add_out_and_mix_norm(
                    blk, attn_out, x0, model.resid_lambdas, model.x0_lambdas, 4, False,
                    xn_out=xn_stack[4].view(b, t, 512), gate_squares=None)
                outputs[p + 'mlp.clean_out'] = x
                continue
            if i == 1:
                xx1 = torch.empty((m,), device=blk.device, dtype=torch.float32)
                mid = forward_kernels.add_and_norm(blk, attn_out, norm_out=n2_stack[i].view(b, t, 512), xx_out=xx1)
                outputs[p + 'mlp.xx'] = xx1
            else:
                mid = forward_kernels.add_and_norm(blk, attn_out, norm_out=n2_stack[i].view(b, t, 512))
        if i >= 4 or i == 1:
            outputs[p + 'mlp.clean_mid'] = mid
        units = cut_mlp.INPUT_UNITS if i == 0 else 2048
        hidden = hid_stack[i].flatten()[:m * units].view(m, units)
        active = act_stack[i].flatten()[:m * units].view(m, units)
        reader, writer = weights[p + 'mlp.c_fc'][:units], weights[p + 'mlp.c_proj'][:, :units]
        if i == 0:
            delta = forward_kernels.word_mlp_forward(word_inputs, reader, writer, hidden, active, word_plan[2])
            mlp_out = delta.view(b, t, 512)
        else:
            if i == 1:
                ic_u = torch.empty((m, units), device=blk.device, dtype=torch.bfloat16)
                forward_kernels.mlp_fc_act(n2_stack[i], reader, hidden, active, ic_u=ic_u)
                outputs[p + 'mlp.ic_u'] = ic_u
            else:
                forward_kernels.mlp_fc_act(n2_stack[i], reader, hidden, active)
            mlp_out = F.linear(active.view(b, t, units), writer)
        if i == 1:
            x, blk2, blk, xn_bf16, xn_gate = forward_kernels.fused_b1_b2_mix_norm(
                mid, mlp_out, x0, model.resid_lambdas, model.x0_lambdas,
                xn_stack[3].view(b, t, 512), outputs['gate_squares'][1])
            outputs[p + 'mlp.clean_out'] = x
            blocks[2] = blk2
            outputs['transformer.h.2.mlp.clean_out'] = blk2
        elif i < L - 1:
            x, blk, xn_bf16, xn_gate = forward_kernels.add_out_and_mix_norm(
                mid, mlp_out, x0, model.resid_lambdas, model.x0_lambdas, i + 1, str(i + 1) in model.value_embeds,
                xn_out=xn_stack[i + 1].view(b, t, 512),
                word_slots=word_plan[1] if i == 0 else None,
                gate_squares=outputs['gate_squares'][i // 2] if i % 2 == 0 else None)
            outputs[p + 'mlp.clean_out'] = x
        else:
            x, fn_bf16, ro_stats = forward_kernels.add_out_and_norm(mid, mlp_out)
            outputs[p + 'mlp.clean_out'] = x
    inputs['lm_head'] = fn_bf16
    inputs['lm_head_ro'] = ro_stats
    inputs['lm_head_bf16'] = fn_bf16
    outputs['lm_head'] = F.linear(fn_bf16, weights['lm_head'])
    return (inputs, outputs, blocks, q_win, k_win, v_win, query_inv, key_inv, sq_win, lse_win,
            y_stack, n2_stack, hid_stack, act_stack)


class ForwardBuffers:
    def __init__(self, device, rows, length):
        heads = (2, rows, 8, length)
        self.qkv = [torch.empty((*heads, 64), device=device, dtype=torch.bfloat16) for _ in range(3)]
        self.stats = [torch.empty(heads, device=device, dtype=torch.float32) for _ in range(4)]
        self.attention = torch.empty((8, rows * length, 512), device=device, dtype=torch.bfloat16)
        self.gate = torch.empty((rows, length, 8), device=device, dtype=torch.bfloat16)
        self.clear()

    def clear(self):
        for tensor in (*self.qkv, *self.stats, self.attention, self.gate):
            tensor.zero_()


class ReceiverBuffers:
    def __init__(self, device, layers, rows, length, width, heads):
        self.qkv = torch.empty((2, layers, rows * length, width), device=device, dtype=torch.bfloat16)
        self.raw = torch.empty((layers * rows, length, width), device=device, dtype=torch.bfloat16)
        self.dots = torch.empty((4, rows, length, heads), device=device, dtype=torch.float32)
        long_heads = 2 * rows * heads
        self.hub = torch.empty((long_heads, length, width // heads), device=device, dtype=torch.bfloat16)
        self.center = torch.empty((long_heads, length), device=device, dtype=torch.float32)
        self.strength = torch.empty_like(self.center)
        self.clear()

    def clear(self):
        for tensor in (self.qkv, self.raw, self.dots, self.hub, self.center, self.strength):
            tensor.zero_()


class Capture:
    def __init__(self, model):
        self.model = model
        self.device = next(model.parameters()).device
        self.inputs, self.outputs, self.blocks = {}, {}, {}
        self.compact_projection = True
        self.weights = None  # (the Linears' bf16 weights, set by Cut.bind_flat_layout)
    def capture(self, x, y, need_r4_conc=True):
        """One forward (capture_forward) whose returns the estimate reads from here. y: the targets."""
        self.y = y
        self.batch, self.length = x.shape
        (self.inputs, self.outputs, self.blocks, self.q_win, self.k_win, self.v_win, self.query_inv, self.key_inv,
         self.sq_win, self.lse_win, self.y_stack, self.n2_stack, self.hid_stack,
         self.act_stack) = capture_forward(
            self.model, x, self.weights, self.compact_projection, self.word_plan, self.buffers,
            need_r4_conc=need_r4_conc)


class RowGenerators:
    """A physical row’s generators for frame signs, token samples, query seeds, readout classes and value phases."""
    def __init__(self, device, seed, rank):
        self.generator = torch.Generator(device).manual_seed(seed + 17 + 1000 * rank)
        self.query_generator = torch.Generator(device).manual_seed(seed + 41 + 1000 * rank)
        self.transport_generator = torch.Generator(device).manual_seed(seed + 67 + 1000 * rank)
        self.vocab_generator = torch.Generator(device).manual_seed(seed + 53)
    def graph_generators(self):
        return [self.generator, self.query_generator, self.vocab_generator, self.transport_generator]


class Cut(RowGenerators):
    def __init__(self, model, settings, seed, rank, world, publication, r4_frame, share_streams_from=None, kv_frame=None, route_sens=None):
        self.mlp_publication = publication
        self.r4_frame = r4_frame
        self.kv_frame = kv_frame
        self.route_sens = route_sens
        self._use_kv = False
        self._use_r4 = True
        self.model, self.s, self.world = model, settings, world
        self.capture = Capture(model)
        self.device = self.capture.device
        self.width = model.config.n_embd
        super().__init__(self.device, seed, rank)
        self.partner = RowGenerators(self.device, seed, rank)
        self.context_length = settings.model.sequence_len
        self.rank = rank
        self._qbase = seed + 23
        self.r4_stride = 1
        self.r4_phase = 1
        self.root4_positions = 528
        self.r4_corr_scale = 1.0
        if share_streams_from is not None:
            self._side_stream = share_streams_from._side_stream
            self._tv_stream = share_streams_from._tv_stream
            self.route_pair_stream = share_streams_from.route_pair_stream
            self._rest_pack_stream = share_streams_from._rest_pack_stream
            self._rot_ready = share_streams_from._rot_ready
            self._r4_f5_ready = share_streams_from._r4_f5_ready
            self._context_streams = share_streams_from._context_streams
            self._hub_ready = share_streams_from._hub_ready
            self._dest5_buf = share_streams_from._dest5_buf
        else:
            self._side_stream = torch.cuda.Stream()
            self._tv_stream = torch.cuda.Stream()
            self.route_pair_stream = torch.cuda.Stream()
            self._rest_pack_stream = torch.cuda.Stream()
            self._rot_ready = torch.cuda.Event()
            self._r4_f5_ready = torch.cuda.Event()
            # the embedding tables' gradient sums, zeroed again at the end of every estimate (chain_gradients)
            self._dest5_buf = torch.zeros(model.config.vocab_size * (4 * self.width + 64),
                                          device=self.device, dtype=torch.float32)
        self._sources = [self]  # each estimated row's draw source (row 2 draws from the partner's generators)
        # Two lookups, each read by one gather per draw: a drawn bit as its sign (0 -> -1, 1 -> +1), and a drawn
        # readout class slot shifted by this rank ((slot + 4 * rank) mod 32).
        self._bit_sign = torch.tensor([-1.0, 1.0], device=self.device)
        self._rank_slot = (torch.arange(32, device=self.device) + 4 * rank) & 31
        self._zero_f32 = torch.zeros((), device=self.device, dtype=torch.float32)
        # Root 4's sampling offsets for this GPU's two rows: one seeded uniform shift, the same on every rank, plus
        # rank / 16 and (rank + 8) / 16; Cut.draws advances both by the golden ratio modulo 1 at every update.
        u0 = torch.rand(1, dtype=torch.float64, generator=torch.Generator().manual_seed(seed + 23)).item()
        self._r4_qmc_init = torch.tensor(
            [(u0 + rank / (2.0 * world)) % 1.0, (u0 + (rank + world) / (2.0 * world)) % 1.0],
            device=self.device, dtype=torch.float64)
        self._r4_qmc_offset = self._r4_qmc_init.clone()
    def basis_signs(self, row):
        generator = self._sources[row].generator
        return self._bit_sign[torch.randint(0, 2, (self.width,), device=self.device, generator=generator)]
    def draws(self, y):
        """Draw the readout classes, frame signs and independent Root 5 and Root 6 ticket fields.
        Advance the Root 4 offset and compute the normalization from the targets."""
        rows = len(self._sources)
        self._frames_t = torch.stack([self.basis_signs(r) for r in range(rows)])
        self._ix = None
        rf = self.r4_frame
        r4_sign = self._bit_sign[torch.randint(0, 2, (rf.p,), device=self.device, generator=self._sources[0].generator)]
        for r in range(1, rows):
            torch.randint(0, 2, (rf.p,), device=self.device, generator=self._sources[r].generator)
        self._r4_frame_bf16 = rf.sample_frame_in_graph(r4_sign)
        if self.kv_frame is not None:
            kv_signs = self._bit_sign[torch.randint(
                0, 2, (2, CROSS_KV_PROBES),
                device=self.device, generator=self._sources[0].generator)]
            for r in range(1, rows):
                torch.randint(0, 2, (2, CROSS_KV_PROBES),
                              device=self.device, generator=self._sources[r].generator)
            self._kv_frame_bf16 = self.kv_frame.sample_frame_in_graph(kv_signs[0])
        self._root6_axis = self.basis_signs(0) * math.sqrt(self.width)
        # One independent 12-bit offset for every Root6 stratum (bits 8:20) plus
        # an independent group rotation word past the stratum words on larger batches.
        # Root5 tickets and receiver plan use disjoint bit ranges 0:8 and 21:22.
        ntok = y.numel()
        words = max(512, ntok // 8 + int(ntok > 4096))
        self._replay_draw = torch.randint(1 << 22, (words,), device=self.device, generator=self.partner.generator if rows == 2 else self.generator)
        self._r4_qmc_offset.add_(0.6180339887498949).remainder_(1.0)
        self._divisor = (y.view(-1, self.context_length) != -1).sum() * self.world
        self._product_scale = (self._divisor.float().reciprocal(), self._zero_f32)
        self._lm_scale = (self._product_scale[0] * (1.0 / 64.0), self._zero_f32)
    def mlp_tables(self):
        """Prepare the published MLP writers, their scaled E4M3 copies and the coordinate-replay weights.
        Project block 4's weights onto its frame and normalize block 5's reader rows concurrently on route_pair_stream."""
        names = [f'transformer.h.{i}.mlp.' for i in range(self.model.config.n_layer)]
        w_fc = [self._bf16_weights[p + 'c_fc'] for p in names]
        w_cp = [self._bf16_weights[p + 'c_proj'] for p in names]
        main = torch.cuda.current_stream()
        aux = self.route_pair_stream
        aux.wait_stream(main)
        if self._use_r4:
            ft_bf16 = self._r4_frame_bf16.T
            for z in (w_fc[4], w_cp[4], w_fc[5], w_cp[5], ft_bf16):
                z.record_stream(aux)
            with torch.cuda.stream(aux):
                self._proj4 = torch.mm(w_fc[4], ft_bf16, out_dtype=torch.float32)
                self._j4_bf16 = torch.mm(w_cp[4].T, ft_bf16)
                self._fc5_norm = root5_replay.normalize_fc5_rows(w_fc[5], w_cp[5])
        else:
            w_fc[5].record_stream(aux); w_cp[5].record_stream(aux)
            with torch.cuda.stream(aux):
                self._fc5_norm = root5_replay.normalize_fc5_rows(w_fc[5], w_cp[5])
        out_t, self._packed6, *self._cproj_fp8 = mlp_replicas.prepare_cproj_fp8(w_cp, w_fc[6], self._root6_axis)
        self._w_out_t = [None] * 4 + list(out_t)
        main.wait_stream(aux)
        if self._use_r4:
            for z in (self._proj4, self._j4_bf16, *self._fc5_norm):
                z.record_stream(main)
        else:
            for z in self._fc5_norm:
                z.record_stream(main)
    def batched_key_contexts(self, operands, on_window):
        """Build each attention window’s hubs, centers and sampling variances on its own stream.
        Call on_window when the window is queued and return its layer indices and forward normalization data."""
        d, model = self.capture, self.model
        t = d.length
        work = []
        self._query_strength = {}
        self._query_group_s = {}
        self._moment_inputs = {}  # (read by batched_key_scores_by_token)
        rows = d.batch
        items = [(model.window_sizes[layers[0]][0], layers) for layers in attention_wire.CUT_WINDOWS]
        origin = torch.cuda.current_stream()
        if not hasattr(self, '_context_streams'):
            self._context_streams = {window: torch.cuda.Stream() for window, _ in items}
            self._hub_ready = {window: torch.cuda.Event() for window, _ in items}
        for stream in self._context_streams.values():
            stream.wait_stream(origin)
        hub_operands = (*operands, *self._attn_writers_fp8)
        for window, layers in items:
            wi = int(layers[0] == 3)
            stream = self._context_streams[window]
            q16, k16, v16 = (z[wi].view(-1, t, 64) for z in (d.q_win, d.k_win, d.v_win))
            query_inv, key_inv, sq, lse = (z[wi].view(-1, t) for z in (d.query_inv, d.key_inv, d.sq_win, d.lse_win))
            for z in (*hub_operands, d.y_stack, q16, k16, v16, lse, sq):
                z.record_stream(stream)
            with torch.cuda.stream(stream):
                block37 = layers[0] == 3
                hubs = (self.receiver.hub, self.receiver.center) if block37 else None
                hub, center = initial_hub.window_hubs(*hub_operands, layers, d.y_stack, rows, t,
                                                      buffers=hubs, packed=block37)
                self._hub_ready[window].record(stream)
                active = slice(rows * model.config.n_head, None)
                strength = sq[active]
                group_s = sq[active]
                self._moment_inputs[window] = (q16, k16, v16, hub, query_inv, sq)
                self._query_strength[window] = strength
                self._query_group_s[window] = group_s
                work.append((window, layers, key_inv, lse, center))
                on_window(work[-1])
                for z in (hub, center, strength, group_s):
                    z.record_stream(origin)
        return work
    def batched_key_scores_by_token(self, work, qkv, maps, seeds):
        """Write each active layer's query moments into columns [0, width) of the (layers, tokens, 2 width) buffer qkv
        (window group g's layers at maps[g]; seeds: one draw per (layer, row) for the sampled queries)."""
        d, model, s = self.capture, self.model, self.s
        h, t = model.config.n_head, d.length
        hd = self.width // h
        cos, sin = self.rope_tables(t, cols=hd // 2)
        w = self.width
        rows = d.batch
        by_row = qkv.view(-1, t, qkv.shape[-1])
        t46, t5, t7 = self.query_tiles
        for g, (window, layers, _, lse, center) in enumerate(work):
            q16, k16, v16, hub16, query_inv, sq = self._moment_inputs[window]
            first = rows
            active = slice(first * h, None)
            q_scan = query_sampling.pair_query_scores_into if layers[0] == 3 else query_sampling.sample_query_scores_into
            q_scan(
                q16[active], k16[active], v16[active], hub16[active],
                query_inv[active], sq[active], cos, sin, lse[active], center[active], by_row[:, :, :w], seeds,
                self._query_strength[window], maps[g][first:], window,
                skip_rows=0, draw_labels=d.inputs['transformer.wte'],
                depth=(rows, t46, t5, t7, s.depth_query_panel),
                group_s=self._query_group_s[window])
    def internals(self):
        d = self.capture
        layers = attention_wire.ACTIVE_ATTENTION_LAYERS
        layer_inputs = [d.inputs[f'transformer.h.{i}.attn.c_q'] for i in layers]
        writers = ([self._writer_credit[i] for i in layers], [d.inputs[f'transformer.h.{i}.attn.c_proj'] for i in layers],
                   [self.attention_layout.writers[i] for i in layers])
        attention_wire.write_attention(self._qkv, self._value_credit, layer_inputs, self._product_scale,
                                       self._packed, self.attention_layout.readers, writers,
                                       live=64 if d.compact_projection else 128, aux_stream=self._tv_stream)
        self.cut_symm.compute_attn_sq_local()
        if getattr(self, '_attn_ready', None) is not None:
            self._attn_ready.record()
    def bind_flat_layout(self, optimizer):
        """Bind the estimate’s gradient wire and views of the published bf16 weights before graph capture.
        MLP gradients use a separate wire. The attention and Adam graphs publish the other weights."""
        params = list(self.model.named_parameters())
        anvil = optimizer.optimizers[0]
        anvil_ids = ([id(q) for q in anvil.rank_major_order()])
        rank_of = {pid: k for k, pid in enumerate(anvil_ids)}
        flat_order = sorted(params, key=lambda item: rank_of.get(id(item[1]), len(anvil_ids)))
        last = {id(q) for k in anvil.rank_groups[-1] for q in anvil.batches[k][0]}
        positions = [n for n, (_, q) in enumerate(flat_order) if id(q) in last]
        lo, hi = positions[0], positions[-1] + 1  # the last comm group's parameters
        order = flat_order[:lo] + flat_order[hi:]
        order.sort(key=lambda item: (item[0] == 'transformer.wte.weight', item[0].startswith('value_embeds.')))
        self.attention_layout = attention_wire.Layout(order)
        self.cut_symm = anvil.cut_symm
        self._packed = self.cut_symm.packed
        self._early_wire = self.cut_symm.early_wire
        self._mlp_packets = [x.view(2, -1) for x in self._early_wire.split(anvil.mlp_sizes)]
        self._lm_head_msq = optimizer._lm_head_msq
        self._rest_start = sum(anvil.attention_sizes)
        attn_recv = anvil.attn_recv_bf16  # (L, 4, D, D) bf16: [c_q, c_k, c_v, c_proj]
        self._reader_bf16_view, self._terminal_writers = attn_recv[1:, 2], attn_recv[:, 3]
        self._bf16_weights = self.capture.weights = {**self.mlp_publication.weights, **optimizer._adam_bf16}
        for i in range(self.model.config.n_layer):
            p = f'transformer.h.{i}.attn.'
            self._bf16_weights[p + 'qkv'] = attn_recv[i, :3].view(-1, attn_recv.shape[-1])
            for j, n in enumerate(('c_q', 'c_k', 'c_v', 'c_proj')):
                self._bf16_weights[p + n] = attn_recv[i, j]
    def wide_step(self, x, y, batch_metadata, optimizer, loss_sum, async_refresh=None, use_kv=False, use_r4=True):
        """Apply the two-row update, rebuilding the next Root 4 / Cross-KV frames from published weights when scheduled."""
        partner = self.partner
        pairwise = self._wide_x.shape[0] == 2
        if pairwise:
            for mine, theirs, step in zip(self.graph_generators(), partner.graph_generators(), self._row_offsets):
                theirs.set_state(mine.get_state())
                theirs.set_offset(mine.get_offset() + step)
        # the rows' copies run on a side stream once the previous replay is done with its inputs (not after the
        # previous update's step, which the main stream is still running)
        main = torch.cuda.current_stream()
        if not hasattr(self, '_stage_stream'):  # (first use: after everything the main stream has queued)
            self._stage_stream, self._replay_done = torch.cuda.Stream(priority=PREFETCH_PRIORITY), torch.cuda.Event()
            self._stage_stream.wait_stream(main)
        self._stage_stream.wait_event(self._replay_done)
        with torch.cuda.stream(self._stage_stream):
            self._wide_x.copy_(x)
            self._wide_y.copy_(y)
            self.batch_metadata.copy_(batch_metadata)
        # Wait for prior step's SnapshotMerger knot before early lm_head / early MLP modify weights
        means_ev = getattr(self, '_means_done', None)
        if means_ev is not None:
            self._means_done = None
            main.wait_event(means_ev)
        # the replay, after the copies: update ANVIL scalars on main before _step_done so _early_stream sees them
        anvil = optimizer.optimizers[0]
        anvil._scalars.copy_(anvil.scalar_schedule[anvil.t])
        self._step_done.record()
        mode = (use_r4, use_kv)
        with torch.cuda.stream(self._stage_stream):
            self._wide_graphs[mode].replay()
        self._r4_gram_pending = False
        if async_refresh is not None:
            rf, kvf, fresh_q0 = async_refresh
            if rf is not None or self.route_sens is not None:
                self._refresh_stream.wait_event(self._step_done)
                with torch.cuda.stream(self._refresh_stream):
                    if rf is not None:
                        rf.run_gram(self._bf16_weights)
                    if self.route_sens is not None:
                        self.route_sens.run_staged(None if fresh_q0 else rf)
                    self._gram_ready.record(self._refresh_stream)
                    if rf is not None:
                        rf.run_solve(fresh_q0)
                    self._refresh_done.record(self._refresh_stream)
                self._r4_gram_pending = True
            if kvf is not None:
                self._kv_stream.wait_event(self._step_done)
                with torch.cuda.stream(self._kv_stream):
                    kvf.run_gram(self._bf16_weights)
                    kvf.run_solve(fresh_q0)
                    self._kv_done.record(self._kv_stream)
        main.wait_stream(self._stage_stream)
        if async_refresh is not None:
            if async_refresh[0] is not None or self.route_sens is not None:
                main.wait_event(self._refresh_done)
                if async_refresh[0] is not None:
                    async_refresh[0].commit_staged()
                if self.route_sens is not None:
                    self.route_sens.commit_staged()
            if async_refresh[1] is not None:
                main.wait_event(self._kv_done)
                async_refresh[1].commit_staged()
        self._replay_done.record()
        # the update's early part, right after the replay is launched and before the host waits for it (the
        # generators' hand-off reads only their host-side Philox seed and offset)
        self._early = self.early_update(optimizer)
        if pairwise:
            for mine, theirs in zip(self.graph_generators(), partner.graph_generators()):
                mine.set_state(theirs.get_state())
        self.update(optimizer)
        # on the replay's stream, so after this replay and before the next; the main stream does not wait for it
        with torch.cuda.stream(self._stage_stream):
            torch.sum(self._wide_losses[mode], dim=(0, 1), out=loss_sum)
    def capture_pair_graph(self, x, y, warmup_stream=None, stage_modes=None):
        """Capture the two-row estimate behind the publication and update events on random tokens.
        Restore both rows' generators, the default generator and the Root 4 offsets after warmup, capture and replay."""
        partner = self.partner
        self._wide_x, self._wide_y = x.clone(), y.clone()
        stage_rows = x.numel() // self.context_length
        self.capture.buffers = ForwardBuffers(x.device, stage_rows, self.context_length)
        self.receiver = ReceiverBuffers(x.device, self.model.config.n_layer, stage_rows, self.context_length,
                                        self.width, self.model.config.n_head)
        if x.shape[0] == 4:
            u0 = torch.rand(1, dtype=torch.float64, generator=torch.Generator().manual_seed(self._qbase)).item()
            self._r4_qmc_init = torch.tensor([(u0 + (self.rank+i*self.world)/(4.*self.world))%1. for i in range(4)], device=x.device,dtype=torch.float64)
            self._r4_qmc_offset = self._r4_qmc_init.clone()
        self.batch_metadata = torch.empty((1,4,x.numel()), dtype=torch.int16, device=x.device)
        self.capture.word_plan = word_mlp.plans(x.unsqueeze(0), self.batch_metadata[:,1:])[0]
        self._wide_order = pair_sampling.transition_orders(
            x.unsqueeze(0), y.unsqueeze(0), self.batch_metadata[:,0].view_as(x.unsqueeze(0)))[0]
        self.batch_metadata = self.batch_metadata[0]
        generators = self.graph_generators() + partner.graph_generators()
        states = [g.get_state() for g in generators]
        default_state = torch.cuda.get_rng_state()
        def restore_rng():
            for generator, state in zip(generators, states):
                generator.set_state(state)
            torch.cuda.set_rng_state(default_state)
            self._r4_qmc_offset.copy_(self._r4_qmc_init)
        modes = tuple(sorted(stage_modes))
        self._wide_graphs, self._wide_losses = {}, {}
        self._sources = [self, partner] if x.shape[0] == 2 else [self] * x.shape[0]
        try:
            side = warmup_stream if warmup_stream is not None else torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            self._step_done = torch.cuda.Event(external=True)
            self._step_done.record()
            self._early_ready = torch.cuda.Event(external=True)
            self._early_ready.record()
            self._attn_ready = torch.cuda.Event(external=True)
            self._attn_ready.record()
            self._rest_ready = torch.cuda.Event(external=True)
            self._rest_ready.record()
            self._lm_ready = torch.cuda.Event(external=True)
            self._lm_ready.record()

            pool = None
            for use_r4, use_kv in modes:
                self._use_r4 = use_r4
                self._use_kv = use_kv
                restore_rng()
                dist.barrier()
                with torch.cuda.stream(side):
                    for _ in range(3):
                        self.draws(self._wide_y)
                        self.mlp_tables()
                        self.estimate(self._wide_x, self._wide_y)
                torch.cuda.current_stream().wait_stream(side)
                torch.cuda.synchronize()
                dist.barrier()
                restore_rng()
                graph = torch.cuda.CUDAGraph()
                for generator in generators:
                    graph.register_generator_state(generator)
                torch._C._cuda_clearCublasWorkspaces()
                with torch.cuda.graph(graph, pool=pool):
                    self.draws(self._wide_y)
                    torch.cuda.current_stream().wait_event(self.mlp_publication.published)
                    self.mlp_tables()
                    torch.cuda.current_stream().wait_event(self._step_done)
                    self.estimate(self._wide_x, self._wide_y)
                attention_wire.flush_pending_tables()
                if pool is None:
                    pool = graph.pool()
                self._wide_graphs[(use_r4, use_kv)] = graph
                self._wide_losses[(use_r4, use_kv)] = self.capture.clean_loss
        finally:
            self._use_r4 = True
            self._use_kv = False
            self._sources = [self]
        steps = None
        dist.barrier()
        for mode in modes:
            restore_rng()
            before = [g.get_offset() for g in generators]
            self._wide_graphs[mode].replay()
            torch.cuda.synchronize()
            dist.barrier()
            mode_steps = [g.get_offset() - b for g, b in zip(generators, before)]
            half = len(mode_steps) // 2
            if x.shape[0] == 2 and mode_steps[:half] != mode_steps[half:]:
                raise ValueError(f'the pair graph {mode} draws unevenly per row: {mode_steps}')
            if steps is None:
                steps = mode_steps
            elif mode_steps != steps:
                raise ValueError(f'graph {mode} generator mismatch: {mode_steps} vs {steps}')
        self._row_offsets = steps[:len(steps) // 2]
        restore_rng()
    def early_update(self, optimizer):
        """Launch decoupled lm_head+head_metric (bar3) at _lm_ready (~600us early, idle NVSwitch) AND MLP V5 (bar4..bar5) at _early_ready."""
        anvil = optimizer.optimizers[0]
        lm_stream = self._lm_stream = getattr(self, '_lm_stream', None) or torch.cuda.Stream(priority=0)
        lm_stream.wait_event(self._lm_ready)
        if getattr(self, '_r4_gram_pending', False):
            lm_stream.wait_event(self._gram_ready)
        with torch.cuda.stream(lm_stream):
            anvil._lm_v5_graph.replay()
        stream = self._early_stream = getattr(self, '_early_stream', None) or torch.cuda.Stream(priority=0)
        stream.wait_event(self._early_ready)
        if getattr(self, '_r4_gram_pending', False):
            stream.wait_event(self._gram_ready)
            self._r4_gram_pending = False
        if anvil._vo_refresh_pending:
            stream.wait_event(anvil._vo_refresh_done)
        with torch.cuda.stream(stream):
            anvil._mlp_v4_graph.replay()
            anvil.mlp_publication.published.record(stream)
        rest_stream = self._rest_stream = getattr(self, '_rest_stream', None) or torch.cuda.Stream(priority=0)
        rest_stream.wait_event(self._rest_ready)
        with torch.cuda.stream(rest_stream):
            anvil._rest_v5_graph.replay()
        return (stream, lm_stream, rest_stream)
    def update(self, optimizer):
        (early, lm_stream, rest_stream), self._early = self._early, None
        anvil = optimizer.optimizers[0]
        main = torch.cuda.current_stream()
        if anvil._vo_refresh_pending:
            main.wait_event(anvil._vo_refresh_done)
            anvil._vo_refresh_pending = False
        main.wait_stream(lm_stream)
        anvil._post_est_graph.replay()
        main.wait_stream(early)
        main.wait_stream(rest_stream)
        anvil.t += 1
        if anvil.t == 1 or anvil.t % 32 == 0:
            optimizer.optimizers[1]._captured_update.refresh_head_metric(anvil.cut_symm)
        if anvil._vo_refresh_graph is not None and (anvil.t in (1, 2, 4, 8, 16) or anvil.t % 32 == 0):
            rs = anvil._vo_refresh_stream
            rs.wait_stream(main)
            with torch.cuda.stream(rs):
                anvil._vo_refresh_graph.replay()
                anvil._vo_refresh_done.record()
            anvil._vo_refresh_pending = True
    def fused_descending_key_values(self, chain, g_top, x0, outs, after_keyscan, after_scan):
        """Form the query, key and value credits below the roots and return the residual-path scalars."""
        d, s, model = self.capture, self.s, self.model
        L, h, t = model.config.n_layer, model.config.n_head, d.length
        main = torch.cuda.current_stream()
        # every layer's query and key credits by token, side by side (the value credits have their own buffer)
        rows = d.batch  # (several rows: (layer, row) pairs in place of layers, row-major within a layer)
        stored_width = self.width
        qkv = self.receiver.qkv
        maps = []
        contexts_per_row = rows // len(self._sources)
        query_seeds = torch.stack([
            torch.randint(0, 2**31 - 1, (L, contexts_per_row), dtype=torch.int32, device=self.device,
                          generator=owner.query_generator)
            for owner in self._sources], 1).flatten()
        def launch_window(item):  # each window's query plan & moments run directly on its own context stream
            window, layers, *_ = item
            stream = torch.cuda.current_stream()
            mapping = self.layer_map([i * rows + r for i in layers for r in range(rows)])
            maps.append(mapping)
            mapping.record_stream(main)
            for z in (qkv, mapping, query_seeds, d.inputs['transformer.wte'], *item[2:],
                      *self._moment_inputs[window], self._query_strength[window], self._query_group_s[window]):
                z.record_stream(stream)
            self.batched_key_scores_by_token([item], qkv[0], [mapping], query_seeds)
        work = self.batched_key_contexts(chain['operands'], launch_window)
        key_scan = receiver_tiles.key_values_into
        gate_args = receiver_tiles.gate_dot_arguments(d, self.receiver.dots)
        self._gate_dots = gate_args[1]
        packed = self.receiver.raw
        key_options = dict(gate_args=gate_args, packed=packed, batch_rows=rows, receiver_seeds=self._replay_draw)
        cos, sin = self.rope_tables(t)
        for g in (1, 0):
            window, layers, key_inv, lse, center = work[g]
            main.wait_event(self._hub_ready[window])
            q16, k16, v16, hub16, *_ = self._moment_inputs[window]
            key_out = qkv[1].view(L * rows, t, stored_width)
            key_scan(q16, k16, key_inv, lse, v16, hub16, center, cos, sin,
                     window, s.key_sigma, h, key_out, maps[g], keep=(1 if d.compact_projection else 2) if 3 in layers else 8, **key_options)
        after_keyscan()
        ve_layers = [i for i in range(L) if has_ve(i, L)]
        gates = coordinate_gate.probe_gate_inputs(
            [d.blocks[i] for i in ve_layers],
            [model.transformer.h[i].attn.ve_gate.weight for i in ve_layers], self._gate_dots, d.outputs['gate_squares'])
        raw = packed.view(L, rows * t, self.width)
        live3 = 64 if d.compact_projection else 128
        tv_stream = self._tv_stream
        c_vs_buf = torch.empty((L - 1, rows * t, self.width), device=self.device, dtype=torch.bfloat16)
        tv_stream.wait_stream(main)
        for z in (raw, self._reader_bf16_view, c_vs_buf):
            z.record_stream(tv_stream)
        with torch.cuda.stream(tv_stream):
            torch.mm(raw[1], self._reader_bf16_view[0], out=c_vs_buf[0])
            torch.mm(raw[3, :, :live3], self._reader_bf16_view[2, :live3, :], out=c_vs_buf[2])
        torch.bmm(raw[4:], self._reader_bf16_view[3:], out=c_vs_buf[3:])
        main.wait_stream(tv_stream)
        c_vs_buf.record_stream(main)
        c_vs = c_vs_buf.unbind(0)
        args = (gates, [d.blocks[i] for i in range(L)], c_vs,
                model.resid_lambdas.float(), x0, outs)
        prepared, path = scan_operands.run(*args, (chain[4], chain[5], chain[6]), g_top, model.x0_lambdas, c5=chain.get('c5'))
        after_scan(prepared)
        w = self.width
        ids = d.inputs['transformer.wte']
        ve_gates = [d.outputs[f'transformer.h.{i}.attn.ve_gate'] for i in ve_layers]
        ve_gates_stack = torch.stack(ve_gates)
        lexical = (ve_gates_stack, ids, self._dest5_buf)
        self._ve_gate_outs = ve_gates
        value_out = packed[rows:]
        proj1 = torch.empty((rows * t, w), device=self.device, dtype=torch.bfloat16)
        proj3 = torch.empty((rows * t, w), device=self.device, dtype=torch.bfloat16)
        window1, layers1, _, lse1, _ = work[1]
        window0, layers0, _, lse0, _ = work[0]
        assert layers1[0] == 3 and layers0[0] == 1
        q16_1, k16_1 = self._moment_inputs[window1][:2]
        q16_0, k16_0 = self._moment_inputs[window0][:2]
        kp3 = 1 if d.compact_projection else 2
        tv_stream = self._tv_stream
        tv_stream.wait_stream(main)
        for z in (prepared[0], self._terminal_writers, proj3, q16_1, k16_1, lse1,
                  value_out, maps[1], ve_gates_stack, ids, self._dest5_buf, packed):
            z.record_stream(tv_stream)
        with torch.cuda.stream(tv_stream):
            torch.mm(prepared[0][3], self._terminal_writers[3, :, :live3], out=proj3[:, :live3])
            token_value.transport_dense_single(
                q16_1[:rows * h], k16_1[:rows * h], lse1[:rows * h],
                proj3.view(rows, t, w), window1, value_out, maps[1][:rows],
                lexical=lexical, keep=kp3)
            token_value.scatter_raw_lexical_57(packed, ve_gates_stack, ids, self._dest5_buf)
        torch.mm(self._writer_credit[1], self._terminal_writers[1], out=proj1)
        token_value.transport_dense_single(
            q16_0[:rows * h], k16_0[:rows * h], lse0[:rows * h],
            proj1.view(rows, t, w), window0, value_out, maps[0][:rows],
            lexical=lexical, keep=8)
        main.wait_stream(tv_stream)
        value_out.record_stream(main)
        self._dest5_buf.record_stream(main)
        self._value_credit = value_out.reshape(L - 1, rows * t, w)
        self._qkv = qkv
        for stream in self._context_streams.values():
            main.wait_stream(stream)
        qkv.record_stream(main)
        return path
    def layer_map(self, layers):
        """The layers' indices as an int32 device tensor (made once, outside graph capture)."""
        if not hasattr(self, '_layer_maps'):
            self._layer_maps = {}
        key = tuple(layers)
        if key not in self._layer_maps:
            self._layer_maps[key] = torch.tensor(key, device=self.device, dtype=torch.int32)
        return self._layer_maps[key]
    def rope_tables(self, length, repeat=1, cols=None):
        """Cached fp32 RoPE cos/sin slices (made once outside graph capture; model.cos/sin are frozen)."""
        if not hasattr(self, '_rope_tables'):
            self._rope_tables = {}
        key = (length, repeat, cols)
        if key not in self._rope_tables:
            cos, sin = self.model.cos[0, :length, 0].float(), self.model.sin[0, :length, 0].float()
            if repeat > 1:
                cos, sin = cos.repeat(repeat, 1), sin.repeat(repeat, 1)
            cos, sin = cos[:, :cols], sin[:, :cols]
            self._rope_tables[key] = (cos.contiguous(), sin.contiguous())
        return self._rope_tables[key]
    def probe_moments(self, x, y, on_head_ready=None):
        cap = self.capture
        (clean_loss, head, derivative, self._head_moments, self._target_clean,
         self._fused_readout_pack) = clean_anchor.readout(
            x, y, self._bf16_weights['lm_head'], self._frames_t, self._ix, self._lm_head_msq, EPS,
            cap.outputs['lm_head'].reshape(-1, self.model.config.vocab_size),
            precomputed=cap.inputs['lm_head_ro'], on_head_ready=on_head_ready,
            normalized=cap.inputs['lm_head'], weight_f32=self.model.lm_head.weight.float(),
            need_kv_v3=bool(self._use_kv), bf16_credit=True)
        return clean_loss.view(cap.y.shape), head.view(*cap.y.shape, -1), derivative
    def chain_credits(self, e, mids, outs, late_routes, r5_routes, prepare_from, y, g_top, rstream_pack, kv_early_pack=None):
        """Measure routed root credits using the next deeper root as the control for each shallower move."""
        model, s = self.model, self.s
        w_fc = [self._bf16_weights[f'transformer.h.{i}.mlp.c_fc'] for i in range(model.config.n_layer)]
        w_out_t, r4_frame_bf16 = self._w_out_t, self._r4_frame_bf16  # (Cut.mlp_tables, Cut.draws)
        lam_r, lam_0 = model.resid_lambdas.float(), model.x0_lambdas.float()
        xL = outs[-1]
        d = self.capture
        moments = self._head_moments
        if len(self._fused_readout_pack) == 7:
            base, target_w, meta6, v8b0, v8b1, ro_nu_pack, mu_bf_out = self._fused_readout_pack
        else:
            base, target_w, meta6, v8b0, v8b1 = self._fused_readout_pack
            ro_nu_pack, mu_bf_out = None, None
        n = e.shape[0]
        rows = len(self._sources)  # physical rows own the probes for both of their halves
        t = n // rows
        main = torch.cuda.current_stream()

        # Launch post-readout Block-5 Cross-KV replay (FP32 mu + mu_bf_out) on _side_stream BEFORE waiting on route_stream.
        c5 = None
        if kv_early_pack is not None:
            wo5, wo_sq5, kv_a5, kv_b5, step_out, fr5 = kv_early_pack
            side = self._side_stream
            side.wait_stream(main)
            for z in (mu_bf_out, ro_nu_pack, lam_r,
                      d.q_win[0][2], d.k_win[0][2], d.v_win[0][2], d.lse_win[0][2], d.y_stack[5]):
                z.record_stream(side)
            with torch.cuda.stream(side):
                z2 = cross_kv_replay.prep_shared_z_proj_v3(mu_bf_out, wo5)
                c5 = cross_kv_replay.cross_key_query_stream_post_v3(
                    d.q_win[0][2], d.k_win[0][2], d.v_win[0][2],
                    d.lse_win[0][2], d.y_stack[5].view(d.batch, d.length, 8, 64),
                    wo_sq5, fr5, kv_a5, kv_b5, step_out,
                    lam_r, z2, ro_nu_pack,
                    w_local=CROSS_KV_WLOCAL, out_scale=(CROSS_KV_LONG_SCALE if d.length == 2048 else CROSS_KV_SHORT_SCALE),
                    out_dtype=torch.bfloat16)

        route_stream = self.route_pair_stream
        main.wait_stream(route_stream)
        step4, step6, v8a, v8m, sq5, sq6, sq7, sunit, r4_f5_factor, attn_writers_fp8 = rstream_pack
        self._attn_writers_fp8 = attn_writers_fp8
        for tensor in (*late_routes, *r5_routes, step4, step6, v8a, v8m, sq5, sq6, sq7, sunit, *attn_writers_fp8):
            tensor.record_stream(main)
        if r4_f5_factor is not None:
            r4_f5_factor.record_stream(main)
        routes = [(None, None)] * prepare_from + list(zip(late_routes[0].unbind(0), late_routes[1].unbind(0)))
        r5_pre = (v8a, v8m, v8b0, v8b1, sq5, sq6, sq7, sunit)

        if self._use_r4:
            # Static block-5 attention inputs on route_stream alongside Roots 6 and 5.
            route_stream.wait_stream(main)
            for z in (d.k_win[0][2], d.v_win[0][2], d.blocks[5], d.q_win[0][2], d.sq_win[0][2], d.y_stack[5],
                      w_out_t[4], r4_frame_bf16,
                      self._bf16_weights['transformer.h.5.attn.c_q'],
                      self._bf16_weights['transformer.h.5.attn.c_proj']):
                z.record_stream(route_stream)
            with torch.cuda.stream(route_stream):
                raw_own = self.block5_query_inputs(rows)
                shared_product, query_frame = bin_attention.project_weights(w_out_t[4], r4_frame_bf16, raw_own[1])
                val_table = bin_attention.value_table_direct(raw_own[3], raw_own[4], rows, self.s.chain_tokens)

            credit6, out6_sq = terminal_panels.root_credit(
                step6, self._root6_axis, self._packed6, routes[6][0], routes[6][1],
                lam_r, routes[7][0], routes[7][1],
                moments[4], meta6, r5_pre, g_top, self._replay_draw,
                gains67=self.route_sens.gains[2:4])
            credit5, control_all, sizes_all = root5_replay.replay_root5(
                *r5_pre, *self._fc5_norm, w_out_t[5], w_fc[6], w_out_t[6], w_fc[7], w_out_t[7],
                r5_routes[0][0], routes[6][0], routes[7][0],
                r5_routes[1][0], routes[6][1], routes[7][1],
                lam_r[5], lam_r[6], lam_r[7], moments[4], meta6, credit6, out6_sq, r4_f5_factor, rows, self._replay_draw,
                gains5=self.route_sens.gains[1])
            inside_rows, boost_all, take_all = pair_sampling.plan_positions(
                sizes_all, self._r4_qmc_offset, self.root4_positions, self._wide_order)
            main.wait_stream(route_stream)
            for z in (raw_own[2], raw_own[3], raw_own[4], shared_product, query_frame, val_table):
                z.record_stream(main)
            route_stream.wait_stream(main)
            preload, preload_act, k = self._deferred_inputs
            for z in (mids[4], mids[5], mids[6], mids[7], xL, target_w,
                      routes[6][0], routes[6][1], routes[7][0], routes[7][1],
                      step4, base, y, moments[0], moments[1], moments[2], moments[3], moments[4],
                      sq6, sq7, control_all, raw_own[0], take_all, r4_frame_bf16,
                      self._proj4, self._j4_bf16, self._cproj_fp8[0], self._cproj_fp8[1],
                      lam_r):
                z.record_stream(route_stream)
            # Overlap selected_payload on route_stream against route_prepare on main before visit_gluon_root.
            with torch.cuda.stream(route_stream):
                (picked_mids, picked_routes, picked_clean, steps, picked_base, picked_y, picked_moments,
                 control_sel, block5_sel, r4_xh4, r4_inv0, r4_inv, r4_xh5, r4_ctrl_h) = selected_payload.gather_and_project_root4(
                    mids, raw_own[0], routes, step4, base, y, moments, control_all, take_all, r4_frame_bf16)
            paired_routes = route_prepare.prepare_routes(preload, k,
                row_ids=inside_rows[0] if rows==2 else take_all, partner_ids=inside_rows[1] if rows==2 else None, row_length=t,
                gains=self.route_sens.gains[:2], act_stack=preload_act)
            r4_routes4, r4_routes5 = paired_routes[0].unbind(0)
            r4_clean4, r4_clean5 = paired_routes[1].unbind(0)
            self._r4_f5_ready.record(main)
            r4_routes4.record_stream(route_stream)
            r4_clean4.record_stream(route_stream)
            with torch.cuda.stream(route_stream):
                route_stream.wait_event(self._r4_f5_ready)
                change, q_inv0, q_inv = visit_gluon_root.fused_root_visit_change_fp8(
                    steps, self._proj4, self._j4_bf16, self._cproj_fp8[0][4], self._cproj_fp8[1][4],
                    r4_routes4, r4_clean4, r4_inv0, r4_inv, lam_r[5], block5_sel, r4_xh5)
                self._rot_ready.record(route_stream)
                r4_parts = visit_chain.split_parts_packed_indexed(
                    take_all, mids[6], mids[7], xL, target_w, moments[2], moments[3], sq6, sq7)
            r4_rot_pack, r4_payload, r4_prob, r4_proj_pack = bin_attention.prepare_selected_direct_rot(
                raw_own, inside_rows, s.query_keys, shared_product, query_frame,
                self.context_length, self.s.chain_tokens, precomputed_table=val_table)
            r4_kr, r4_rk, r4_sq = r4_rot_pack
            table, correction, gathered = r4_payload
            main.wait_event(self._rot_ready)
            for tensor in (picked_mids[5], picked_routes[6], picked_routes[7], picked_clean[6], picked_clean[7],
                           steps, picked_base, picked_y, picked_moments[0], picked_moments[1], picked_moments[4],
                           control_sel, block5_sel, r4_routes4, r4_routes5, r4_clean4, r4_clean5,
                           r4_xh4, r4_inv0, r4_inv, r4_xh5, r4_ctrl_h, change, q_inv0, q_inv):
                tensor.record_stream(main)
            add_weights = query_factored_gluon.fused_query_replay_factored_rot(
                change, steps, lam_r[5], r4_proj_pack[0], r4_proj_pack[1], r4_kr, r4_rk, r4_sq,
                q_inv0, q_inv, r4_prob, r4_routes4)
            main.wait_stream(route_stream)
            for z in r4_parts:
                z.record_stream(main)
            res_bf16 = visit_chain3.fused_resp_visit_readout_res(
                change, r4_frame_bf16, w_out_t[4], r4_routes4, steps, lam_r[5],
                picked_mids[5], w_fc[5], w_out_t[5], r4_routes5, r4_clean5, lam_r[6],
                add_weights, table, w_fc[6], w_out_t[6], picked_routes[6], picked_clean[6], lam_r[7],
                w_fc[7], w_out_t[7], picked_routes[7], picked_clean[7], picked_moments[4],
                *r4_parts, gathered, correction,
                picked_base, picked_y, picked_moments[0], picked_moments[1], r4_ctrl_h)
            visit_chain3.recon_scatter_frame(
                res_bf16, control_sel, r4_frame_bf16, boost_all, control_all, take_all,
                bm=64, bn=64, corr_scale=self.r4_corr_scale)
        else:
            credit6, out6_sq = terminal_panels.root_credit(
                step6, self._root6_axis, self._packed6, routes[6][0], routes[6][1],
                lam_r, routes[7][0], routes[7][1],
                moments[4], meta6, r5_pre, g_top, self._replay_draw,
                gains67=self.route_sens.gains[2:4])
            credit5, control_all, _ = root5_replay.replay_root5(
                *r5_pre, *self._fc5_norm, w_out_t[5], w_fc[6], w_out_t[6], w_fc[7], w_out_t[7],
                r5_routes[0][0], routes[6][0], routes[7][0],
                r5_routes[1][0], routes[6][1], routes[7][1],
                lam_r[5], lam_r[6], lam_r[7], moments[4], meta6, credit6, out6_sq, None, rows, self._replay_draw,
                gains5=self.route_sens.gains[1], write_out4=False)
        if c5 is None:
            roots = [control_all] * 5 + [credit5, credit6, g_top]
            out = dict(enumerate(roots))
            embedding, operands = root_carry.embed(roots, lam_r, lam_0, e, s.chain_sigma)
            out['operands'] = operands
            out['mlp_operands'] = operands
            out['emb'] = embedding
            return out
        main.wait_stream(side)
        c5.record_stream(main)
        embedding, attn_operands, mlp_operands = root_carry.embed_with_cross_fused(
            (control_all, credit5, credit6, g_top), c5, lam_r, lam_0, e, s.chain_sigma)
        return {4: control_all, 5: credit5, 6: credit6, 7: g_top,
                'operands': attn_operands, 'mlp_operands': mlp_operands,
                'c5': c5, 'emb': embedding}
    def block5_query_inputs(self, rows):
        """Zero-copy block 5 query-replay views directly from forward window buffers and published weights."""
        d = self.capture
        length = self.s.chain_tokens
        cos, sin = self.rope_tables(d.length, repeat=length // d.length)
        prefix = 'transformer.h.5.attn.'
        return (d.blocks[5].reshape(rows * length, -1), self._bf16_weights[prefix + 'c_q'],
                d.k_win[0][2], d.v_win[0][2], self._bf16_weights[prefix + 'c_proj'],
                cos, sin, self.model.window_sizes[5][0],
                d.q_win[0][2], d.sq_win[0][2], d.length, d.y_stack[5], d.lse_win[0][2])
    def estimate(self, x, y):
        d, model = self.capture, self.model
        x, y = x.view(-1, self.context_length), y.view(-1, self.context_length)
        need_r4_sizes = self._use_r4 and (self.root4_positions < 2048)
        d.capture(x, y, need_r4_conc=need_r4_sizes)
        L = model.config.n_layer
        yf = y.flatten()
        e = d.outputs['transformer.wte'].flatten(0, 1)
        x0 = d.outputs['x0'].flatten(0, 1)
        mids = [None if i < 4 else d.outputs[f'transformer.h.{i}.mlp.clean_mid'].flatten(0, 1) for i in range(L)]
        outs = [d.outputs[f'transformer.h.{i}.mlp.clean_out'].flatten(0, 1) for i in range(L)]
        count = self.s.route_k_late  # every scored block keeps only its strongest route_k_late
        prepare_from = 6
        self._deferred_inputs = (d.hid_stack[4:prepare_from], d.act_stack[4:prepare_from], count)
        main = torch.cuda.current_stream()
        # Pre-launch block-5 key-move & wo_col_sq prep on _side_stream to overlap probe_moments() + rstream.
        kv_early_pack = None
        if self._use_kv:
            cos_t, sin_t = self.rope_tables(d.length, cols=32)
            side = self._side_stream
            side.wait_stream(main)
            blk5, k5, ki5 = d.blocks[5], d.k_win[0][2], d.key_inv[0][2]
            w_k5 = self._bf16_weights['transformer.h.5.attn.c_k']
            w_o5 = self._bf16_weights['transformer.h.5.attn.c_proj']
            fr5 = self._kv_frame_bf16
            lm_bf = self._bf16_weights['lm_head']
            xL_cur = outs[-1]
            for z in (cos_t, sin_t, blk5, k5, ki5, w_k5, w_o5, fr5, xL_cur, lm_bf, yf):
                z.record_stream(side)
            with torch.cuda.stream(side):
                kv_early_pack = cross_kv_replay.prep_kv_early(
                    blk5, k5, ki5, w_k5, fr5, w_o5, cos_t, sin_t, self.s.chain_sigma,
                    xL=xL_cur, lm_head_bf16=lm_bf, labels=yf)
        rstream = self.route_pair_stream
        rstream.wait_stream(main)
        forward5 = (d.outputs['root4_concentration'], d.sq_win[0][2]) if need_r4_sizes else ()
        for z in (d.hid_stack, d.act_stack, d.n2_stack, mids[4], mids[5], mids[6], mids[7], *forward5, self._terminal_writers, self.route_sens.gains):
            z.record_stream(rstream)
        with torch.cuda.stream(rstream):
            late_routes = route_prepare.prepare_routes(d.hid_stack[prepare_from:], count, gains=self.route_sens.gains[2:4], act_stack=d.act_stack[prepare_from:])
            r5_routes = route_prepare.prepare_routes(d.hid_stack[5:6], 16, gains=self.route_sens.gains[1:2], act_stack=d.act_stack[5:6])
            step4, step6, v8a, v8m, sq5, sq6, sq7, sunit = clean_anchor.fused_steps_pack_m567(
                mids[4], mids[5], mids[6], mids[7], self.s.chain_sigma, self.width)
            r4_f5_factor = query_context.root4_position_factor(*forward5) if need_r4_sizes else None
            attn_writers_fp8 = initial_hub.prepare_writers_fp8(self._terminal_writers[1:], live3=128)
            n2_f8_t = attention_wire.prepare_n2_5L_e4m3_t(d.n2_stack)
        rstream_pack = (step4, step6, v8a, v8m, sq5, sq6, sq7, sunit, r4_f5_factor, attn_writers_fp8)
        fn_bf16 = d.inputs['lm_head_bf16']
        def _launch_write_lm_head(head_tensor):
            rest_pack = self._rest_pack_stream
            rest_pack.wait_stream(main)
            for z in (head_tensor, fn_bf16, self._packed, *self._lm_scale):
                z.record_stream(rest_pack)
            with torch.cuda.stream(rest_pack):
                self.attention_layout.write_lm_head(head_tensor, fn_bf16, self._packed, self._lm_scale)
                self.cut_symm.compute_lm_col_local()
        d.clean_loss, head, g_top = self.probe_moments(outs[-1], yf, on_head_ready=_launch_write_lm_head)
        d.outputs.pop('lm_head')
        rest_pack = self._rest_pack_stream
        rest_pack.wait_stream(main)
        if self._use_kv:
            rest_pack.wait_stream(self._side_stream)
        if getattr(self, '_lm_ready', None) is not None:
            self._lm_ready.record(rest_pack)
        chain = self.chain_credits(e, mids, outs, late_routes, r5_routes, prepare_from, yf, g_top, rstream_pack, kv_early_pack=kv_early_pack)
        self._n2_f8_t_cur = n2_f8_t
        self.chain_gradients(chain, g_top, x0, outs)
    def chain_gradients(self, chain, g_top, x0, outs):
        """The estimate's weight gradients from the chain's block credits (packed directly into the bf16 wire)."""
        d, model = self.capture, self.model
        lam_r = model.resid_lambdas.float()
        main = torch.cuda.current_stream()
        rstream = self.route_pair_stream
        rest_pack = self._rest_pack_stream
        ve_x = [d.inputs[f'transformer.h.{i}.attn.ve_gate'] for i in attention_wire.VE_LAYERS]
        ve_z = [d.outputs[f'transformer.h.{i}.attn.ve_gate'] for i in attention_wire.VE_LAYERS]
        # Hoist _wte_scatter_kernel onto idle rest_pack at start of chain_gradients (disjoint wte slot in _dest5_buf!)
        rest_pack.wait_stream(main)
        for z in (d.inputs['transformer.wte'], chain['emb'], self._dest5_buf, self._divisor, self._packed):
            z.record_stream(rest_pack)
        with torch.cuda.stream(rest_pack):
            self.attention_layout.scatter_wte_only(
                d.inputs['transformer.wte'], chain['emb'], self._dest5_buf, self._divisor, self._packed)
        if not hasattr(self, '_arc_stream'):
            self._arc_stream = torch.cuda.Stream(device=self.device)
        arc_s = self._arc_stream
        arc_box = []
        ve_part_box = []

        def after_keyscan():  # overlap MLP hidden credits + reader GEMMs, pre-hc_done TC2048 on _arc_stream, AND ve_gate on rest_pack!
            p1 = 'transformer.h.1.mlp.'
            x1 = d.outputs[p1 + 'clean_mid'].view(-1, 512)
            xx1 = d.outputs[p1 + 'xx']
            ic_u = d.outputs[p1 + 'ic_u']
            cfc1 = self._bf16_weights[p1 + 'c_fc']
            arc_raw = torch.empty((d.hid_stack.shape[1], 2048), device=self.device, dtype=torch.bfloat16)
            arc_s.wait_stream(main)
            for z in (x1, xx1, ic_u, cfc1, arc_raw):
                z.record_stream(arc_s)
            with torch.cuda.stream(arc_s):
                rr1 = cut_mlp.tc2048_rr(cfc1)
            rstream.wait_stream(main)
            for z in (d.hid_stack, *chain['mlp_operands'], lam_r, *self._cproj_fp8, d.word_plan[1],
                      d.act_stack[0], d.n2_stack, *self._product_scale, self._early_wire, arc_raw):
                z.record_stream(rstream)
            with torch.cuda.stream(rstream):
                fc0, fc_e5m2_t = cut_mlp.hidden_credits_e5m2_t(
                    d.hid_stack, *chain['mlp_operands'], lam_r, *self._cproj_fp8,
                    word_slots=d.word_plan[1], token_activations=d.act_stack[0], raw_1=arc_raw)
                hc_done = torch.cuda.Event()
                hc_done.record(rstream)
                attention_wire.reader_mlp_products_fp8_t(
                    fc0, fc_e5m2_t, d.n2_stack, self._product_scale, self._mlp_packets, n2_f8_t=self._n2_f8_t_cur)
            arc_s.wait_event(hc_done)
            with torch.cuda.stream(arc_s):
                mm1, cx1 = cut_mlp.tc2048_compute(xx1, cfc1, rr1, ic_u, arc_raw)
                arc_ready = torch.cuda.Event()
                arc_ready.record(arc_s)
                arc_box.append((mm1, cx1, x1, arc_ready))
            rest_pack.wait_stream(main)
            for z in (*ve_z, *ve_x, self._gate_dots):
                z.record_stream(rest_pack)
            with torch.cuda.stream(rest_pack):
                ve_part_box.append(self.attention_layout.ve_gate_reduce_only(
                    ve_z, ve_x, self._gate_dots, d.inputs['transformer.wte'].numel(), self.device))

        def after_scan(prepared):  # overlap MLP writer GEMMs with projected + token_value and fused TC2048 apply!
            attn_proj, mlp_proj46 = prepared
            mm1, cx1, x1, arc_ready = arc_box[0]
            main.wait_event(arc_ready)
            mm1.record_stream(main); cx1.record_stream(main)
            w1_new, m0_new = cut_mlp.arc_finish_apply_credits(mm1, cx1, x1, attn_proj[1], attn_proj[0], lam_r)
            self._writer_credit = list(attn_proj.unbind(0))
            self._writer_credit[1] = w1_new
            mlp_writers = (m0_new, *attn_proj[1:4].unbind(0), *mlp_proj46.unbind(0), attn_proj[7])
            rstream.wait_stream(main)
            for z in (attn_proj, mlp_proj46, w1_new, m0_new, d.act_stack, *self._product_scale, self._early_wire):
                z.record_stream(rstream)
            with torch.cuda.stream(rstream):
                attention_wire.writer_mlp_products(mlp_writers, d.act_stack, self._product_scale, self._mlp_packets)
                self.cut_symm.compute_mlp_sq_local()
                if hasattr(self, '_early_ready'):
                    self._early_ready.record()

        scalars = self.fused_descending_key_values(chain, g_top, x0, outs, after_keyscan, after_scan)
        rest_pack.wait_stream(main)
        for z in (self._dest5_buf, scalars[0], scalars[1], self._divisor, self._packed):
            z.record_stream(rest_pack)
        with torch.cuda.stream(rest_pack):
            self.attention_layout.pack_rest(
                d.inputs['transformer.wte'], chain['emb'], self._dest5_buf,
                self._ve_gate_outs, ve_x, self._gate_dots, scalars[0], scalars[1], self._divisor, self._packed,
                pre_wte=True, ve_part=ve_part_box[0])
            if getattr(self, '_rest_ready', None) is not None:
                self._rest_ready.record()
        self.internals()
        main.wait_stream(rest_pack)
        main.wait_stream(rstream)


# BatchedAnvil's momentum schedule, scaled to its own length: (updates, momentum warm-up, cool-down, the update from
# which the fast and slow momenta are blended, the fast one at fast_weight).
RUN = (1194, 240, 50, 514)


HEAD_POLAR = ('q', 'k')  # the Cut ANVIL's polar per head for c_q and c_k: each head's c_q and c_k rows orthogonalized
# together (their own ANVIL batch, interleaving q and k per block)
LANE_BETA = 0.9  # ANVIL's lane energy EMA decay (NorMuon's beta2: 0.95)


def rotary_key_gain(head_dim, window):
    """Per rotary pair of a key head, spread(2048) / spread(1024), where spread(n) is sqrt(1 - |mean phase|^2) of the
    pair over the causal lags of an n-token context within window; tiled over the head's two halves.
    polar_kernels.run_qk_anvil applies it to the key matrices' updates while the Cut's contexts are 1,024 tokens
    (train_stages sets it to 1 at the switch to 2,048)."""
    frequencies = 10000.0 ** (-2.0 * np.arange(head_dim // 2) / head_dim)

    def spread(length):
        lags = np.arange(min(window, length - 1) + 1)
        # In one triangular causal attention matrix, lag l occurs length-l times.
        mass = length - lags
        mean_phase = np.average(np.exp(1j * lags[:, None] * frequencies), axis=0, weights=mass)
        return np.sqrt(np.maximum(0.0, 1.0 - np.abs(mean_phase) ** 2))

    return np.tile(spread(2048) / spread(1024), 2)



NCCL_ENV = {'NCCL_PROTO': 'LL128'}


def nccl_options():
    """The collectives' internal stream at high priority (their CTAs take free SMs first)."""
    options = torch.distributed.ProcessGroupNCCL.Options()
    options.is_high_priority_stream = True
    return options
CUT_GROUPS = {}


def cut_group(name):
    """The Cut update's collectives `name` on a communicator of their own, so that they do not queue behind the
    update's other collectives (as the identity phase's all-gathers). Made and exercised before the timer."""
    if name not in CUT_GROUPS:
        group = dist.new_group(pg_options=nccl_options())
        probe = torch.zeros(64, device='cuda', dtype=torch.bfloat16)
        dist.all_reduce(probe, group=group)
        torch.cuda.synchronize()
        CUT_GROUPS[name] = group
    return CUT_GROUPS[name]


PREFETCH_PRIORITY = -1  # the staging stream's priority (high: its kernels take free SMs first)


@triton.jit
def _share_query_key(W, Published, Phase, Scalars, Recv=None):
    """Project and publish each query–key pair, refitting its rotation while the weight decay is positive."""
    pair = tl.program_id(0)
    start = (pair // 32 * 64 + pair % 32) * 512
    x = start + tl.arange(0, 512)
    y = x + 32 * 512
    k = 512 * 512
    qx, qy = tl.load(W + x), tl.load(W + y)
    kx, ky = tl.load(W + k + x), tl.load(W + k + y)
    phase = tl.load(Phase + pair)
    if tl.load(Scalars + 6) > 0:
        phase = libdevice.atan2(tl.sum(qx * ky - qy * kx, 0), tl.sum(qx * kx + qy * ky, 0))
        tl.store(Phase + pair, phase)
    c, s = tl.cos(phase), tl.sin(phase)
    qx, qy = 0.5 * (qx + c * kx + s * ky), 0.5 * (qy + c * ky - s * kx)
    kx, ky = c * qx - s * qy, s * qx + c * qy
    offsets = (x, y, k + x, k + y)
    values = (qx, qy, kx, ky)
    for i in tl.static_range(4):
        tl.store(W + offsets[i], values[i])
        tl.store(Published + offsets[i], values[i])
        if Recv is not None:
            tl.store(Recv + offsets[i], values[i])


def _choose_links(qk,vo,ve,banks):
    # Fixed adjacent content sharing; select stronger physical writer for each pair but always publish equal Q/K.
    h=torch.arange(8,device=qk[0].device);p=h^1;v=vo[0].reshape(8,64,512);w=vo[1].T.reshape(8,64,512);power=v@v.mT
    if ve is not None:
        u=ve.float().reshape(-1,8,64).transpose(0,1);power=power+(u.mT@u)*(512./u.shape[1])
    E=(power*(w@w.mT)).sum((1,2));ka=torch.where(E>E[p],h,p);ka=torch.where(E==E[p],h&~1,ka)
    four=E.view(2,4).argmax(1)*1+torch.arange(2,device=h.device)*4;gather4=four.repeat_interleave(4)
    ka=torch.where(h<4,ka,gather4)
    for W in (qk,*banks):
        for a in W:
            a.copy_(a.reshape(8,64,512).index_select(0,ka).reshape(512,512))

class BatchedAnvil(torch.optim.Optimizer):
    def __init__(self, params, lr, weight_decay, steps, polar_margin, fast_weight):
        super().__init__(params, dict(lr=lr, weight_decay=weight_decay))
        self.total, self.warmup, self.cooldown, self.engage = (round(k * steps / RUN[0]) for k in RUN)
        self.polar_margin, self.fast_weight = polar_margin, fast_weight
        self.t = 0

    def prepare_scalar_schedule(self, warmdown, final, decay_factors):
        group = self.param_groups[0]
        device = group['params'][0].device
        rows = []
        for t in range(self.total):
            lo, hi, cool = .85, .90, self.total - self.cooldown
            beta = lo + (hi - lo) * t / self.warmup if t < self.warmup else hi
            if t > cool:
                beta = hi - (hi - lo) * (t - cool) / self.cooldown
            fast_beta, weight = (.85, self.fast_weight) if t >= self.engage else (beta, 1.0)
            left = (self.total - (t + 1) + 1) / self.total
            factor = final + (1 - final) * (min(1.0, left / warmdown) ** 1.35)
            rows.append([beta, fast_beta, .98, weight, LANE_BETA,
                group['lr'] * factor, group['weight_decay'] * decay_factors[t]])
        self.scalar_schedule = torch.tensor(rows, dtype=torch.float32, device=device)
        by_shape = {}
        for p in group['params']:
            by_shape.setdefault((tuple(p.shape), self.head_ids.get(id(p), 1)), []).append(p)
        self.batches = []
        for (shape, heads), params in by_shape.items():
            lanes = 1 if shape[0] >= shape[1] else 0
            stacked = torch.stack([p.data for p in params])
            for i, p in enumerate(params):
                p.data = stacked[i]
            fast = torch.zeros(len(params), *shape, device=device)
            state = dict(fast=fast, slow=torch.zeros_like(fast))
            if shape[0] != shape[1]:
                state['energy'] = torch.zeros_like(fast.mean(lanes + 1, keepdim=True))
            ratio = max(1, shape[0] / shape[1]) ** .5
            world, rank = dist.get_world_size(), dist.get_rank()
            per = len(params) // world
            state['agree_ema'] = torch.zeros(heads if heads > 1 else per, device=device)  # cross-rank coherence EMA
            if shape == (2048, 512):
                state['gauge_alpha'] = torch.ones(shape[0], device=device)  # (the hidden units' last rescaling)
            owned = params[rank * per:(rank + 1) * per]
            if heads > 1:  # (owned: this rank's block's c_q and c_k; the rotary gain is 1 on c_q)
                state['col_energy'] = torch.zeros(heads, 1, shape[1], device=device)
                gains = [np.ones(shape[0]), np.tile(rotary_key_gain(shape[0] // heads, self.key_window), heads)]
                self.rotary_gain = torch.tensor(np.stack(gains), device=device, dtype=torch.float32)[:, :, None]
                self.qk_step_ratio = torch.full((len(owned), 1, 1), ratio, device=device, dtype=torch.float32)
            step_ratios = [ratio * (0.5 if id(p) in self.half_step_writers else 1.0) for p in owned]
            self.batches.append((params, state, step_ratios))
        self.store_rank_major()
        self.attention_sizes = [128 if r in (0, 2) else self.rank_chunks[0] for r in range(world)]
        self.attention_sizes[1] = 3 * 512 * 512
        self.attention_sizes[3] = 3 * 128 * 512
        self.attention_receive_sizes = [self.attention_sizes[rank]] * world
        self.mlp_sizes = [2 * cut_mlp.INPUT_UNITS * 512, self.rank_chunks[1], 128, 128] + [self.rank_chunks[1]] * 4
        # The attention matrices' bf16 publication: this rank's send buffer (attn_send_views[k]: batch k's two matrices,
        # c_q and c_k, then c_v and c_proj) and the all-gather's output (attn_recv_bf16[i]: block i's four).
        width = self.batches[0][0][0].shape[0]
        self.attn_send_bf16 = torch.empty(self.rank_chunks[0], device=device, dtype=torch.bfloat16)
        self.attn_send_views = self.attn_send_bf16.view(2, 2, width, width)
        self.attn_recv_bf16 = torch.empty((dist.get_world_size(), 4, width, width), device=device, dtype=torch.bfloat16)

    def initialize_attn_publication(self, async_op=False):
        self.attn_send_bf16.copy_(self.rank_stores[0].view(dist.get_world_size(), -1)[dist.get_rank()])
        self.cut_symm.publish_attn_weights_full(self.attn_send_bf16)
        return None

    def store_rank_major(self):
        """Two communicator groups, the attention matrices [c_q, c_k, c_v, c_proj] and the MLP matrices [c_fc, c_proj].
        Each group's weights move into one buffer in which rank r's chunk holds block r's matrices, and every
        parameter becomes a view of its slot."""
        world = dist.get_world_size()
        # Shape grouping creates batches for Q/K, V/O, the MLP reader, and the MLP writer, in model order.
        self.rank_groups = [(0, 1), (2, 3)]
        first = self.batches[0][0][0]
        self.rank_group_of, self.rank_offsets, self.rank_chunks = {}, {}, []
        self.rank_stores = []
        for g, ks in enumerate(self.rank_groups):
            chunk = 0
            for k in ks:
                params = self.batches[k][0]
                self.rank_group_of[k], self.rank_offsets[k] = g, chunk
                chunk += len(params) // world * params[0].numel()
            self.rank_chunks.append(chunk)
            self.rank_stores.append(torch.empty(world * chunk, device=first.device, dtype=first.dtype))
        for k, (params, *_) in enumerate(self.batches):
            g, per = self.rank_group_of[k], len(params) // world
            for i, p in enumerate(params):
                r, j = divmod(i, per)
                start = r * self.rank_chunks[g] + self.rank_offsets[k] + j * p.numel()
                slot = self.rank_stores[g][start:start + p.numel()].view_as(p)
                slot.copy_(p.data)
                p.data = slot

    def receive_rank_major(self):
        """Each group's all-to-all inbox ((world, chunk), bf16, as the gradient wire) and each batch's per-sender
        shard view."""
        world = dist.get_world_size()
        self.rank_receives = [torch.zeros((world, chunk), dtype=torch.bfloat16, device=self.rank_stores[0].device)
                              for chunk in self.rank_chunks]
        count = sum(self.attention_receive_sizes)
        if dist.get_rank() in (1, 3):
            self.attention_inbox = self.rank_receives[0].new_zeros(count)
        else:
            self.attention_inbox = self.rank_receives[0].flatten()[:count]
        self.shard_buffers = [self.shard_view(k, self.rank_receives) for k in range(len(self.batches))]

    def rank_major_order(self):
        """The batches' parameters in storage order (groups, rank chunks, batches, shard rows)."""
        world = dist.get_world_size()
        return [p for ks in self.rank_groups for r in range(world) for k in ks
                for p in self.batches[k][0][r * (len(self.batches[k][0]) // world):
                                            (r + 1) * (len(self.batches[k][0]) // world)]]

    def shard_view(self, k, buffers=None):
        """This rank's shard rows of batch k, in the weights' storage (buffers is None) or as a (world, per, *shape)
        view of its group's all-to-all inbox buffers[g] of shape (world, chunk)."""
        params, g = self.batches[k][0], self.rank_group_of[k]
        world = dist.get_world_size()
        per = len(params) // world
        if buffers is None:
            start = self.rank_offsets[k] + dist.get_rank() * self.rank_chunks[g]
            return self.rank_stores[g][start:start + per * params[0].numel()].view(per, *params[0].shape)
        if g == 1 and dist.get_rank() == 0:
            shape = (cut_mlp.INPUT_UNITS, 512) if k == 2 else (512, cut_mlp.INPUT_UNITS)
            packets = buffers[g].flatten()[:world * self.mlp_sizes[0]].view(world, 2, -1)
            return packets[:, k - 2].view(world, 1, *shape)
        start = self.rank_offsets[k]
        return buffers[g][:, start:start + per * params[0].numel()].view(world, per, *params[0].shape)

    def run_attn_ops(self):
        """Update and publish each rank's attention weights. Project block 1's key gradients and weights onto its
        four-frequency bands and block 3's query and key weights onto their paired rotations."""
        k0, k1 = self.rank_groups[0]  # the batch of c_q and c_k, and the batch of c_v and c_proj
        rank, per = dist.get_rank(), len(self.batches[k0][0]) // dist.get_world_size()
        sl = slice(rank * per, (rank + 1) * per)  # this rank's two matrices in either batch
        st0, st1 = self.batches[k0][1], self.batches[k1][1]
        r1_v, r1_o = self.batches[k1][2]
        vo_grad = self.attention_inbox.view(8, 3, 512, 512)[:, 1:] if rank == 1 else self.shard_grads[k1]
        cur = torch.cuda.current_stream()
        self._vo_stream.wait_stream(cur)
        with torch.cuda.stream(self._vo_stream):
            if rank == 3:
                polar_kernels._unpack_rank3_attn_kernel[(16, 2, 8)](
                    self.attention_inbox, self.rank_receives[0], KIND_BASE=1, num_warps=4)
            polar_kernels.run_vo_anvil(
                vo_grad, self.shard_view(k1), self.attn_send_views[k1],
                st1['fast'][sl], st1['slow'][sl], st1['agree_ema'], self._vo_precond,
                self._scalars, r1_v, r1_o, self.polar_margin, pair_steps=rank == 4,
                recv1=self.attn_self_recv_views[k1])
        if rank == 3:
            polar_kernels._unpack_rank3_attn_kernel[(16, 1, 8)](
                self.attention_inbox, self.rank_receives[0], KIND_BASE=0, num_warps=4)
        if rank != 1:
            polar_kernels.run_qk_anvil(
                self.shard_grads[k0], self.shard_view(k0), self.attn_send_views[k0],
                st0['fast'][sl], st0['slow'][sl], st0['agree_ema'], st0['col_energy'],
                self.qk_step_ratio, self.rotary_gain, self._scalars, self.polar_margin,
                recv0=self.attn_self_recv_views[k0])
        if rank == 3:
            _share_query_key[(256,)](
                self.shard_view(k0), self.attn_send_views[k0], self.key_phase, self._scalars,
                Recv=self.attn_self_recv_views[k0])
        cur.wait_stream(self._vo_stream)

    def run_mlp_ops(self):
        """Update this rank's MLP matrices and bf16 publications. Keep both weight norm vectors locally for rescaling."""
        k0, k1 = self.rank_groups[1]  # the batches of c_fc and of mlp.c_proj
        rank, per = dist.get_rank(), len(self.batches[k0][0]) // dist.get_world_size()
        sl = slice(rank * per, (rank + 1) * per)  # this rank's matrix in either batch
        (_, st0, (r0,)), (_, st1, (r1,)) = self.batches[k0], self.batches[k1]
        pub = self.mlp_publication
        polar_kernels.run_mlp_anvil(
            self.shard_grads[k0], self.shard_grads[k1],
            self.shard_view(k0), self.shard_view(k1), pub.send_views[0], pub.send_views[1],
            st0['fast'][sl], st1['fast'][sl], st0['slow'][sl], st1['slow'][sl],
            st0['agree_ema'], st1['agree_ema'], st0['gauge_alpha'],
            st0['energy'][sl], st1['energy'][sl], pub.weight_norms,
            self._scalars, r0, r1, self.polar_margin, self.writer_axis,
            recv0=pub.recv_self_views[0], recv1=pub.recv_self_views[1])

    def run_attn_ops_v5(self):
        """V5 NVSwitch multimem.ld_reduce Attention ANVIL + local_sq + fused multimem.st (ZERO 8-peer P2P on R3..R7 & R1 VO!)."""
        k0, k1 = self.rank_groups[0]
        rank, per = dist.get_rank(), len(self.batches[k0][0]) // dist.get_world_size()
        sl = slice(rank * per, (rank + 1) * per)
        st0, st1 = self.batches[k0][1], self.batches[k1][1]
        r1_v, r1_o = self.batches[k1][2]
        cs = self.cut_symm
        cur = torch.cuda.current_stream()
        if rank == 3:
            cs.reduce_rank3_mm()
        self._vo_stream.wait_stream(cur)
        with torch.cuda.stream(self._vo_stream):
            if rank == 3:
                polar_kernels.run_vo_anvil_rank3_v5(
                    cs.rank3_cv_buf, cs.rank3_co_buf, cs.attn_vo_sq_mc_self,
                    self.shard_view(k1), cs.attn_recv_mc_self_vo,
                    st1['fast'][sl], st1['slow'][sl], st1['agree_ema'], self._vo_precond,
                    self._scalars, r1_v, r1_o, self.polar_margin)
            else:
                polar_kernels.run_vo_anvil_v5(
                    cs.attn_vo_mc_self, cs.attn_vo_sq_mc_self,
                    self.shard_view(k1), cs.attn_recv_mc_self_vo,
                    st1['fast'][sl], st1['slow'][sl], st1['agree_ema'], self._vo_precond,
                    self._scalars, r1_v, r1_o, self.polar_margin, pair_steps=rank == 4)
        if rank == 1:
            pass
        elif rank == 3:
            polar_kernels.run_qk_anvil_rank3_v5(
                cs.rank3_ck_buf, cs.attn_qk_sq_mc_self,
                self.shard_view(k0), self.attn_send_views[k0],
                st0['fast'][sl], st0['slow'][sl], st0['agree_ema'], st0['col_energy'],
                self.qk_step_ratio, self.rotary_gain, self._scalars, self.polar_margin,
                recv0=self.attn_self_recv_views[k0])
            _share_query_key[(256,)](
                self.shard_view(k0), self.attn_send_views[k0], self.key_phase, self._scalars,
                Recv=self.attn_self_recv_views[k0])
            cs.publish_attn_qk_postproj(self.attn_send_bf16)
        else:
            anvil5 = polar_kernels.paired_qk_v5 if rank in (7,) else polar_kernels.run_qk_anvil_v5
            anvil5(
                cs.attn_wire_mc_self, cs.attn_qk_sq_mc_self,
                self.shard_view(k0), cs.attn_recv_mc_self_qk,
                st0['fast'][sl], st0['slow'][sl], st0['agree_ema'], st0['col_energy'],
                self.qk_step_ratio, self.rotary_gain, self._scalars, self.polar_margin)
        cur.wait_stream(self._vo_stream)

    def run_mlp_ops_v5(self):
        """V5 NVSwitch multimem.ld_reduce MLP ANVIL + local_sq + fused multimem.st (ZERO 8-peer P2P!)."""
        k0, k1 = self.rank_groups[1]
        rank, per = dist.get_rank(), len(self.batches[k0][0]) // dist.get_world_size()
        sl = slice(rank * per, (rank + 1) * per)
        (_, st0, (r0,)), (_, st1, (r1,)) = self.batches[k0], self.batches[k1]
        pub = self.mlp_publication
        cs = self.cut_symm
        units = cut_mlp.INPUT_UNITS if rank == 0 else 2048
        polar_kernels.run_mlp_anvil_v5(
            cs.mlp_wire_mc_self, cs.mlp_sq_mc_self, units,
            self.shard_view(k0), self.shard_view(k1), cs.mlp_recv_mc_self0, cs.mlp_recv_mc_self1,
            st0['fast'][sl], st1['fast'][sl], st0['slow'][sl], st1['slow'][sl],
            st0['agree_ema'], st1['agree_ema'], st0['gauge_alpha'],
            st0['energy'][sl], st1['energy'][sl], pub.weight_norms,
            self._scalars, r0, r1, self.polar_margin, self.writer_axis)

    @torch.no_grad()
    def capture_unified_update_graph(self, updater):
        """Capture TWO V4 CUDA graphs:
        1. _mlp_v4_graph (ch=4,5): launched at _early_ready on _early_stream (overlaps est_graph tail -> overlapped with replay).
        2. _post_est_graph (ch=0,1): Attn V4 (Ranks 1,3..7) || sharded 5-table CutAdam ('r02' or '8way') + 1-CTA small+clock."""
        rank = dist.get_rank()
        has_attn = rank not in (0, 2)
        cs = self.cut_symm
        saved_u = updater.snapshot()
        saved_anvil = [{key: x.clone() for key, x in state.items()} for _, state, *_ in self.batches]
        saved_stores = [x.clone() for x in self.rank_stores]
        saved_attn_send = self.attn_send_bf16.clone()
        saved_mlp_send = self.mlp_publication.send.clone()
        saved_mlp_norms = self.mlp_publication.weight_norms.clone()
        saved_tbl5 = cs.tbl5_slab.clone()
        saved_key_phase = self.key_phase.clone() if rank == 3 else None
        saved_kb_inputs = self.key_band_inputs.clone() if rank == 1 else None

        s_main = torch.cuda.Stream()

        def _lm_body():
            cs.pool.barrier(channel=3)
            updater.run_lm_head_sharded(cs, use_lm_clock=True)

        has_mlp = rank not in (2, 3)
        def _mlp_body():
            cs.pool.barrier(channel=4)
            if has_mlp:
                self.run_mlp_ops_v5()
            cs.pool.barrier(channel=5)

        def _rest_body():
            cs.pool.barrier(channel=2)
            updater.run_5tbl_fused_persist(cs)
            updater.run_small_and_clock(cs)
            cs.pool.barrier(channel=6)

        def _post_body():
            cs.pool.barrier(channel=0)
            if has_attn:
                self.run_attn_ops_v5()
            cs.pool.barrier(channel=1)

        def _restore_all():
            updater.restore(saved_u)
            for (_, state, *_), prev in zip(self.batches, saved_anvil):
                for key, value in prev.items():
                    state[key].copy_(value)
            for dst, src in zip(self.rank_stores, saved_stores):
                dst.copy_(src)
            self.attn_send_bf16.copy_(saved_attn_send)
            self.mlp_publication.send.copy_(saved_mlp_send)
            self.mlp_publication.weight_norms.copy_(saved_mlp_norms)
            cs.tbl5_slab.copy_(saved_tbl5)
            if rank == 3:
                self.key_phase.copy_(saved_key_phase)
            if rank == 1:
                self.key_band_inputs.copy_(saved_kb_inputs)
            cs.publish_attn_weights_full(self.attn_send_bf16)
            cs.publish_mlp_weights_full(self.mlp_publication.send)

        enabled = torch.are_deterministic_algorithms_enabled()
        warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
        try:
            torch.use_deterministic_algorithms(True)
            s_main.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s_main):
                for _ in range(2):
                    _restore_all()
                    _lm_body()
                    _mlp_body()
                    _rest_body()
                    _post_body()
            torch.cuda.current_stream().wait_stream(s_main)
            torch.cuda.synchronize()
            _restore_all()
            torch.cuda.synchronize()
            dist.barrier()
            self._lm_v5_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._lm_v5_graph, stream=s_main):
                _lm_body()
            self._mlp_v4_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._mlp_v4_graph, stream=s_main):
                _mlp_body()
            self._rest_v5_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._rest_v5_graph, stream=s_main):
                _rest_body()
            self._post_est_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._post_est_graph, stream=s_main):
                _post_body()
            with torch.cuda.stream(s_main):
                self._lm_v5_graph.replay()
                self._mlp_v4_graph.replay()
                self._rest_v5_graph.replay()
                self._post_est_graph.replay()
            torch.cuda.synchronize()
            dist.barrier()
            _restore_all()
            cs.packed.zero_()
            cs.early_wire.zero_()
            cs.lm_col_f32.zero_()
            cs.mlp_sq_f32.zero_()
            cs.attn_sq_f32.zero_()
            cs.clear_rank3_wire()
            torch.cuda.synchronize()
            dist.barrier()
        finally:
            torch.use_deterministic_algorithms(enabled, warn_only=warn_only)

    @torch.no_grad()
    def capture_shard_graphs(self):
        """Capture each active owner's attention (blocks 1 and 3–7) and MLP (blocks 0, 1 and 4–7) updates on zero
        inboxes. Warm the value and writer metrics on seed weights, then restore weights, momentum, angles, metrics
        and publication buffers."""
        self.receive_rank_major()
        rank = dist.get_rank()
        saved = [{key: x.clone() for key, x in state.items()} for _, state, *_ in self.batches]
        saved_stores = [s.clone() for s in self.rank_stores]
        saved_attn_send = self.attn_send_bf16.clone()
        saved_attn_recv_self = self.attn_recv_bf16[rank].clone()
        saved_mlp_send = self.mlp_publication.send.clone()
        saved_mlp_recv_self = self.mlp_publication.received[rank].clone()
        saved_mlp_norms = self.mlp_publication.weight_norms.clone()
        self._scalars = self.scalar_schedule[0].clone()
        self.shard_grads = self.shard_buffers
        self._vo_k, self._fc_k = self.rank_groups[0][1], self.rank_groups[1][0]  # the batches of (c_v, c_proj), of c_fc
        has_attn = rank not in (0, 2)
        if rank == 3:
            self.key_phase = torch.zeros((H, HD // 2), device=self._scalars.device)
        self._vo_stream = torch.cuda.Stream()
        self._vo_refresh_stream = torch.cuda.Stream()
        self._vo_refresh_done = torch.cuda.Event()
        self._vo_refresh_pending = False
        self._mlp_step_done = torch.cuda.Event()
        main, side = torch.cuda.current_stream(), torch.cuda.Stream()
        dev = self.rank_stores[0].device
        self.writer_axis = torch.full((256, 2, 1), 2 ** -0.5, device=dev) if rank == 0 else None
        if rank == 1:
            self.key_band_basis = torch.zeros(512, device=dev)
            self.key_band_inputs = torch.zeros((64, 512), device=dev)
        eye512 = torch.eye(512, device=dev, dtype=torch.float16).unsqueeze(0).expand(4, 512, 512).contiguous()
        self._vo_precond = eye512.clone()  # the metrics [I, P_V, P_O, P_fc] of polar_kernels.run_vo_anvil
        polar_kernels.warm_scratch(dev)
        enabled = torch.are_deterministic_algorithms_enabled()
        warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
        try:  # as Optimizers.step runs it (deterministic algorithms change the compiled kernels)
            torch.use_deterministic_algorithms(True)
            side.wait_stream(main)
            with torch.cuda.stream(side):
                if has_attn:
                    for _ in range(2):
                        polar_kernels.refresh_vo_pullback_cheb6(self.shard_view(self._vo_k), self.shard_view(self._fc_k), self._vo_precond[1:])
                    self._vo_precond.copy_(eye512)
            main.wait_stream(side)
            torch.cuda.synchronize()
            self._attn_graph = None
            self._mlp_graph = None
            self._vo_refresh_graph = torch.cuda.CUDAGraph() if has_attn else None
            if self._vo_refresh_graph is not None:
                with torch.cuda.graph(self._vo_refresh_graph):
                    polar_kernels.refresh_vo_pullback_cheb6(self.shard_view(self._vo_k), self.shard_view(self._fc_k), self._vo_precond[1:])
                self._vo_refresh_graph.replay()
                self._vo_precond.copy_(eye512)
            torch.cuda.synchronize()
        finally:
            torch.use_deterministic_algorithms(enabled, warn_only=warn_only)
        for (_, state, *_), copy in zip(self.batches, saved):
            for key, x in state.items():
                x.copy_(copy[key])
        for dst, src in zip(self.rank_stores, saved_stores):
            dst.copy_(src)
        if rank == 3:
            self.key_phase.zero_()
        self.attn_send_bf16.copy_(saved_attn_send)
        self.attn_recv_bf16[rank].copy_(saved_attn_recv_self)
        self.mlp_publication.send.copy_(saved_mlp_send)
        self.mlp_publication.received[rank].copy_(saved_mlp_recv_self)
        self.mlp_publication.weight_norms.copy_(saved_mlp_norms)
        self.shard_grads = None
        torch.cuda.synchronize()

    def exchange_mlp(self, wire):
        """Receive each sender's MLP gradients in rank order, with padding for retired owners."""
        count = self.mlp_sizes[dist.get_rank()]
        inbox = self.rank_receives[1].flatten()[:dist.get_world_size() * count]
        dist.all_to_all_single(inbox, wire, [count] * dist.get_world_size(), self.mlp_sizes, group=cut_group(1), async_op=True).wait()

    @torch.no_grad()
    def early_mlp_chain(self, wire):
        """Exchange each MLP’s gradients, step its active weights and publish the bf16 matrices."""
        self.exchange_mlp(wire)
        if self._vo_refresh_pending:
            torch.cuda.current_stream().wait_event(self._vo_refresh_done)
        if self._mlp_graph is not None:
            self._mlp_graph.replay()
        self._mlp_step_done.record()
        self.mlp_publication.publish()

    @torch.no_grad()
    def step(self):
        """Update and publish the attention matrices. On refresh steps, read this block's weights after its MLP update."""
        self.attn_rs_work.wait()
        if self._vo_refresh_pending:
            torch.cuda.current_stream().wait_event(self._vo_refresh_done)
            self._vo_refresh_pending = False
        if self._attn_graph is not None:
            self._attn_graph.replay()
        self.attn_publication.launch(torch.cuda.current_stream())
        self.gather_works = [self.attn_publication]
        self.t += 1
        if self._attn_graph is not None and (self.t in (1, 2, 4, 8, 16) or self.t % 32 == 0):
            rs = self._vo_refresh_stream
            rs.wait_stream(torch.cuda.current_stream())
            rs.wait_event(self._mlp_step_done)
            with torch.cuda.stream(rs):
                self._vo_refresh_graph.replay()
                self._vo_refresh_done.record()
            self._vo_refresh_pending = True


class Optimizers:
    def __init__(self, *optimizers):
        self.optimizers = optimizers
    def step(self, between=None):
        enabled = torch.are_deterministic_algorithms_enabled()
        warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
        try:
            torch.use_deterministic_algorithms(True)
            for k, o in enumerate(self.optimizers):
                if k == 1 and between is not None:
                    between()
                o.step()
        finally:
            torch.use_deterministic_algorithms(enabled, warn_only=warn_only)


def make_model(device, seed, config):
    # Only the random-token captures read these init values: the identity handoff overwrites every weight. The seed
    # and the init draws set the default generators' states.
    torch.manual_seed(seed)
    with torch.device('meta'):
        model = GPT(config)
    model.to_empty(device=device)
    model.init_weights()
    with torch.no_grad():
        for name, module in model.named_modules():
            if 'c_proj' in name and isinstance(module, nn.Linear):
                scale = 1.5 * math.sqrt(3 / module.weight.shape[1])
                nn.init.uniform_(module.weight, -scale, scale)
        nn.init.normal_(model.lm_head.weight, std=0.02)
    return model.requires_grad_(False)


class CutAdam(torch.optim.Optimizer):
    """Adam with zero decay and shared embedding second moments. Its step replays cut_update_graph's captured graph, which keeps
    the moments (exp_avg, exp_avg_sq) in this optimizer's state."""
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self):
        updater = self._captured_update
        ptr = updater.current_wire.data_ptr()
        if updater.head_count % 32 == 0:
            updater.head_refresh[ptr].replay()
        updater.head_count += 1
        return updater.graphs[ptr].replay()


def make_optimizer(model, recipe, steps):
    matrices, groups = [], {}
    for name, parameter in model.named_parameters():
        if name.startswith('transformer.h.') and parameter.ndim == 2 and 've_gate' not in name:
            matrices.append(parameter)
            continue
        scale = (recipe.emb_scale if 'wte' in name
                 else 0.6 * recipe.emb_scale if 'value_embeds' in name
        else recipe.lambda_scale * recipe.resid_rate_gain if name == 'resid_lambdas'
        else recipe.lambda_scale * recipe.x0_rate_gain if name == 'x0_lambdas'
        else recipe.lambda_scale if 'lambdas' in name else 1)
        groups.setdefault(scale, []).append(parameter)
    adam = CutAdam(
      [{'params': ps, 'lr': recipe.lr * scale} for scale, ps in groups.items()],
      betas=recipe.betas, eps=1e-8, weight_decay=0.0,
    )
    anvil = BatchedAnvil(matrices, recipe.anvil_lr, recipe.anvil_wd, steps,
      polar_margin=recipe.polar_margin, fast_weight=recipe.fast_weight)
    anvil.key_window = model.window_sizes[dist.get_rank()][0]  # (of this rank's block: rotary_key_gain)
    anvil.half_step_writers = {id(writer.weight) for block in model.transformer.h[:2]
                               for writer in (block.attn.c_proj, block.mlp.c_proj)}
    anvil.head_ids = {id(getattr(block.attn, f'c_{kind}').weight): model.config.n_head
                      for block in model.transformer.h for kind in HEAD_POLAR}
    # ANVIL weight decay is scaled by late_cut_decay_multiplier (zero) after the first 275/1043 of the Cut updates.
    late_from = round(275 / 1043 * steps)
    decay_factors = tuple(recipe.late_cut_decay_multiplier if t >= late_from else 1.0 for t in range(steps))
    anvil.prepare_scalar_schedule(recipe.warmdown, recipe.final, decay_factors)
    _params = list(model.named_parameters())
    _anvil_ids = [id(q) for q in anvil.rank_major_order()]
    _rank_of = {pid: k for k, pid in enumerate(_anvil_ids)}
    _flat_order = sorted(_params, key=lambda item: _rank_of.get(id(item[1]), len(_anvil_ids)))
    _last = {id(q) for k in anvil.rank_groups[-1] for q in anvil.batches[k][0]}
    _pos = [n for n, (_, q) in enumerate(_flat_order) if id(q) in _last]
    _order = _flat_order[:_pos[0]] + _flat_order[_pos[-1] + 1:]
    _order.sort(key=lambda item: (item[0] == 'transformer.wte.weight', item[0].startswith('value_embeds.')))
    _layout = attention_wire.Layout(_order)
    _dev = anvil.rank_stores[0].device
    anvil.cut_symm = cut_symm.CutSymm(
        _dev, dist.get_rank(), dist.get_world_size(),
        sum(anvil.mlp_sizes), _layout.size, sum(anvil.attention_sizes),
        _layout.lm_head_offset, _layout.table_offset, tbl5_mode=TBL5_SHARD_MODE)
    for _tk, _tp in [('1', model.value_embeds['1'].weight), ('3', model.value_embeds['3'].weight),
                     ('5', model.value_embeds['5'].weight), ('7', model.value_embeds['7'].weight),
                     ('wte', model.transformer.wte.weight)]:
        anvil.cut_symm.tbl5_views[_tk].copy_(_tp.data)
        _tp.data = anvil.cut_symm.tbl5_views[_tk]
    anvil.cut_symm.lm_w_f32.copy_(model.lm_head.weight.data)
    model.lm_head.weight.data = anvil.cut_symm.lm_w_f32
    _width = anvil.batches[0][0][0].shape[0]
    anvil.attn_recv_bf16 = anvil.cut_symm.attn_recv
    anvil.attn_self_recv_views = anvil.attn_recv_bf16[dist.get_rank()].view(2, 2, _width, _width)
    anvil.attn_publication = None
    mlp_group = cut_group(len(anvil.rank_groups) - 1)
    anvil.mlp_publication = mlp_replicas.MLPPublication(anvil, model, mlp_group, cut_symm=anvil.cut_symm)
    anvil.mlp_publication.initialize()
    anvil.initialize_attn_publication()
    opt = Optimizers(anvil, adam)
    opt._adam_bf16 = {name: (anvil.cut_symm.lm_w_bf16 if name == 'lm_head' else torch.empty_like(module.weight, dtype=torch.bfloat16))
                      for name, module in model.named_modules()
                      if isinstance(module, nn.Linear) and (name == 'lm_head' or name.endswith('.ve_gate'))}
    opt._lm_head_msq = anvil.cut_symm.lm_msq_f32
    def refresh_adam_bf16():
        for name, buf in opt._adam_bf16.items():
            buf.copy_(model.get_submodule(name).weight)
        opt._lm_head_msq.copy_(model.lm_head.weight.square().mean(-1))
    opt.refresh_adam_bf16 = refresh_adam_bf16
    opt.refresh_adam_bf16()
    return opt


def cut_updates(steps, settings):
    """The Cut's updates as tuples of the cut_batch-row steps (1-based) each takes: one step each until wide_from of
    them, then wide_rows // cut_batch each (the first wide update moved later so that the wide updates fill the
    rest)."""
    start, per = round(settings.wide_from * steps), settings.wide_rows // settings.cut_batch
    first = steps - (steps - min(start, steps)) // per * per
    return [(t,) for t in range(1, first + 1)] + [tuple(range(t, t + per)) for t in range(first + 1, steps + 1, per)]


def widen_anvil_schedule(optimizer, updates, settings):
    """ANVIL's per-update scalars for these updates: each the mean of its steps' rows, the rate scaled."""
    anvil = optimizer.optimizers[0]
    table, rows = anvil.scalar_schedule, []
    for group in updates:
        row = table[group[0] - 1:group[-1]].mean(0)
        if len(group)==4:
            row[0:3] = row[0:3] ** 1.65
            row[4] = row[4] ** 1.65
        row[5] *= settings.wide_anvil_scale * (1.85 if len(group)==4 else 1.)
        rows.append(row)
    anvil.scalar_schedule = torch.stack(rows)


MERGE_FROM, MERGE_EVERY = 0.3, 5
MERGE_DECAY = 0.02
MLP_WRITER_BLEND = 0.75  # end blend: the share of its block's coefficient that each mlp.c_proj takes


def average_plan(updates, knot_count):
    """The Cut updates after which a weight snapshot joins the running average, each with its lerp weight: an EMA
    of decay MERGE_DECAY over the events (every MERGE_EVERY steps from MERGE_FROM of the Cut on, and the last update),
    its weights moved onto knot_count of them by linear interpolation in the update index."""
    last = updates[-1][-1]
    events = np.asarray([
        step for step, group in enumerate(updates, 1)
        if (group[0] - 1) / last >= MERGE_FROM
        and (step == len(updates) or any(k % MERGE_EVERY == 0 for k in group))
    ], dtype=np.int64)

    tail = (1.0 - MERGE_DECAY) ** np.arange(len(events) - 1, -1, -1, dtype=np.float64)
    # For a random-walk trajectory, local interpolation variance scales
    # with squared sampling weight times the cube of the interval length.
    dense_tail = min(32, len(events) - 2, knot_count - 2)
    coarse_stop = len(events) - dense_tail
    coarse_events = events[:coarse_stop]
    density = tail[:coarse_stop] ** (2.0 / 3.0)
    area = (density[1:] + density[:-1]) * np.diff(coarse_events) * 0.5
    integral = np.r_[0.0, np.cumsum(area)]
    targets = np.linspace(0.0, integral[-1], knot_count - dense_tail)
    boundary = (integral[:-1] + integral[1:]) * 0.5
    coarse_knots = coarse_events[np.unique(np.searchsorted(boundary, targets))]
    knots = np.concatenate((coarse_knots, events[coarse_stop:]))
    return {int(step): 1.0 / (i + 1) for i, step in enumerate(knots)}


F32, BF16 = torch.float32, torch.bfloat16
BATCH, SEQ = 8, 2048
ID_SEQ_LEN = 2048  # the context of Identity updates 196-255 (updates 1-195: two 1,024-token contexts per row)
VOCAB, L, H, D = 4096, 8, 8, 512
HD = D // H
LR, BETA1, BETA2, ADAM_EPS = 0.006, 0.7, 0.98, 1e-8
LR_WTE, LR_VE, LR_LAMBDAS = 1.8, 1.8, 0.006
GATE_CHANNELS = 32
SQUARE = ('attn.c_q', 'attn.c_k', 'attn.c_v', 'attn.c_proj')
START_BLOCK, START_CONTENT = 1, 0.25
START_LAGS = (1, 1, 1, 1, 2, 2, 4, 8)


VE_BLOCKS = (1, 3, 5, 7)


@torch.no_grad()
def pair_value_output(model):
    # Each attn.c_proj becomes c_v^T at the random c_proj's Frobenius norm (the second rescale absorbs rounding).
    for i in range(L):
        value = model.w(i, 'attn.c_v')
        output = model.w(i, 'attn.c_proj')
        original_norm = output.norm()
        paired = value.T * (original_norm / value.norm())
        output.copy_(paired * (original_norm / paired.norm()))


SHAPING_UPDATES = 195  # three update-shaping mechanisms act on identity updates 0..194
SHAPING_ON = True  # (set while each graph is traced; False: no shaping, no query update, one 2,048-token context)
WIDE_ON = False  # (set while wide Identity graphs are traced: 2 rows per GPU = 16 rows per update)
REPLAY_ON = False  # (set while Identity inter-block R7+R6 replay graphs are traced)
WIDE_TAIL_STEPS = (IDENTITY_UPDATES - SHAPING_UPDATES) // 2
ACTUAL_IDENTITY_STEPS = SHAPING_UPDATES + WIDE_TAIL_STEPS
ID_WIDE_LR_SCALE = 1.20
ID_WIDE_ANVIL_SCALE = 1.20
VE_COMMON_GAIN = 4.0


WTE_GATE_ENERGY = 0.00390625  # 1/256 of each wte row's energy in its GATE_CHANNELS gate-input channels


def constrain_wte_gate_energy(wte, step_t):
    x = wte.float()
    sector = torch.arange(D, device=x.device) < GATE_CHANNELS
    inside = torch.where(sector, x.square(), 0.0).sum(-1, keepdim=True)
    outside = torch.where(sector, 0.0, x.square()).sum(-1, keepdim=True)
    total = inside + outside
    inside_scale = torch.sqrt(WTE_GATE_ENERGY * total / inside)
    outside_scale = torch.sqrt((1.0 - WTE_GATE_ENERGY) * total / outside)
    projected = x * torch.where(sector, inside_scale, outside_scale)
    return torch.where(step_t < SHAPING_UPDATES, projected, x)


VE_PARTNER_GAIN = 0.5


@torch.no_grad()
def initialize_head_sector_energy(head, embedding):
    norm2 = head.float().square().sum(dim=0, keepdim=True)
    e = embedding.float().T
    fraction = e[:GATE_CHANNELS].square().sum(dim=0, keepdim=True) / e.square().sum(dim=0, keepdim=True)
    inside = head[:GATE_CHANNELS].float()
    outside = head[GATE_CHANNELS:].float()
    head[:GATE_CHANNELS].copy_(inside * torch.sqrt(norm2 * fraction / inside.square().sum(dim=0, keepdim=True)))
    head[GATE_CHANNELS:].copy_(outside * torch.sqrt(norm2 * (1 - fraction) / outside.square().sum(dim=0, keepdim=True)))



class Model:
    def __init__(self, device, rank, world):
        self.device, self.rank, self.world = device, rank, world
        g = torch.Generator(device='cpu').manual_seed(SEED)
        s = math.sqrt(3.0) * D ** -0.5
        uni = lambda shape, bound: (torch.rand(shape, generator=g) * 2 - 1) * bound
        proj = lambda fan_in, fan_out: uni((fan_in, fan_out), 1.5 * math.sqrt(3.0 / fan_in))
        self.square = torch.stack([uni((D, D), s) if k != 'attn.c_proj' else proj(D, D)
        for k in SQUARE for _ in range(L)]).to(device)
        self.wide = torch.stack([uni((D, 4 * D), s) for _ in range(L)] + [proj(4 * D, D).T for _ in range(L)]).to(device)
        # Layer-major, (L, 4, D, D) and (2 L, D, 4 D) with c_fc and c_proj alternating: rank r owns block r's attention
        # and MLP matrices in both phases, so the handoff copies them and their ANVIL state locally.
        self.square = self.square.view(4, L, D, D).transpose(0, 1).contiguous()
        self.wide = self.wide.view(2, L, D, 4 * D).transpose(0, 1).reshape(2 * L, D, 4 * D)
        self.gates = {i: torch.zeros(GATE_CHANNELS, H, device=device) for i in VE_BLOCKS}
        embedding = torch.randn(VOCAB, D, generator=g)
        directions = F.normalize(embedding)
        cosine = directions @ directions.T
        cosine.fill_diagonal_(0)
        excess = cosine.sign() * (cosine.abs() - 3 / math.sqrt(D)).clamp_min(0)
        directions = F.normalize(directions - 0.5 * (excess @ directions))
        self.wte = (directions * embedding.norm(dim=1, keepdim=True)).to(device, BF16)
        self.lm_head = (0.001 * torch.randn(D, VOCAB, generator=g)).to(device)
        self.ve = {i: uni((VOCAB, D), s).to(device, BF16) for i in VE_BLOCKS}
        self.observed_frame=torch.zeros((D,D),device=device,dtype=BF16)
        self.lam_r = torch.ones(L, device=device)
        self.lam_0 = torch.full((L,), 0.1, device=device)
        pair_value_output(self)
        self.wte.copy_(constrain_wte_gate_energy(self.wte, torch.full((), -1.0, device=device)).to(BF16))
        structured_start(self)
        initialize_head_sector_energy(self.lm_head, self.wte)
        shapes = dict(wte=self.wte.shape, lm_head=self.lm_head.shape,
        lam_r=(L,), lam_0=(L,), **{f'gate{i}': (GATE_CHANNELS, H) for i in self.gates},
        **{f've{i}': (VOCAB, D) for i in self.ve})
        sizes = {k: math.prod(v) for k, v in shapes.items()}
        self.flat_grad = torch.zeros(sum(sizes.values()), device=device)
        self.grad, offset = {}, 0
        for k, shape in shapes.items():
            self.grad[k] = self.flat_grad[offset:offset + sizes[k]].view(shape)
            offset += sizes[k]
        self.owned = {name: torch.zeros(w.shape[0] // world, *w.shape[1:], device=device, dtype=BF16)
        for name, w in (('square', self.square), ('wide', self.wide))}
        self.adam = [(self.wte, self.grad['wte'], LR_WTE), (self.lm_head, self.grad['lm_head'], LR),
        (self.lam_r, self.grad['lam_r'], LR_LAMBDAS), (self.lam_0, self.grad['lam_0'], LR_LAMBDAS)]
        self.adam += [(self.gates[i], self.grad[f'gate{i}'], LR) for i in self.gates]
        self.adam += [(self.ve[i], self.grad[f've{i}'], LR_VE) for i in self.ve]
        self.m = [torch.zeros(p.shape, device=device) for p, _, _ in self.adam]
        self.v = [torch.zeros(p.shape, device=device) for p, _, _ in self.adam]
        self.anvil = {name: dict(fast=torch.zeros_like(w), slow=torch.zeros_like(w),
        energy=torch.zeros(*w.shape[:-2], 1, w.shape[-1], device=device))
        for name, w in (('square', self.square), ('wide', self.wide))}
        self.rows = torch.randint(0, VOCAB, (SHAPING_UPDATES, BATCH, SEQ + 1), device=device)
        self.tail_rows = torch.randint(0, VOCAB, (IDENTITY_UPDATES - SHAPING_UPDATES, BATCH, SEQ + 1), device=device)
        self.wide_rows = torch.randint(0, VOCAB, (WIDE_TAIL_STEPS, 2 * BATCH, SEQ + 1), device=device)
        self.loss = torch.zeros(1, device=device)
        self.one_gain = torch.ones((1,), device=device, dtype=F32)
        self.step_t = torch.zeros((), device=device)
        self.narrow_step_t = torch.zeros((), device=device)
        self.wide_step_t = torch.zeros((), device=device)
        self.rates = dict(square=torch.ones(L, 4, device=device),
        wide=torch.tensor([2.0, 1.0] * L, device=device))
        self.square_bf, self.wide_bf = self.square.to(BF16), self.wide.to(BF16)
        self.square_bf_plain = self.square[:, 1:4].to(BF16).contiguous()
        # each mlp.c_proj transposed in E4M3 with its scale (cut_mlp.hidden_credits), remade with wide_bf
        self.id_cproj_f8 = torch.empty((L, 4 * D, D), device=device, dtype=torch.float8_e4m3fn)
        self.id_cproj_sc = torch.empty((L,), device=device, dtype=F32)
        self.id_cproj_maxbits = torch.empty((L,), device=device, dtype=torch.int32)
        mlp_replicas.prepare_cproj_fp8_into(self.wide_bf[1::2], self.id_cproj_maxbits, self.id_cproj_f8, self.id_cproj_sc)
        self.shard = dict(wide=slice(rank * (self.wide.shape[0] // world), (rank + 1) * (self.wide.shape[0] // world)))
        self.lm_head_bf = self.lm_head.to(BF16)
        self.lm_head_t_bf = self.lm_head.T.to(BF16).contiguous()
        self.gates_bf = {i: g.to(BF16) for i, g in self.gates.items()}
        self.sq_group = dist.new_group(pg_options=nccl_options())
        self.side_stream = torch.cuda.Stream()
        self.wide_stream = torch.cuda.Stream()
        self.head_stream = torch.cuda.Stream()
        self.pair_axis_cur = torch.empty((4, D, D), device=device, dtype=F32)
        dist.broadcast(torch.zeros((3, 4, D, D), device=device, dtype=F32), src=2, group=self.sq_group)
        dist.broadcast(torch.zeros(H, device=device, dtype=torch.long), src=3, group=self.sq_group)
        self.rope = {t: rotary(t, device) for t in (1024, ID_SEQ_LEN)}
    def w(self, i, kind, of=None):
        """Block i's matrix `kind`, (inputs, outputs), in the weights or in `of`, a (square, wide) pair of their layout."""
        square, wide = of or (self.square, self.wide)
        if kind in SQUARE:
            return square[i, SQUARE.index(kind)]
        return wide[2 * i] if kind == 'mlp.c_fc' else wide[2 * i + 1].T
    @torch.no_grad()
    def cast_all(self):
        self.square_bf.copy_(self.square)
        self.square_bf_plain.copy_(self.square[:, 1:4])
        self.wide_bf.copy_(self.wide)
        mlp_replicas.prepare_cproj_fp8_into(self.wide_bf[1::2], self.id_cproj_maxbits, self.id_cproj_f8, self.id_cproj_sc)
        self.lm_head_bf.copy_(self.lm_head)
        self.lm_head_t_bf.copy_(self.lm_head.T)
        for i, g in self.gates.items():
            self.gates_bf[i].copy_(g)
    def input_units(self):
        """Select block 0’s strongest units and rescale their mean-centered writes from squared reader norms."""
        reader, writer = self.wide[:2].unbind()
        power = reader.square().sum(0)
        order = (power * writer.norm(dim=0)).argsort(descending=True)
        keep = order[:cut_mlp.INPUT_UNITS]
        contributions = writer * power
        live = contributions.index_select(1, keep)
        center = contributions.sum(1, keepdim=True) / cut_mlp.INPUT_UNITS
        residual = live - live.mean(1, keepdim=True)
        variance = (contributions.square().sum(1, keepdim=True) - cut_mlp.INPUT_UNITS * center.square()).clamp_min(0)
        gain = (variance / residual.square().sum(1, keepdim=True).clamp_min(1e-24)).sqrt()
        return keep, (gain * residual + center) / power[keep].clamp_min(1e-12)
    @torch.no_grad()
    def consolidate_units(self, donor, recipient, retired=None):
        """Reassign trained MLP units in the owner weights and state, then publish the modified matrices."""
        r = self.rank
        if r == recipient:
            src = self.wide_bf[2 * donor:2 * donor + 2]
            dst = self.wide_bf[2 * r:2 * r + 2]
            a = torch.cat([src[0], dst[0]], dim=1).float(); b = torch.cat([src[1], dst[1]], dim=1).float()
            l = self.lam_r[donor + 1:recipient + 1].prod() if donor < recipient else self.lam_r[recipient + 1:donor + 1].prod().reciprocal()
            b[:, :4 * D].mul_(l.clamp(.4, 2.5) * 0.8)
            power = a.square().sum(0).clamp_min(1e-12)
            writers = b * power; wb = writers.to(BF16)
            norm = writers.square().sum(0).clamp_min(1e-20)
            counts = torch.cat((norm.new_full((4 * D,), 1 - 512 / (4 * D)), norm.new_full((4 * D,), 512 / (4 * D))))
            def mm(x, y): return torch.mm(x, y, out_dtype=F32)
            for t_iter in range(4):
                masked = writers * counts
                align = 0.167 * (torch.mv(wb.T, masked.sum(1).to(BF16)).float() - counts * norm)
                score = norm + 2 * align.clamp(-3.0 * norm, 3.0 * norm)
                chosen = score[:4 * D].argsort(descending=True)[:512]
                evict = score[4 * D:].argsort()[:512]
                mask = torch.cat((torch.ones_like(norm[:4 * D]).scatter_(0, chosen, 0.), torch.zeros_like(norm[:4 * D]).scatter_(0, evict, 1.)))
                counts = counts.lerp(mask, 2 / (3 + t_iter))
            best, slots = chosen, evict
            target = slice(2 * r, 2 * r + 2)
            self.wide[target, :, slots] = src[:, :, best].float()
            for state in self.anvil['wide'].values():
                state[target, :, slots] = 0
            ob = self.owner_stats_p2p.w_s[-1]
            ob.copy_(self.wide[target])
            id_p2p_gather._mm_bf16_k[(32,)](ob, self.owner_stats_p2p.wbf_mc, r * 262144, 262144, 32, 256, 1, num_warps=8)
        if donor == 3:
            if r == 0: self.square[0, 3].zero_()
            self.square_bf[0, 3].zero_(); self.square_bf_plain[0, 2].zero_()
        if r == donor:
            for tensor in (self.wide, *self.anvil['wide'].values()):
                tensor[2 * r:2 * r + 2].zero_()
        self.wide_bf[2 * donor:2 * donor + 2].zero_()
        self.owner_stats_p2p.mm_pool.barrier(channel=5)
        mlp_replicas.prepare_cproj_fp8_into(self.wide_bf[1::2], self.id_cproj_maxbits,
                                            self.id_cproj_f8, self.id_cproj_sc,
                                            retired=retired if retired is not None else ())
    def block_head_order(self):
        """Select the value head and rank the query–key pairs by their retained energy under the nearest quarter turn."""
        reader, writer = self.square[3, 2], self.square[3, 3]
        table = self.ve[3].float()
        values = reader.T @ reader + (table.T @ table) / VOCAB
        gram = (values * (writer @ writer.T)).view(H, HD, H, HD).sum((1, 3))
        strength = 2 * gram.sum(1) - gram.diagonal()
        heads = torch.arange(H, device=self.device)
        rank = gram.diagonal().argsort(descending=True).argsort()
        order = torch.where(heads == strength.argmax(), heads - H, rank).argsort()
        q, k = self.square[3, :2].mT.reshape(2, H, 2, HD // 2, D).unbind()
        cosine = (q * k).sum((1, 3))
        sine = (q[:, 0] * k[:, 1] - q[:, 1] * k[:, 0]).sum(2)
        gain = torch.maximum(cosine.abs(), sine.abs())
        fraction = gain / (q.square() + k.square()).sum((1, 3)).clamp_min(1e-12)
        donors = fraction.argsort(dim=0, descending=True)
        route = donors.repeat(1, 2) * HD + torch.arange(HD, device=self.device)
        paired = order[:, None] * HD + torch.arange(HD, device=self.device)
        anchor = paired[0]
        align = torch.sqrt(cosine.square() + sine.square()) / (q.square() + k.square()).sum((1, 3)).clamp_min(1e-12)
        held = align.index_select(0, order[:1]).reshape(1, -1)
        keep = held >= 0.0 * align.amax(0, keepdim=True)
        route[:1].copy_(torch.where(keep.repeat(1, 2), anchor[None, :], route[:1]))
        return order, route.flatten()
    @torch.no_grad()
    def transfer_to_cut(self, cut_model, optimizer, on_weights_ready=None):
        """Publish the Identity weights, zero the block-2 writers and transfer selected heads with their momentum."""
        anvil = optimizer.optimizers[0]
        r = self.rank
        if r == 0:
            keep, writer = self.input_units()
            for bank in (self.wide, *self.anvil['wide'].values()):
                block = bank[:2]
                block[:, :, :cut_mlp.INPUT_UNITS].copy_(block.index_select(2, keep))
                block[:, :, cut_mlp.INPUT_UNITS:].zero_()
            self.wide[1, :, :cut_mlp.INPUT_UNITS].copy_(writer)
            _m_lex = int(cut_mlp.INPUT_UNITS * 0.5)
            _l_lex = slice(cut_mlp.INPUT_UNITS - _m_lex, cut_mlp.INPUT_UNITS)
            _read_lex = self.wide[0, :, _l_lex]
            _rn_lex = _read_lex.norm(dim=0, keepdim=True).clamp_min(1.0e-10)
            _ru_lex = _read_lex / _rn_lex
            _idx_lex = torch.mm(_ru_lex.to(BF16).T, F.normalize(self.wte.float(), dim=1).to(BF16).T, out_dtype=F32).argmax(1)
            _lex_dir = F.normalize(self.wte.index_select(0, _idx_lex).float(), dim=1).T
            _tang_lex = _lex_dir - (_ru_lex * _lex_dir).sum(0, keepdim=True) * _ru_lex
            _read_lex.copy_((math.sqrt(1.0 - 0.2 ** 2) * _ru_lex + 0.2 * F.normalize(_tang_lex, dim=0)) * _rn_lex)
            for _st_lex in self.anvil['wide'].values():
                _st_lex[0, :, _l_lex].zero_()
        banks = (self.square, self.anvil['square']['slow'], self.anvil['square']['fast'])
        def energy_of(mat):
            reader = mat[2].view(D, H, HD).transpose(0, 1)
            writer = mat[3].view(H, HD, D)
            gram = reader.mT @ reader
            return (gram * (writer @ writer.mT)).sum((1, 2))

        def lanes(heads):
            return (heads[:, None] * HD + torch.arange(HD, device=self.device)).flatten()

        b2_buf = torch.stack([b[2] for b in banks]).contiguous() if r == 2 else torch.empty((3, 4, D, D), device=self.device, dtype=F32)
        dist.broadcast(b2_buf, src=2, group=self.sq_group)
        if r == 4:
            ed, ei = energy_of(b2_buf[0]), energy_of(self.square[4])
            gain = (self.lam_r[3] * self.lam_r[4]).clamp(0.4, 2.0)
            dh, ih = ed.argsort(descending=True), ei.argsort()
            use = ed[dh] * gain.square() > ei[ih]
            mask3 = use.repeat_interleave(HD)[None, None, :]
            mask1 = use.repeat_interleave(HD)[:, None]
            donor, target = lanes(dh), lanes(ih)
            b2_buf[0, 3].mul_(gain)
            for k, bank in enumerate(banks):
                bank[4, :3].index_copy_(2, target, torch.where(mask3, b2_buf[k, :3].index_select(2, donor), bank[4, :3].index_select(2, target)))
                bank[4, 3].index_copy_(0, target, torch.where(mask1, b2_buf[k, 3].index_select(0, donor), bank[4, 3].index_select(0, target)))
        if r == 3:
            order, route = self.block_head_order()
        else:
            order = torch.empty(H, dtype=torch.long, device=self.device)
        dist.broadcast(order, src=3, group=self.sq_group)
        for pass_id, rec in enumerate((5,)):
            dh, ih, use, transport = surplus_plan(self, rec, order, pass_id)
            source, target = lanes(dh), lanes(ih)
            mask = use.repeat_interleave(HD); maskc = mask[None, :]; maskr = mask[:, None]
            for table in (self.gates, self.ve):
                if table is self.gates:
                    index, slot, sign = dh, ih, use[None, :]
                else:
                    index, slot, sign = source, target, maskc
                table[rec].index_copy_(1, slot, torch.where(sign, table[3].index_select(1, index), table[rec].index_select(1, slot)))
            if r == rec:
                mats = (self.square_bf[3, 0], *self.square_bf_plain[3].unbind(0))
                for k, (mat, dst) in enumerate(zip(mats, self.square[rec].unbind())):
                    axis, sign = (1, maskc) if k != 3 else (0, maskr)
                    moved = mat.index_select(axis, source).float()
                    if k == 3:
                        moved *= transport.pow(1.0)
                    dst.index_copy_(axis, target, torch.where(sign, moved, dst.index_select(axis, target)))
                    for bank in banks[1:]:
                        st = bank[rec, k]
                        st.index_copy_(axis, target, torch.where(sign, 0.0, st.index_select(axis, target)))
        perm = lanes(order)
        self.gates[3].copy_(self.gates[3].index_select(1, order))
        table = self.ve[3]
        table.copy_(table.index_select(1, perm))
        table[:, HD:].zero_()
        if r == 3:
            for bank in banks:
                readers, writer = bank[r, :3], bank[r, 3]
                readers[:2].copy_(readers[:2].index_select(2, route))
                if bank is self.square:
                    q, k = readers[:2].view(2, D, H, 2, HD // 2).unbind()
                    nq, nk = (z.square().sum((0, 2), keepdim=True).clamp_min(1e-17) for z in (q, k))
                    product_balance = (nk / nq).pow(0.25)
                    q.mul_(product_balance); k.div_(product_balance)
                readers[2].copy_(readers[2].index_select(1, perm))
                writer.copy_(writer.index_select(0, perm))
                readers[2, :, HD:].zero_()
                writer[HD:].zero_()
        block_r = cut_model.transformer.h[r]
        for kind in SQUARE:
            weight = block_r.get_submodule(kind).weight
            if (r == 0 and kind in ('attn.c_q', 'attn.c_proj')) or (r == 2 and kind in ('attn.c_v', 'attn.c_proj')):
                weight.zero_()
            elif r == 0 and kind == 'attn.c_v':
                weight.zero_().fill_diagonal_(1.0)
            else:
                weight.copy_(self.w(r, kind).T)
            if r == 6 and kind == 'attn.c_q':
                weight.view(H, HD, D)[1::2].copy_(self.w(r, 'attn.c_k').T.reshape(H, HD, D)[::2])
        if r in (7,):
            _choose_links([block_r.attn.c_q.weight,block_r.attn.c_k.weight],[block_r.attn.c_v.weight,block_r.attn.c_proj.weight],self.ve.get(r),[[z[r,n].T for n in (0,1)] for z in banks[1:]])
        if r == 1:
            axis = self.wide_bf[1].float() @ self.wide_bf[0].float().square().sum(0)
            axis = axis / axis.norm().clamp_min(1e-12)
            weight = block_r.attn.c_q.weight
            gate_qe = F.normalize((weight @ axis).view(H, HD), dim=-1) * 8.0
            weight.copy_(gate_qe.view(H * HD, 1) * axis.view(1, -1))
            anvil.qk_step_ratio[0].zero_()
            key = block_r.attn.c_k.weight
            response = (key @ axis).view(H, 2, 8, 4)
            length = response.square().sum((1, 3), keepdim=True).sqrt().clamp_min(1e-12)
            b = (response / length).permute(0, 2, 1, 3).reshape(64, 8, 1)
            e = F.normalize(response.reshape(H, HD), dim=1).view(H, HD, 1)
            u = (axis * 8.0).view(1, 1, D).expand(H, 1, D)
            new_k = e @ u
            key.copy_(new_k.reshape(D, D))
            anvil.key_band_basis.copy_(b.reshape(H, 8, 2, 4).permute(0, 2, 1, 3).flatten())
            anvil.key_band_inputs.copy_(F.normalize(u, dim=-1).expand(-1, 8, -1).reshape(64, D))
            anvil.attn_send_views[0, 1].copy_(key)
            anvil.attn_self_recv_views[0, 1].copy_(key)
        if r == 3:
            query_key = anvil.rank_groups[0][0]
            _share_query_key[(256,)](
                anvil.shard_view(query_key), anvil.attn_send_views[query_key], anvil.key_phase, anvil._scalars,
                Recv=anvil.attn_self_recv_views[query_key])
        attn_work = anvil.initialize_attn_publication(async_op=True)
        for kind in ('mlp.c_fc', 'mlp.c_proj'):
            block_r.get_submodule(kind).weight.copy_(self.w(r, kind).T)
        if r == 0:
            mean = self.wide_bf[1].float() @ self.wide_bf[0].float().square().sum(0)
            groups = mean.reshape(256, 2, 1)
            direction = groups / groups.norm(dim=1, keepdim=True).clamp_min(1e-12)
            anvil.writer_axis.copy_(direction)
            writer = block_r.mlp.c_proj.weight.view(256, 2, 2048)
            writer.copy_((writer * direction).sum(1, keepdim=True) * direction)
        mlp_work = anvil.mlp_publication.initialize(async_op=True)
        word_radius(self)
        cut_model.transformer.wte.weight.copy_(self.wte)
        cut_model.lm_head.weight.copy_(self.lm_head.T)
        cut_model.resid_lambdas.copy_(self.lam_r)
        cut_model.x0_lambdas.copy_(self.lam_0)
        for layer in (1, 3, 5):
            rr, xx = cut_model.resid_lambdas, cut_model.x0_lambdas
            dd = rr[layer]
            safe = torch.where(dd.abs() > .03125, dd, 1.)
            back = 1.0 * ((dd.abs() > .03125) & (layer in (1, 3))).float()
            dx = xx[layer] * back / safe
            if layer == 1:
                old = rr[0] + xx[0]
                ok = old * (old + dx) > 0.00001
                dx = torch.where(ok, dx, 0.)
                back = torch.where(ok, back, 0.)
            xx[layer - 1].add_(dx)
            xx[layer + 1].add_(rr[layer + 1] * xx[layer] * (1. - back))
            xx[layer].zero_()
        for i in VE_BLOCKS:
            cut_model.transformer.h[i].attn.ve_gate.weight.copy_(self.gates[i].T)
            cut_model.value_embeds[str(i)].weight.copy_(self.ve[i])
        optimizer.refresh_adam_bf16()
        if attn_work is not None:
            attn_work.wait()
        if mlp_work is not None:
            mlp_work.wait()
        anvil.mlp_publication.published.record()
        self.gate_cap.replay()
        gg, vv = self.gate_tmp
        cut_model.transformer.h[1].attn.ve_gate.weight.copy_(gg)
        optimizer._adam_bf16['transformer.h.1.attn.ve_gate'].copy_(gg)
        cut_model.value_embeds['1'].weight.copy_(vv)
        if on_weights_ready is not None:
            on_weights_ready()
        w1_vo = anvil.shard_view(anvil._vo_k)
        w0_fc = anvil.shard_view(anvil._fc_k)
        assert w1_vo[0].data_ptr() == block_r.attn.c_v.weight.data_ptr()
        assert w1_vo[1].data_ptr() == block_r.attn.c_proj.weight.data_ptr()
        assert w0_fc[0].data_ptr() == block_r.mlp.c_fc.weight.data_ptr()
        if r not in (0, 2):
            polar_kernels.refresh_vo_pullback_cheb6(w1_vo, w0_fc, anvil._vo_precond[1:])
        name_of = {id(p): n for n, p in cut_model.named_parameters()}
        for params, state, _ in anvil.batches:
            per = len(params) // self.world
            for idx in range(r * per, (r + 1) * per):
                parts = name_of[id(params[idx])].split('.')
                assert int(parts[2]) == r
                kind = f'{parts[3]}.{parts[4]}'
                if (r in (0, 2) and kind in ('attn.c_v', 'attn.c_proj')) or (r == 1 and kind == 'attn.c_q'):
                    continue
                for key in ('slow', 'fast') if kind in SQUARE else ('fast', 'slow', 'energy'):
                    if (kind, key) != ('attn.c_q', 'fast'):
                        state[key][idx].copy_(self.w(r, kind, (self.anvil['square'][key], self.anvil['wide'][key])).T)
    def tensors(self):
        out = [self.square, self.wide, self.wte, self.lm_head, self.lam_r, self.lam_0, *self.gates.values(),
        *self.ve.values(), *self.m, *self.v]
        return out + [x for st in self.anvil.values() for x in st.values()]


def rope_pair(lag, generator):
    half = HD // 2
    phase = 2 * math.pi * torch.rand(half, generator=generator)
    amplitude = 0.9 ** (torch.arange(half, dtype=F32) / 2)
    q = torch.cat([amplitude * phase.cos(), amplitude * phase.sin()])
    q = q * math.sqrt(HD) / q.norm()
    angle = lag / 10000 ** (torch.arange(0, HD, 2, dtype=F32) / HD)
    q1, q2 = q[:half], q[half:]
    return q, torch.cat([q1 * angle.cos() + q2 * angle.sin(), q2 * angle.cos() - q1 * angle.sin()])


@torch.no_grad()
def structured_start(model):
    """Build block 1's lag projections from block 0's Gaussian MLP mean and approximate residual RMS.
    Double random content along each positional vector, restore the head norm and add the quarter-strength content."""
    generator = torch.Generator(device='cpu').manual_seed(SEED + 31)
    reader, writer = model.w(0, 'mlp.c_fc'), model.w(0, 'mlp.c_proj')
    power = reader.square().sum(0)
    mean = (0.5 * power) @ writer
    skip = model.lam_r[1] * (model.lam_r[0] + model.lam_0[0]) + model.lam_0[1]
    variance = 1.25 * (power.square() @ writer.square().sum(1))
    rms = (skip.square() + model.lam_r[1].square() * (mean.square().sum() + variance) / D).sqrt()
    carrier = mean * (rms / (model.lam_r[1] * mean.square().sum()))
    for h in range(H):
        cols = slice(h * HD, (h + 1) * HD)
        for kind, v in zip(('attn.c_q', 'attn.c_k'), rope_pair(START_LAGS[h], generator)):
            w = model.w(START_BLOCK, kind)
            position = v.to(mean.device)
            unit = position / position.norm()
            content = w[:, cols]
            amplified = content + torch.outer(content @ unit, unit)
            amplified = amplified * (content.norm() / amplified.norm())
            w[:, cols] = START_CONTENT * amplified + torch.outer(carrier, position)


def surplus_plan(model, d, order, pass_id):
    def salience(i):
        kv, ov = model.square_bf_plain[i, 1:3]
        val = kv.reshape(D, H, HD).transpose(0, 1).contiguous()
        emb = model.ve[i].reshape(VOCAB, H, HD).transpose(0, 1).contiguous()
        out = ov.reshape(H, HD, D)
        vg = torch.bmm(val.mT, val, out_dtype=F32) + torch.bmm(emb.mT, emb, out_dtype=F32) / VOCAB
        return (vg * torch.bmm(out, out.mT, out_dtype=F32)).sum((1, 2)).clamp_min(1.0e-12)
    strength = salience(3)
    winner = strength.index_select(0, order[1:]).argsort(descending=True)[pass_id::1][:1]
    dh = order[1:].index_select(0, winner)
    targets = salience(d)
    ih = targets.argsort()[:1]
    transport = model.lam_r[4:d + 1].prod().clamp(0.4, 2.5)
    use = (strength[dh] * transport.square() >= 0.0 * targets[ih])
    return dh, ih, use, transport


def rotary(t, device):
    inv_freq = 1.0 / 10000 ** (torch.arange(0, HD, 2, dtype=F32, device=device) / HD)
    freqs = torch.outer(torch.arange(t, dtype=F32, device=device), inv_freq)
    return freqs.cos(), freqs.sin()


def forward_impl(model, idx, cos, sin, shaping: bool, retired):
    """Run the Identity forward pass and retain its readout, attention and MLP inputs.
    Retired MLPs have no activation or normalized input, and fixed queries share the key scale buffer."""
    b, t = idx.shape
    m = b * t
    dev = idx.device
    ve4, x0, mixed0, n1_0 = id_kernels.gather_id_embeddings(
        model.wte, model.owner_bank, idx, model.lam_r, model.lam_0)
    x, pending = x0, None

    q_all, k_all, v_all = (torch.empty((L, b, H, t, HD), device=dev, dtype=BF16) for _ in range(3))
    key_inv_scale = torch.empty((L, b, H, t), device=dev, dtype=F32)
    query_inv_scale = torch.empty_like(key_inv_scale) if shaping else key_inv_scale
    lse_all = torch.empty((L, b, H, t), device=dev, dtype=F32)
    o_all = torch.empty((L, b, t, D), device=dev, dtype=BF16)
    hiddens_stack = torch.empty((L, m, 4 * D), device=dev, dtype=torch.float8_e4m3fn)
    acts_stack = torch.empty((L, m, 4 * D), device=dev, dtype=BF16)

    streams = [None] * L
    mids = [None] * L
    n1s, n2s, acts, ve_gates = [], [], [], []
    for i in range(L):
        if i == 0:
            mixed, n1 = mixed0, n1_0
        else:
            prev_s = torch.empty((m, D), device=dev, dtype=BF16)
            mixed, n1 = forward_kernels.id_mix_and_norm(x, pending, x0, model.lam_r, model.lam_0, i, prev_s)
            streams[i - 1] = prev_s
        n1s.append(n1)
        if i == 0 and 3 in retired:
            mids[0] = x = mixed; n2s.append(n1); act = acts_stack[0]; forward_kernels.id_mlp_fc_act(n1, model.wide_bf[0], hiddens_stack[0], act); acts.append(act); pending = torch.mm(act, model.wide_bf[1].T); continue
        wk_i, wv_i, c_proj_w = model.square_bf[i, 1:] if shaping else model.square_bf_plain[i]
        ve, w_gate = (ve4[i // 2], model.gates_bf[i]) if i in VE_BLOCKS else (None, None)
        z = forward_kernels.id_qkv_proj_prep_slot(
            n1, model.square_bf[i, 0], wk_i, wv_i, ve, w_gate, cos, sin,
            q_all, k_all, v_all, query_inv_scale, key_inv_scale,
            i, b, t, shaping)
        if i in VE_BLOCKS:
            ve_gates.append(z)
        window = t if (t <= SEQ // 2 or i % 4 == 3) else SEQ // 2
        fixed_attention.attention_lse_slot(q_all, k_all, v_all, lse_all, i, window, out=o_all[i])
        attn_out = torch.mm(o_all[i].view(m, D), c_proj_w)
        if i in retired:
            x, pending = mixed, attn_out
            n2s.append(None)
            acts.append(None)
            continue
        x, n2 = forward_kernels.id_add_and_norm(mixed, attn_out)
        mids[i] = x
        n2s.append(n2)
        act = acts_stack[i]
        forward_kernels.id_mlp_fc_act(n2, model.wide_bf[2 * i], hiddens_stack[i], act)
        acts.append(act)
        pending = torch.mm(act, model.wide_bf[2 * i + 1].T)
    streams[L - 1], final_bf, ro_stats = forward_kernels.id_add_and_norm_ro(x, pending, EPS)
    raw_f32 = torch.mm(final_bf, model.lm_head_bf, out_dtype=F32)
    return (x0, streams, n1s, n2s, acts, hiddens_stack, ve_gates, ve4, final_bf, raw_f32,
            q_all, k_all, v_all, query_inv_scale, key_inv_scale, lse_all, o_all, mids, ro_stats)


def early_wide_chain(model, n, hiddens, ct_e4, ct_sc, s8, n2s, credb, acts, retired, lr_scale=1.0, wide=False):
    side = model.wide_stream
    side.wait_stream(torch.cuda.current_stream())
    for z in (hiddens, ct_e4, ct_sc, s8, model.id_cproj_f8, model.id_cproj_sc, credb,
              *(x for x in n2s if x is not None), *(x for x in acts if x is not None)):
        z.record_stream(side)
    with torch.cuda.stream(side):
        id_p2p_gather.mm_wide_step(model, n, hiddens, ct_e4, ct_sc, s8, n2s, credb, acts, retired,
                                   sys.modules[__name__], lr_scale=lr_scale, wide=wide)
    return None


def identity_grad(model, idx, targets, rows_total, at, at_wide=None):
    """Measure Identity credits on this rank’s rows and launch their gradient collectives.
    Return the clean losses, collective handles and buffers, square-matrix gather and global token count."""
    t = idx.shape[1]
    n, m = rows_total * t, idx.numel()
    rope32 = model.rope[t]
    retired = model.retired
    anvil_scale = ID_WIDE_ANVIL_SCALE if WIDE_ON else 1.0
    main = torch.cuda.current_stream()
    pre_mat = None
    frame_mat_done = None
    if SHAPING_ON:
        owner = model.owner_stream
        owner.wait_stream(main)
        with torch.cuda.stream(owner):
            pre_mat = id_p2p_gather.precompute_frame_mat(model, bool(retired))
        frame_mat_done = torch.cuda.Event()
        frame_mat_done.record(owner)
    pre_static = None
    id_msq = None
    if not hasattr(model, 'wide_stream'):
        model.wide_stream = torch.cuda.Stream()
    ws = model.wide_stream
    ws.wait_stream(main)
    if REPLAY_ON:
        with torch.cuda.stream(ws):
            pre_static = id_mlp_replay.prepare_r76_static(model.wide_bf, model.lm_head, model.step_t)
    else:
        model.lm_head_t_bf.record_stream(ws)
        with torch.cuda.stream(ws):
            id_msq = clean_anchor.row_mean_sq_bf16(model.lm_head_t_bf)
    (x0, streams, n1s, n2s, acts, hiddens, ve_gates, ve4, final_bf, raw_f32,
     q_all, k_all, v_all, query_inv_scale, key_inv_scale, lse_all, o_all, mids, ro_stats) = forward_impl(
        model, idx, *rope32, SHAPING_ON, retired)
    y = targets.reshape(-1)
    signs, classes = identity_vocab.draws(model.step_t, model.rank, rows=2 if WIDE_ON else 1)
    hs = model.head_stream
    def _id_on_head_ready(h):
        hs.wait_stream(main)
        final_bf.record_stream(hs)
        h.record_stream(hs)
        with torch.cuda.stream(hs):
            id_kernels.staged_head_product(
                final_bf, h, model.owner_early_wire[model.wte.numel():].view_as(model.lm_head))
    if REPLAY_ON:
        main.wait_stream(model.wide_stream)
        for z in pre_static:
            z.record_stream(main)
        ws = model.wide_stream
        ws.wait_stream(main)
        hiddens.record_stream(ws)
        for _a in (acts[6], acts[7]):
            if _a is not None: _a.record_stream(ws)
        with torch.cuda.stream(ws):
            pre_routes = id_mlp_replay.prepare_r76_routes(hiddens, acts)
        token_losses, head_data, credit_top, id_moments, target_z = clean_anchor.readout(
            streams[L - 1], y, model.lm_head_t_bf, signs, classes, None, EPS, raw_f32, precomputed=ro_stats, id_w_msq=pre_static[0], bf16_credit=True, on_head_ready=_id_on_head_ready)
        main.wait_stream(ws)
        for z in pre_routes:
            z.record_stream(main)
        credb, credb_mlp, a_e4, a_scales, emb_credit = id_mlp_replay.compute_telescopic_credits(
            mids, hiddens, model.wide_bf, streams, x0, final_bf, model.lm_head, y, target_z, id_moments,
            model.lam_r, model.lam_0, credit_top, model.step_t, model.grad['lam_r'], model.grad['lam_0'],
            delta_scale=(2.0 if WIDE_ON else 3.0), pre_static=pre_static, pre_routes=pre_routes)
        early_wide_chain(model, n, hiddens, a_e4, a_scales, model.lam_r, n2s, credb_mlp, acts, retired,
                         lr_scale=anvil_scale, wide=WIDE_ON)
        wte_credit, wte_gain = emb_credit, model.one_gain
    else:
        main.wait_stream(model.wide_stream)
        id_msq.record_stream(main)
        token_losses, head_data, credit_top, _, _ = clean_anchor.readout(
            streams[L - 1], y, model.lm_head_t_bf, signs, classes, None, EPS, raw_f32,
            precomputed=ro_stats, id_w_msq=id_msq, need_moments=False, bf16_credit=True, on_head_ready=_id_on_head_ready)
        credb, c_x0_gain, ct_e4, ct_sc, s8 = id_kernels.block_and_scalar_credits(
            credit_top, x0, *streams[:L - 1], model.lam_r, model.lam_0, model.grad['lam_r'], model.grad['lam_0'])
        early_wide_chain(model, n, hiddens, ct_e4, ct_sc, s8, n2s, credb, acts, retired,
                         lr_scale=anvil_scale, wide=WIDE_ON)
        wte_credit, wte_gain = credit_top, c_x0_gain
    first = 0 if SHAPING_ON else 1  # of a block's [c_q, c_k, c_v, c_proj], the first this update trains
    c_proj_bf = model.square_bf[:, 3] if SHAPING_ON else model.square_bf_plain[:, 2]
    targets_o = torch.bmm(credb, c_proj_bf.transpose(1, 2))
    lexical, boundaries, wte_pos = identity_lexical.prepare(model, ve_gates, at_wide if WIDE_ON else at, wide=WIDE_ON)
    hs.wait_stream(main)
    for _z in (wte_credit, wte_gain, wte_pos, boundaries):
        _z.record_stream(hs)
    with torch.cuda.stream(hs):
        id_kernels.wte_csr_to_bf16(wte_credit, wte_gain, wte_pos, boundaries, model.owner_early_wire[:model.wte.numel()])
    got2 = torch.empty(3, L, m, H, HD, device=idx.device, dtype=BF16)
    skip_gate_sync = 3 in retired; hub_out = identity_centers.hub_dot(targets_o, o_all, skip0=skip_gate_sync)
    if SHAPING_ON:
        assert t <= SEQ // 2  # Identity's query scan covers the context with a causal mask.
        moment_kernels._moment_query_scores(
            q_all, k_all, v_all, targets_o, query_inv_scale, *rope32,
            lse_all, hub_out, got2[0], model.step_t, skip0=skip_gate_sync)
    moment_kernels.moment_key_scores(
        q_all, k_all, v_all, targets_o, key_inv_scale, *rope32,
        lse_all, hub_out, got2[1], got2[2], short_window=SEQ // 2, lexical=lexical, step_t=model.step_t, skip0=skip_gate_sync)
    side = model.owner_stream
    side.wait_stream(main)
    with torch.cuda.stream(side):
        id_p2p_gather.exchange_and_advance(
            model, model.lexical_sums_full if WIDE_ON else model.lexical_sums, boundaries,
            model.wide_step_t if WIDE_ON else model.narrow_step_t, n, pre_mat, sys.modules[__name__], wide=WIDE_ON)
    boundaries.record_stream(side)
    p2p = model.owner_stats_p2p
    sq_grad = p2p.sq_grad.view(-1, D, D)[:L * (4 - first)]
    sq_a = [x for i in range(L) for x in (*[n1s[i]] * (3 - first), o_all[i].view(m, D))]
    sq_b = [x for i in range(L) for x in (*(got2[j, i].view(m, D) for j in range(first, 3)), credb[i])]
    first_gate_step = (4 - first) * int(skip_gate_sync); id_kernels.at_b_layers(sq_a[first_gate_step:], sq_b[first_gate_step:], sq_grad[first_gate_step:])
    ss = model.side_stream
    ss.wait_stream(main)
    if frame_mat_done is not None:
        ss.wait_event(frame_mat_done)
    with torch.cuda.stream(ss):
        p2p.mm_pool.barrier(channel=2)
        id_p2p_gather.mm_sq_step(model, n, SHAPING_ON, anvil_scale, WIDE_ON)
    id_kernels.value_gate_credits_into(ve_gates, ve4, [got2[2, i] for i in VE_BLOCKS], [n1s[i] for i in VE_BLOCKS],
                                       [model.grad[f'gate{i}'] for i in VE_BLOCKS])
    e0, e1 = model.owner_early_end, model.owner_ve_start
    p2p.small_sym[:1040].copy_(model.flat_grad[e0:e1])
    main.wait_stream(model.head_stream)
    p2p.mm_pool.barrier(channel=3)
    id_p2p_gather._mm_bf16_k[(32,)](p2p.ew_mc, p2p.ew_mc, model.rank * 65536, 65536, 32, 256, 2, num_warps=8)
    return token_losses, n


ID_DECAY = 90  # the identity phase's last ID_DECAY updates (166-255): its Adam and ANVIL rates fall linearly towards ID_DECAY_FINAL
ID_DECAY_FINAL = 0.85


def id_rate_scale(step_t):
    left = (IDENTITY_UPDATES - step_t) / ID_DECAY
    return ID_DECAY_FINAL + (1 - ID_DECAY_FINAL) * torch.clamp(left, max=1.0)


@torch.compile(dynamic=False, options={'combo_kernels': True})
def adam_math_early(wte, lm_head, lm_head_bf, lm_head_t_bf, wte_g, lm_g, n: int,
                    m0, v0, v1, step_t, shaping: bool, pooled_common: bool, lr_scale: float = 1.0, wide: bool = False):
    eff_t = step_t + 0.5 if wide else step_t
    t = step_t + 1
    c1 = 1 - BETA1 ** t
    c2 = 1 - BETA2 ** t
    scale = id_rate_scale(eff_t) * lr_scale
    inv_sqrt_c2 = torch.rsqrt(c2)
    g0 = (wte_g.float() / n).to(BF16).float()
    m0_new = BETA1 * m0 + (1 - BETA1) * g0
    v0_new = BETA2 * v0 + (1 - BETA2) * g0.square()
    p0 = (wte.float() - (LR_WTE * scale) * (m0_new / c1) / (torch.sqrt(v0_new) * inv_sqrt_c2 + ADAM_EPS)).to(BF16)
    if shaping:
        p0 = constrain_wte_gate_energy(p0, step_t).to(BF16)
    wte.copy_(p0)
    m0.copy_(m0_new)
    v0.copy_(v0_new)
    g1 = lm_g.float() / n
    v1_new = BETA2 * v1 + (1 - BETA2) * g1.square()
    head_step = (LR * scale) * g1 / (torch.sqrt(v1_new) * inv_sqrt_c2 + ADAM_EPS)
    if pooled_common:
        common_step = head_step.mean(dim=1, keepdim=True)
        common_gradient = g1.mean(dim=1, keepdim=True)
        pooled_rms = v1_new.mean(dim=1, keepdim=True).sqrt() * inv_sqrt_c2
        pooled_step = common_gradient / (pooled_rms + ADAM_EPS)
        matched = pooled_step * (common_step.norm() / pooled_step.norm().clamp_min(1e-16))
        axis_scale = (matched * common_step).sum() / common_step.square().sum().clamp_min(1e-24)
        reflected = 2 * axis_scale * common_step - matched
        p1 = lm_head - ((head_step - common_step) + reflected)
    else:
        p1 = lm_head - head_step
    p1_bf = p1.to(BF16)
    lm_head.copy_(p1)
    lm_head_bf.copy_(p1_bf)
    lm_head_t_bf.copy_(p1_bf.T)
    v1.copy_(v1_new)


@torch.no_grad()
def word_radius(model, trial=False):
    w = model.wte.float()
    vh = model.v[1].mean(0).clamp_min(1.e-30)
    s = vh.log2()
    q = s.quantile(torch.tensor([.25, .5, .75], device=s.device))
    z = ((s - q[1]) / (q[2] - q[0]).clamp_min(1.e-6)).clamp(-2.5, 2.5)
    scale = (0.6 * z).clamp(-1.5, 1.5).exp2()
    model.wte.copy_((scale[:, None] * w).to(model.wte.dtype))


def update_id_frame(model):
    def center(z):
        z = z.float()
        return F.normalize(z - z.mean(0), dim=1).to(BF16)
    x = center(model.lm_head.mT)
    y = center(model.wte)
    xy = torch.mm(x.mT, y, out_dtype=F32)
    M = torch.stack((torch.mm(x.mT, x, out_dtype=F32), torch.mm(y.mT, y, out_dtype=F32)))
    Ib = torch.eye(D, device=M.device, dtype=F32).unsqueeze(0).expand(2, D, D)
    M = M + (0.2 * M.diagonal(dim1=1, dim2=2).mean(1, keepdim=True).clamp_min(1.e-20).unsqueeze(-1)) * Ib
    scale = M.abs().sum(1).amax(1, keepdim=True).clamp_min(1.e-20).unsqueeze(-1)
    Y, Z, I3 = M / scale, Ib.clone(), 3.0 * Ib
    for _ in range(9): C = 0.5 * (I3 - torch.bmm(Z, Y)); Y = torch.bmm(Y, C); Z = torch.bmm(C, Z)
    inv = (0.5 * Z + 0.5 * Z.transpose(1, 2)) * scale.rsqrt(); T = (inv[0] @ xy) @ inv[1]
    model.observed_frame.copy_(T * ((D / (T * T).sum().clamp_min(1e-24)).sqrt()))

@torch.compile(dynamic=False)
def measured_pair_scale(g, projected):
    base=g.float().view(-1,64);other=projected.float().view_as(base)
    mag=base.square().sum(1,keepdim=True)
    mixed=base+0.5*other*(mag/other.square().sum(1,keepdim=True).clamp_min(1.e-36)).sqrt()
    return mixed.view_as(g).to(g.dtype)


def train_step(model, run_id_frame=False):
    if run_id_frame:
        ps = model.prep_stream; ps.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(ps): update_id_frame(model)
    rank = model.rank
    at = model.narrow_step_t.long().view(1)
    length = 1024 if SHAPING_ON else ID_SEQ_LEN
    if WIDE_ON:
        at_wide = model.wide_step_t.long().view(1)
        batch = model.wide_rows.index_select(0, at_wide)[0]
        mine = batch[2 * rank:2 * rank + 2]
        idx, tgt = mine[:, :-1].contiguous().view(-1, length), mine[:, 1:].contiguous().view(-1, length)
        token_losses, n = identity_grad(model, idx, tgt, BATCH * idx.shape[0], at, at_wide=at_wide)
        lr_s, wi_f = ID_WIDE_LR_SCALE, True
    else:
        batch = model.rows.index_select(0, at)[0]
        idx, tgt = batch[rank, :-1].view(-1, length), batch[rank, 1:].view(-1, length)
        token_losses, n = identity_grad(model, idx, tgt, BATCH * idx.shape[0], at)
        lr_s, wi_f = 1.0, False
    p2p = model.owner_stats_p2p
    p2p.mm_pool.barrier(channel=4)
    main = torch.cuda.current_stream()
    hs = model.head_stream
    hs.wait_stream(main)
    with torch.cuda.stream(hs):
        e0, e1 = model.owner_early_end, model.owner_ve_start
        id_p2p_gather._mm_f32_1040_k[(1,)](p2p.sm_mc, model.flat_grad[e0:e1], num_warps=4)
        ps, gs, _ = zip(*model.adam[2:8])
        id_fast_kernels.id_adam_small(list(ps), list(gs), [model.gates_bf[i] for i in VE_BLOCKS], n,
                                      model.m[2:8], model.v[2:8], model.step_t, lr_s, wi_f)
    wte_n = model.wte.numel()
    wte_g, lm_g = model.owner_early_wire[:wte_n].view_as(model.wte), model.owner_early_wire[wte_n:].view_as(model.lm_head)
    if model.retired:
        if run_id_frame: main.wait_stream(model.prep_stream)
        projected = (lm_g.mT @ model.observed_frame).contiguous()
        id_fast_kernels.id_adam_early_plain(model.wte, model.lm_head, model.lm_head_bf, model.lm_head_t_bf,
                                            wte_g, lm_g, n, model.m[0], model.v[0], model.v[1],
                                            model.step_t, SHAPING_ON, lr_s, wi_f, projected)
    else:
        adam_math_early(model.wte, model.lm_head, model.lm_head_bf, model.lm_head_t_bf,
                        wte_g, lm_g, n, model.m[0], model.v[0], model.v[1],
                        model.step_t, SHAPING_ON, True, lr_s, wi_f)
    main.wait_stream(model.side_stream)
    main.wait_stream(model.owner_stream)
    main.wait_stream(model.wide_stream)
    main.wait_stream(model.head_stream)
    p2p.mm_pool.barrier(channel=5)
    torch.mean(token_losses, dim=0, keepdim=True, out=model.loss)
    if WIDE_ON:
        model.step_t.add_(2)
        model.wide_step_t.add_(1)
    else:
        model.step_t.add_(1)
        model.narrow_step_t.add_(1)


def arrange_tail_and_pack(tail_rows, wide_rows, tables):
    source = tail_rows.view(-1, identity_spacing.WINDOW, *tail_rows.shape[1:])
    counts = identity_spacing.edge_counts(source)
    order = identity_spacing.choose(counts, *tables)
    offsets = torch.arange(len(source), device=tail_rows.device)[:, None] * identity_spacing.WINDOW
    physical = (order + offsets).flatten()
    tail_rows.copy_(tail_rows.index_select(0, physical))
    wide_rows.copy_(torch.stack((tail_rows[0::2], tail_rows[1::2]), dim=2).reshape_as(wide_rows))


class IdentityPhase:
    """Capture the Identity graphs on random rows and restore the training state.
    Each donor retires at its scheduled update, and wide steps pack 16 rows (2 per GPU)."""
    def __init__(self, device, rank, world):
        self.order = np.random.default_rng((SEED + 1, 0)).permutation(TRAIN_ROWS)
        count = IDENTITY_UPDATES * BATCH
        self.order[:count] = identity_space.arrange(self.order[:count], BATCH, SEED)
        model = self.model = Model(device, rank, world)
        snapshot = [x.clone() for x in model.tensors()]
        global SHAPING_ON, WIDE_ON, REPLAY_ON
        narrow_steps = torch.arange(0, SHAPING_UPDATES, device=device, dtype=F32)
        wide_steps = torch.arange(SHAPING_UPDATES, IDENTITY_UPDATES, 2, device=device, dtype=F32)
        schedule = (
            (0, (), False, True),
            (32, (3,), False, True),
            (160, (2, 3), False, True),
            (SHAPING_UPDATES, (2, 3), True, False),
        )
        id_p2p_gather.bind_value_row_owners(model, LR_VE * id_rate_scale(narrow_steps))
        model.wide_owner_rates = LR_VE * ID_WIDE_LR_SCALE * id_rate_scale(wide_steps + 0.5)
        axis_seed = torch.randn((2, 512, 256), generator=torch.Generator().manual_seed(SEED + 831))
        model.pair_axis_seed = torch.linalg.qr(axis_seed).Q.contiguous().to(device)
        model.pair_axis = model.pair_axis_seed.clone()
        p2p_group = dist.new_group()
        model.owner_stats_p2p = id_p2p_gather.OwnerStatsP2P(device, p2p_group)
        model.owner_stats_p2p.bind_model(model)
        self.prep_stream = model.prep_stream = torch.cuda.Stream()
        identity_lexical.allocate(model)
        self.spacing_tables = identity_spacing.tables(device)
        self.prep_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.prep_stream):
            arrange_tail_and_pack(model.tail_rows.clone(), model.wide_rows.clone(), self.spacing_tables)
        torch.cuda.current_stream().wait_stream(self.prep_stream)
        model.lexical_peers = id_p2p_gather.LexicalExchange(model, p2p_group)
        side = torch.cuda.Stream()
        self.graphs = {}
        self.replay_graphs = {}
        pool = None
        try:
            for start, retired, wide, shaping in schedule:
                SHAPING_ON = shaping
                WIDE_ON = wide
                model.retired = retired
                if start == 32:
                    model.consolidate_units(3, 4, retired=(3,))
                if start == 160:
                    model.consolidate_units(2, 1, retired=(2, 3))
                model.square_bf_plain.copy_(model.square_bf[:, 1:4])
                for replay_flag, target in ((False, self.graphs), (True, self.replay_graphs)):
                    if replay_flag and start == 0:
                        continue
                    REPLAY_ON = replay_flag
                    side.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(side):
                        for _ in range(3 if (start == 0 and not replay_flag) else 2):
                            train_step(model)
                    torch.cuda.current_stream().wait_stream(side)
                    torch.cuda.synchronize()
                    torch._C._cuda_clearCublasWorkspaces()
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, pool=pool):
                        train_step(model)
                    attention_wire.flush_pending_tables()
                    target[start] = graph; pool = graph.pool()
                    if start == 32 and not replay_flag:
                        side.wait_stream(torch.cuda.current_stream())
                        with torch.cuda.stream(side):
                            for _ in range(2): train_step(model, run_id_frame=True)
                        torch.cuda.current_stream().wait_stream(side); torch.cuda.synchronize(); torch._C._cuda_clearCublasWorkspaces()
                        self._id_frame_step_graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(self._id_frame_step_graph, pool=pool): train_step(model, run_id_frame=True)
                        attention_wire.flush_pending_tables(); pool = self._id_frame_step_graph.pool()
        finally:
            SHAPING_ON = True
            WIDE_ON = False
            REPLAY_ON = False
        update_id_frame(model)
        order = torch.arange(H, device=device)
        for pass_id, rec in enumerate((5,)):
            surplus_plan(model, rec, order, pass_id)
        word_radius(model, trial=True)
        model.observed_frame.zero_()
        # Restore the fresh state: weights, optimizer state, bf16 copies and the update counters.
        with torch.no_grad():
            for x, saved in zip(model.tensors(), snapshot):
                x.copy_(saved)
            model.cast_all()
            model.step_t.zero_()
            model.narrow_step_t.zero_()
            model.wide_step_t.zero_()
            model.pair_axis.copy_(model.pair_axis_seed)
        (self._pa_graph, self._init_prefix_graph, self._tail_prep_graph,
         self._tail_finish_graph) = id_p2p_gather.capture_init_graphs(model, side, identity_lexical, self.prep_stream)
        if rank == 0:
            model.input_units()
        if rank == 3:
            model.block_head_order()
        torch.cuda.synchronize()
        dist.barrier()
    def bind_rows(self, rows):
        batches = rows[np.sort(self.order[:IDENTITY_UPDATES * BATCH].reshape(IDENTITY_UPDATES, BATCH), axis=1)]
        with torch.no_grad():
            self.model.rows.copy_(torch.from_numpy(batches[:SHAPING_UPDATES]))
            self.model.tail_rows.copy_(torch.from_numpy(batches[SHAPING_UPDATES:]))
    def run(self, on_started=None):
        self._init_prefix_graph.replay()
        self.prep_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.prep_stream):
            self._tail_prep_graph.replay()
        graph = self.graphs[0]
        rgraph = None
        for i in range(ACTUAL_IDENTITY_STEPS):
            if i == 1 and on_started is not None:
                on_started()
            if i == 4:
                torch.cuda.current_stream().wait_stream(self.prep_stream)
                self._tail_finish_graph.replay()
            if i == 120:
                self.prep_stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(self.prep_stream):
                    arrange_tail_and_pack(self.model.tail_rows, self.model.wide_rows, self.spacing_tables)
                    identity_lexical.bind_training_plan_wide(self.model)
                    self.model.lexical_peers.prep_wide_local(self.model.wide_lexical_plan[1])
            if i in (32, 96, 160):
                self.model.pair_axis_cur.copy_(self.model.square_bf[1::2, 3])
                self.model.owner_stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(self.model.owner_stream):
                    self._pa_graph.replay()
            if i == 32:
                self.model.consolidate_units(3, 4, retired=(3,))
            if i == 160:
                self.model.consolidate_units(2, 1, retired=(2, 3))
            if i in (32, 96, 160):
                torch.cuda.current_stream().wait_stream(self.model.owner_stream)
            if i == SHAPING_UPDATES:
                torch.cuda.current_stream().wait_stream(self.prep_stream)
                self.model.lexical_peers.finish_wide_masks()
                self.model.square_bf_plain.copy_(self.model.square_bf[:, 1:4])
                rgraph = None
            graph = self.graphs.get(i, graph)
            if i in self.replay_graphs:
                rgraph = self.replay_graphs[i]
            if i in (32, 96): self._id_frame_step_graph.replay()
            elif rgraph is not None and ((i < SHAPING_UPDATES and (SHAPING_UPDATES - 1 - i) % 4 == 0) or (i >= SHAPING_UPDATES and (ACTUAL_IDENTITY_STEPS - 1 - i) % 2 == 0)):
                rgraph.replay()
            else:
                graph.replay()
    def close(self):
        """Drops the graphs and the model (called after the timer, before validation)."""
        self.graphs.clear()
        self.replay_graphs.clear()
        self._id_frame_step_graph = self._pa_graph = self._init_prefix_graph = self._tail_prep_graph = self._tail_finish_graph = None
        self.model = None


CURRICULUM_PREFIX = 0.5


def batch_history_order(token_ids, order, settings):
    batches = order.reshape(-1, settings.wide_rows)
    n_vocab = settings.model.vocab_size
    hist = plan_host.batch_hists(token_ids,batches,n_vocab)
    inverse_scale = 1.0 / np.sqrt(np.maximum(hist.mean(axis=0), 1.0))
    basic_prefix = round(CURRICULUM_PREFIX * len(order) / settings.cut_batch)
    prefix_rows = basic_prefix * settings.cut_batch
    mixed_start, spill = divmod(prefix_rows, settings.wide_rows)
    spans = ((0, mixed_start), (mixed_start + int(spill != 0), len(batches)))
    permutation = np.arange(len(batches))
    for lo, hi in spans:
        for begin in range(lo, hi, 32):
            end = min(begin + 32, hi)
            counts = hist[begin:end]
            directions = (counts - counts.mean(axis=0)) * inverse_scale
            lengths = np.sqrt((directions * directions).sum(axis=1))
            directions /= np.maximum(lengths[:, None], 1e-12)
            gram = directions @ directions.T
            ordered_history = gram[0].copy()
            available = np.ones(len(counts), dtype=bool)
            available[0] = False
            for pos in range(1, len(counts)):
                preference = settings.batch_history_sign * ordered_history
                chosen = int(np.argmax(np.where(available, preference, -np.inf)))
                available[chosen] = False
                permutation[begin + pos] = begin + chosen
                ordered_history = 0.75 * ordered_history + gram[chosen]
    if not np.array_equal(np.sort(permutation), np.arange(len(batches))):
        raise RuntimeError('Cut optimizer batch permutation is incomplete')
    return batches[permutation].reshape(-1)


def difficulty_order(token_ids, settings):
    n, batch = len(token_ids), settings.cut_batch
    score = plan_host.score_rows(token_ids, settings.model.vocab_size)
    ordered = np.argsort(score, kind='stable')
    rng = np.random.default_rng(SEED)
    strata = ordered.reshape(batch, n // batch)
    plan = np.stack([rng.permutation(group) for group in strata], axis=1)
    prefix = round(CURRICULUM_PREFIX * len(plan))
    selected = plan[:prefix].copy()
    for column in range(batch):
        ranks = np.argsort(score[selected[:, column]], kind='stable')
        plan[:prefix, column] = selected[ranks, column]
    plan = np.take_along_axis(plan, np.argsort(rng.random(plan.shape), axis=1), axis=1)
    return plan.reshape(-1), score


def metrics_records(updates, settings, identity_loss, identity_seconds, cut_losses, cut_peaks, cut_seconds):
    """metrics.jsonl in #59's format: the Identity phase's record, then one record per Cut update (updates: cut_updates'
    tuples). Each loss is the mean over the update's tokens on all ranks; cut_peaks are bytes; every Cut record takes
    cut_seconds."""
    rows, length = IDENTITY_UPDATES * BATCH, settings.model.sequence_len
    records = [dict(step=ACTUAL_IDENTITY_STEPS, phase='identity', phase_step=ACTUAL_IDENTITY_STEPS, seqs=rows,
                    tokens=rows * length, train_loss=identity_loss, train_seconds=round(identity_seconds, 2))]
    for step, (group, loss, peak) in enumerate(zip(updates, cut_losses, cut_peaks, strict=True), 1):
        seqs = rows + group[-1] * settings.cut_batch
        records.append(dict(step=step + ACTUAL_IDENTITY_STEPS, phase='cut', phase_step=step, seqs=seqs, tokens=seqs * length,
                            train_loss=loss, peak_cuda_gb=round(peak / 1e9, 3), train_seconds=round(cut_seconds, 2)))
    return records


@torch.compile(dynamic=False)
def copy_handoff(table, classifier, writer):
    centered_classifier = classifier.float() - classifier.float().mean(0)
    direction = (centered_classifier.to(writer.dtype) @ writer).float().reshape(-1, H, HD)
    direction = F.normalize(direction, dim=-1)
    values = table.float().reshape(-1, H, HD)
    center = values.mean(0)
    residual = values - center
    length = residual.norm(dim=-1, keepdim=True)
    unit = residual / length.clamp_min(1e-12)
    before = (unit * direction).sum(-1, keepdim=True)
    tangent = direction - before * unit
    moved = F.normalize(unit + 0.2 * tangent, dim=-1)
    return (center + length * moved).reshape_as(table).to(table.dtype)


def train_stages(args, settings, device, rank, world):
    if world != 8:
        raise ValueError('This speedrun recipe requires eight GPUs')
    identity = IdentityPhase(device, rank, world)
    # The two phases draw disjoint rows from the seeded permutation.
    identity_indices = torch.from_numpy(identity.order[:IDENTITY_UPDATES * BATCH])
    keep = torch.ones(TRAIN_ROWS, dtype=torch.bool)
    keep[identity_indices] = False
    indices = torch.arange(TRAIN_ROWS)[keep]
    indices = indices[torch.randperm(len(indices), generator=torch.Generator().manual_seed(SEED + 1))]
    # The last 64 rows of the seeded permutation are trained as the four Cut updates after prefix_rows.
    pool_indices, extra_indices = indices[:-64], indices[-64:]
    horizon = (len(indices) - CUT_OMIT_BATCHES * settings.wide_rows) // settings.cut_batch
    base_updates = cut_updates(horizon, settings)
    nw=settings.short_cut_updates
    assert (len(base_updates)-nw)%2 == 0
    nq=(len(base_updates)-nw)//2
    updates=base_updates[:nw]+[base_updates[nw+2*i]+base_updates[nw+2*i+1] for i in range(nq)]
    train_count = horizon * settings.cut_batch
    prefix_rows = int(MERGE_FROM * (len(pool_indices) // settings.wide_rows)) * settings.wide_rows
    if rank == 0:
        if args.output.exists() and any(args.output.iterdir()):
            raise FileExistsError(f'Choose an empty output directory: {args.output}')
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / 'config.json').write_text(
            json.dumps(
                dict(
                    script='train/speedrun/run.py', world=world, seed=SEED, recipe=asdict(settings),
                    steps=len(updates) + ACTUAL_IDENTITY_STEPS,
                    epoch_updates=len(updates) + ACTUAL_IDENTITY_STEPS,
                    train_rows=train_count + IDENTITY_UPDATES * BATCH,
                    upstream='qlabs-eng/noise@4ff75316901c3d5c81795b8283b31bcce2bbb2fe',
                    torch_version=torch.__version__,
                ),
                indent=2,
            )
            + '\n'
        )

    # The Cut captures its three estimate graphs on two rows of random tokens.
    noise = torch.randint(0, settings.model.vocab_size, (settings.cut_batch, settings.model.sequence_len + 1),
                          generator=torch.Generator().manual_seed(SEED))
    gc.collect()
    torch.cuda.empty_cache()
    model = make_model(device, SEED, settings.model)
    model.transformer.h[0].attn.c_proj.weight.zero_()
    model.transformer.h[0].attn.c_q.weight.zero_()
    model.transformer.h[0].attn.c_v.weight.zero_().fill_diagonal_(1.0)
    for i in (2, 3):
        model.transformer.h[i].mlp.c_fc.weight.zero_()
        model.transformer.h[i].mlp.c_proj.weight.zero_()
    optimizer = make_optimizer(model, settings, horizon)
    publication = optimizer.optimizers[0].mlp_publication
    r4_frame_early = shared_frame.SharedRoot4Frame(device, SEED + 1000, rank=rank)
    r4_frame_short = shared_frame.SharedRoot4Frame(device, SEED + 2000, rank=rank)
    r4_frame_long = shared_frame.SharedRoot4Frame(device, SEED + 3000, rank=rank)
    kv_frame_early = cross_kv_replay.SharedKVFrame(device, SEED + 1000, rank, layer=5, n_probes=CROSS_KV_PROBES)
    kv_frame_short = cross_kv_replay.SharedKVFrame(device, SEED + 2000, rank, layer=5, n_probes=CROSS_KV_PROBES)
    kv_frame_long = cross_kv_replay.SharedKVFrame(device, SEED + 3000, rank, layer=5, n_probes=CROSS_KV_PROBES)
    route_sens = route_prepare.RouteSensitivityTracker(device)
    estimator = Cut(model, settings, SEED, rank, world, publication, r4_frame=r4_frame_long, kv_frame=kv_frame_long, route_sens=route_sens)
    estimator.query_tiles = (88, 56, 52)
    estimator.r4_stride, estimator.r4_phase, estimator.root4_positions, estimator.r4_corr_scale = (
        LONG_R4_STRIDE, LONG_R4_PHASE, SL_R4_POSITIONS, LONG_R4_CORR_SCALE)
    widen_anvil_schedule(optimizer, updates, settings)
    estimator.bind_flat_layout(optimizer)  # (the graph packs the gradients in the update's layout)
    pair_rows = noise[:2].to(device)
    short = Cut(model, settings, SEED, rank, world, publication, r4_frame=r4_frame_short, kv_frame=kv_frame_short, route_sens=route_sens)
    short.context_length = 1024
    short.r4_stride, short.r4_phase, short.root4_positions, short.r4_corr_scale = (
        SL_R4_STRIDE, SL_R4_PHASE, SL_R4_POSITIONS, SL_R4_CORR_SCALE)
    short.query_tiles = (72, 48, 44)
    short.bind_flat_layout(optimizer)
    x, y = pair_rows[:, :-1].contiguous(), pair_rows[:, 1:].contiguous()
    short.capture_pair_graph(
        x, y, stage_modes=stage_modes_for(settings.early_short_cut_updates + 1, settings.short_cut_updates, SL_R4_STRIDE, SL_R4_PHASE))
    estimator.capture_pair_graph(
        noise[:4,:-1].to(device).contiguous(), noise[:4,1:].to(device).contiguous(), stage_modes=stage_modes_for(settings.short_cut_updates + 1, len(updates), LONG_R4_STRIDE, LONG_R4_PHASE))
    early_short = Cut(model, settings, SEED, rank, world, publication, share_streams_from=short, r4_frame=r4_frame_early, kv_frame=kv_frame_early, route_sens=route_sens)
    early_short.context_length = 1024
    early_short.r4_stride, early_short.r4_phase, early_short.root4_positions, early_short.r4_corr_scale = (
        EARLY_R4_STRIDE, EARLY_R4_PHASE, EARLY_R4_POSITIONS, EARLY_R4_CORR_SCALE)
    early_short.query_tiles = (88, 56, 52)
    early_short.bind_flat_layout(optimizer)
    early_short.capture.compact_projection = True
    early_short.capture_pair_graph(
        x, y, warmup_stream=estimator._side_stream,
        stage_modes=stage_modes_for(1, settings.early_short_cut_updates, EARLY_R4_STRIDE, EARLY_R4_PHASE))
    del pair_rows
    random_pairs = noise[:4].to(device).view(2, 2, -1)
    warm_meta = torch.empty((2, 4, 4096), dtype=torch.int16, device=device)
    word_mlp.plans(random_pairs[:, :, :-1], warm_meta[:, 1:])
    pair_sampling.transition_orders(random_pairs[:, :, :-1], random_pairs[:, :, 1:], warm_meta[:, 0].view(2, 2, 2048))
    quad = noise[:8].to(device).view(2,4,-1)
    qmeta = torch.empty((2,4,8192), dtype=torch.int16, device=device)
    word_mlp.plans(quad[:,:,:-1], qmeta[:, 1:])
    pair_sampling.transition_orders(quad[:,:,:-1],quad[:,:,1:],qmeta[:,0].view(2,4,2048))
    del quad, qmeta, random_pairs, warm_meta
    optimizer.optimizers[0].capture_shard_graphs()
    updater = cut_update_graph.AdamGraphs(
        estimator, optimizer, updates, settings, horizon, lm_head_msq=optimizer._lm_head_msq,
        bf16_mirrors={id(model.get_submodule(name).weight): buf for name, buf in optimizer._adam_bf16.items()})
    optimizer.optimizers[0].capture_unified_update_graph(updater)
    optimizer.optimizers[1]._captured_update = updater
    del noise
    # Untimed, as in #44 (qlabs-eng/noise@3343973b, train_stages): read train.pt, split it by the seeded permutations
    # above and put the identity phase's batches on the GPU. No split or order here depends on the rows' contents;
    # load_rows only verifies their pinned hash.
    if rank == 0:
        plan_host.compile_host()
    all_rows = load_rows(args.data_dir / 'train.pt', TRAIN_ROWS)
    cut_rows = all_rows.index_select(0, pool_indices) if rank == 0 else None
    identity.bind_rows(all_rows.numpy())
    plan_group = dist.new_group(backend='gloo')
    staged_rows = torch.empty((train_count // world, all_rows.shape[1]), dtype=all_rows.dtype, pin_memory=True)
    device_rows = torch.empty(staged_rows.shape, dtype=staged_rows.dtype, device=device)
    copy_stream = torch.cuda.Stream()
    wrows = device_rows[:2*nw].view(nw,2,-1)
    qrows = device_rows[2*nw:].view(nq,4,-1)
    qmeta = torch.empty((nq,4,8192), dtype=torch.int16, device=device)
    wmeta = torch.empty((nw,4,4096), dtype=torch.int16, device=device)
    torch.empty(4 * 2 ** 30, dtype=torch.uint8, device=device)  # Prime the allocator for timed temporary buffers.
    # Pre-warm SnapshotMerger all_gather communicators + head_metric all_reduce before timer (zero NCCL during normal Cut steps!)
    anvil = optimizer.optimizers[0]
    for _g, (_store, _chunk) in enumerate(zip(anvil.rank_stores, anvil.rank_chunks)):
        dist.all_gather_into_tensor(torch.zeros_like(_store), torch.zeros_like(_store[:_chunk]), group=cut_group(_g))
    updater.refresh_head_metric(anvil.cut_symm)
    updater.head_gram.copy_(updater.head_eye)
    updater.head_metric.copy_(updater.head_eye)
    torch.cuda.synchronize()
    average_steps = average_plan(updates, settings.average_knots)
    anvil_ids = {id(p) for b in anvil.batches for p in b[0]}
    replicated_params = [(n, p) for n, p in model.named_parameters() if id(p) not in anvil_ids]
    owned_masters = [s.view(world, -1)[rank] for s in anvil.rank_stores]
    mlp_writer = anvil.rank_offsets[anvil.rank_groups[-1][-1]]
    writer = owned_masters[-1][mlp_writer:]
    last_block = model.config.n_layer - 1
    merger = snapshot_merge.SnapshotMerger(
        replicated_params, owned_masters, mlp_writer, average_steps, rank, last_block, MLP_WRITER_BLEND, device)
    if rank in (7,):
        test=[torch.eye(512,device=device),torch.eye(512,device=device)];_choose_links(test,test,None,[]);del test
    merger.warmup()
    qm_here = rank not in (2, 3)
    if qm_here:
        qm_r = owned_masters[-1][:mlp_writer].view(2048, 512)
        qm_w = owned_masters[-1][mlp_writer:].view(512, 2048)
        qm_n = torch.zeros(2048, device=device)
        qm_c = torch.zeros_like(qm_w)
    # Capture Root-4, route-sensitivity, and block-5 Cross-KV frame refresh CUDA graphs (restoring all state).
    refresh_stream = torch.cuda.Stream()
    kv_stream = torch.cuda.Stream()
    cov_ready, refresh_done, kv_done = torch.cuda.Event(), torch.cuda.Event(), torch.cuda.Event()
    for cut in (early_short, short, estimator):
        cut._refresh_stream, cut._gram_ready, cut._refresh_done = refresh_stream, cov_ready, refresh_done
        cut._kv_stream, cut._kv_done = kv_stream, kv_done
    copy_table = model.value_embeds['7'].weight
    copy_classifier = early_short._bf16_weights['lm_head']
    copy_writer = early_short._bf16_weights['transformer.h.7.attn.c_proj']
    copy_handoff(copy_table, copy_classifier, copy_writer)
    updater.prepare_value_axes(early_short._bf16_weights)
    updater.value_axes.zero_()
    r4_pool = None
    for rf in (r4_frame_early, r4_frame_short, r4_frame_long):
        r4_pool = rf.capture_graphs(early_short._bf16_weights, refresh_stream, pool=r4_pool)
    r4_pool = route_sens.capture_graphs(
        early_short._bf16_weights, (r4_frame_early, r4_frame_short, r4_frame_long), refresh_stream, pool=r4_pool)
    kv_pool = None
    for kvf in (kv_frame_early, kv_frame_short, kv_frame_long):
        kv_pool = kvf.capture_graphs(early_short._bf16_weights, kv_stream, pool=kv_pool)
    torch.cuda.current_stream().wait_stream(refresh_stream)
    torch.cuda.current_stream().wait_stream(kv_stream)
    # For metrics.jsonl: this rank's sum of each Cut update's clean token losses (wide_step) and three timestamps of
    # the main stream, all read after the timer, as is rank 0's peak allocated bytes.
    cut_loss_sums = torch.full((len(updates),), float('nan'), device=device)
    start_event, identity_end, cut_end = (torch.cuda.Event(enable_timing=True) for _ in range(3))
    _ = torch.ones((VOCAB,), device=device).quantile(torch.tensor([.25, .5, .75], device=device))
    _w_w = F.normalize(identity.model.wte.float(), dim=1).to(BF16); _ = torch.mm(torch.ones((cut_mlp.INPUT_UNITS // 2, D), device=device, dtype=BF16), _w_w.T, out_dtype=F32).argmax(1); del _w_w
    torch.cuda.reset_peak_memory_stats()
    gc.collect()
    gc.freeze()
    torch.cuda.synchronize()
    for stage in (early_short, short, estimator):
        stage._packed.zero_()
        stage.capture.buffers.clear()
        stage.receiver.clear()
    torch.cuda.synchronize()
    with torch.no_grad():
        id_kernels.recenter_gate_logits(model, optimizer, cut_mlp.INPUT_UNITS)
        torch.cuda.synchronize()
        identity.model.gate_cap = torch.cuda.CUDAGraph()
        with torch.cuda.graph(identity.model.gate_cap):
            identity.model.gate_tmp = id_kernels.recenter_gate_logits(model, optimizer, cut_mlp.INPUT_UNITS)
    begin_training()
    start = time.perf_counter()
    start_event.record()
    def prepare_rows():
        if rank == 0:
            token_ids = cut_rows.numpy()[:, 1:]
            curriculum, pool_difficulty = difficulty_order(token_ids, settings)
            order = batch_history_order(token_ids, curriculum, settings)
            pool = pool_indices[torch.from_numpy(order)]
            full = torch.cat((pool[:prefix_rows], extra_indices, pool[prefix_rows:])).view(-1, settings.wide_rows)
            # Drop 18 evenly spaced batches (6 full-span, then 8 and 4 mid-span) to form the 770-batch reference pool.
            def _drop_indices(arr, drop_idx):
                keep_m = torch.ones(len(arr), dtype=torch.bool)
                keep_m[drop_idx] = False
                return arr[keep_m]
            reference_batches = _drop_indices(full, (2 * torch.arange(6) + 1) * len(full) // 12)
            reference_batches = _drop_indices(reference_batches, 127 + (2 * torch.arange(8) + 1) * (699 - 127) // 16)
            reference_batches = _drop_indices(reference_batches, 127 + torch.cat((
                (2 * torch.arange(2) + 1) * (699 - 127) // 4,
                (4 * torch.arange(2) + 1) * (699 - 127) // 8,
            )))
            middle = torch.arange(127, 695)
            drop_n = len(reference_batches) - len(base_updates)
            omissions = middle[(2 * torch.arange(drop_n) + 1) * middle.numel() // (2 * drop_n)]
            budget_mask = torch.ones(len(reference_batches), dtype=torch.bool)
            budget_mask[omissions] = False
            difficulty = np.full(TRAIN_ROWS, np.nan)
            difficulty[pool_indices.numpy()] = pool_difficulty
            chosen = document_selector.choose_rows(
                all_rows.numpy(), reference_batches.numpy(), budget_mask.numpy(), omissions.numpy(),
                identity_indices.numpy(), difficulty)
            used = torch.from_numpy(chosen)
        else:
            used = indices.new_empty(train_count)
        dist.broadcast(used, src=0, group=plan_group)
        local = used.view(len(base_updates),world,2)[:,rank].reshape(-1)
        torch.index_select(all_rows, 0, local, out=staged_rows)
        with torch.cuda.device(device), torch.cuda.stream(copy_stream):
            device_rows.copy_(staged_rows, non_blocking=True)
        return used

    id_done = torch.cuda.Event()
    with ThreadPoolExecutor(max_workers=1) as pool:
        plan_box = []
        identity.run(on_started=lambda: plan_box.append(pool.submit(prepare_rows)))
        id_done.record()
        used = plan_box[0].result()
    copy_stream.wait_event(id_done)
    with torch.cuda.stream(copy_stream):
        for staged, meta in ((qrows,qmeta),(wrows,wmeta)):
            s_count,n_lanes=staged.shape[:2]
            word_mlp.plans(staged[:,:,:-1],meta[:,1:])
            pair_sampling.transition_orders(staged[:,:,:-1],staged[:,:,1:],meta[:,0].view(s_count,n_lanes,2048))
    with torch.no_grad():
        main_s = torch.cuda.current_stream()
        def _launch_frame_inits():
            refresh_stream.wait_stream(main_s)
            kv_stream.wait_stream(main_s)
            with torch.cuda.stream(refresh_stream):
                r4_frame_early.init_from_weights(early_short._bf16_weights)
                route_sens.run_staged(r4_frame_early)
                route_sens.commit_staged()
            copy_stream.wait_stream(main_s)
            with torch.cuda.stream(kv_stream):
                kv_frame_early.init_from_weights(early_short._bf16_weights); copy_table.copy_(copy_handoff(copy_table, copy_classifier, copy_writer))
            with torch.cuda.stream(copy_stream): updater.prepare_value_axes(early_short._bf16_weights)
        identity.model.transfer_to_cut(model, optimizer, on_weights_ready=_launch_frame_inits)
        main_s.wait_stream(refresh_stream)
        main_s.wait_stream(kv_stream)
    identity_end.record()
    torch.cuda.current_stream().wait_stream(copy_stream)
    means_stream = torch.cuda.Stream()
    active = early_short
    short_end = settings.short_cut_updates
    anvil.cut_symm.clear_rank3_wire()
    stages = {settings.early_short_cut_updates + 1: short, short_end + 1: estimator}  # by their first update
    for step in range(1, len(updates) + 1):
        if step in stages:  # the stage's Cut takes over behind the last replay, at its generators' states
            previous, active = active, stages[step]
            torch.cuda.current_stream().wait_stream(previous._stage_stream)
            for source, dest in zip(previous.graph_generators(), active.graph_generators()):
                dest.set_state(source.get_state())
            if active is short:  # (with the first stage's streams and replay event)
                anvil.cut_symm.clear_rank3_wire()
                previous._stage_stream.wait_stream(torch.cuda.current_stream())
                for name in ('_stage_stream', '_replay_done'):
                    setattr(short, name, getattr(previous, name))
                short._stage_stream.wait_stream(torch.cuda.current_stream())
            else:  # (2,048-token contexts from here: rotary_key_gain)
                anvil.rotary_gain.fill_(1.)
                estimator._means_done = short._means_done
        if step <= nw:
            batch, metadata = wrows[step-1],wmeta[step-1]
        else:
            batch, metadata = qrows[step-nw-1],qmeta[step-nw-1]
        # views of the device rows, copied into the graphs' inputs on the staging stream
        rows_in, rows_out = (batch[:, :-1], batch[:, 1:])
        # Root 4 and Cross-KV frames for the next update are rebuilt while this update's replay runs: from a seeded
        # random start when the next update opens a stage, and warm-started at update 16 and every
        # ROOT4_FRAME_REFRESH-th update (skipping the 16 updates after the switch to long contexts).
        nxt = step + 1
        if nxt in stages:
            async_refresh = (stages[nxt].r4_frame, stages[nxt].kv_frame, True)
        elif (nxt == 16 or nxt % ROOT4_FRAME_REFRESH == 0) and not short_end < nxt <= short_end + 16:
            rf = active.r4_frame if nxt <= R4_TAIL_STOP else None
            kvf = active.kv_frame if nxt <= CROSS_KV_TAIL_STOP else None
            async_refresh = (rf, kvf, False) if (rf is not None or kvf is not None) else None
        else:
            async_refresh = None
        use_r4 = (step <= R4_TAIL_STOP) and ((active.r4_stride <= 1) or (step % active.r4_stride == active.r4_phase))
        active.wide_step(rows_in, rows_out, metadata, optimizer, cut_loss_sums[step - 1],
                         async_refresh=async_refresh, use_kv=kv_active_for_step(step), use_r4=use_r4)
        if step in average_steps:
            means_stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(means_stream):
                merger.record_knot()
                if qm_here:
                    qn = qm_r.square().sum(1)
                    qm_n.lerp_(qn, average_steps[step])
                    qm_c.lerp_(qm_w * qn, average_steps[step])
                active._means_done = torch.cuda.Event()
                active._means_done.record()
    cut_end.record()
    torch.cuda.current_stream().wait_stream(means_stream)
    mlp_proj = model.transformer.h[rank].mlp.c_proj.weight
    assert writer.data_ptr() == mlp_proj.data_ptr()
    assert writer.numel() == mlp_proj.numel()
    if qm_here:
        beta = merger.w_mlp_writer
        final_n = qm_r.square().sum(1)
        qavg_c = torch.lerp(qm_w * final_n, qm_c, beta)
    send_bufs = merger.end_merge_owned()
    if qm_here:
        merged_r = send_bufs[-1][:mlp_writer].view(2048, 512)
        merged_w = send_bufs[-1][mlp_writer:].view(512, 2048)
        denom = merged_r.square().sum(1).clamp_min(1e-12)
        merged_w.lerp_(qavg_c / denom, 0.75)
    works = [dist.all_gather_into_tensor(store, send_buf, group=cut_group(g), async_op=True)
             for g, (store, send_buf) in enumerate(zip(anvil.rank_stores, send_bufs))]
    merger.end_merge_replicated()
    for w in works:
        w.wait()
    torch.cuda.synchronize()
    end_training()
    elapsed = time.perf_counter() - start
    if rank == 0:
        cut_peaks = [torch.cuda.max_memory_allocated()] * len(updates)

    assert (model.x0_lambdas[list((1, 3, 5))] == 0).all()
    identity_loss = average_ranks(identity.model.loss.clone())
    # Every Cut update's clean loss, from the sums wide_step took (NaN where none was written).
    if not (torch.isfinite(identity_loss).all() and torch.isfinite(cut_loss_sums).all()):
        bad = (~torch.isfinite(cut_loss_sums)).nonzero().flatten()[:4].tolist()
        raise FloatingPointError(f'Identity loss {identity_loss.item()}, first non-finite Cut indices {bad}')
    cut_losses = average_ranks(torch.cat((cut_loss_sums[:nw], cut_loss_sums[nw:]/2)) / (2*settings.model.sequence_len))
    identity.close()
    state = {name: value.detach().cpu() for name, value in model.state_dict().items()}
    assert state['transformer.h.0.mlp.c_fc.weight'][cut_mlp.INPUT_UNITS:].count_nonzero().item() == 0
    assert state['transformer.h.0.mlp.c_proj.weight'][:, cut_mlp.INPUT_UNITS:].count_nonzero().item() == 0
    for kind in ('c_q', 'c_proj'):
        assert state[f'transformer.h.0.attn.{kind}.weight'].count_nonzero().item() == 0
    if rank == 7:
        for k in ('c_q', 'c_k'):
            hv = state[f'transformer.h.7.attn.{k}.weight'].reshape(8, 64, 512)
            assert torch.equal(hv[0::2], hv[1::2]) and torch.equal(hv[4:6], hv[6:8])
    assert state['transformer.h.3.attn.c_proj.weight'][:, HD:].count_nonzero().item() == 0
    assert state['transformer.h.3.attn.c_v.weight'][HD:].count_nonzero().item() == 0
    assert state['value_embeds.3.weight'][:, HD:].count_nonzero().item() == 0
    if rank == 3:
        q, k = (state[f'transformer.h.3.attn.{kind}.weight'].view(H, 2, HD // 2, D) for kind in ('c_q', 'c_k'))
        phase = anvil.key_phase.cpu().unsqueeze(-1)
        c, s = phase.cos(), phase.sin()
        fit = torch.stack((c * q[:, 0] - s * q[:, 1], s * q[:, 0] + c * q[:, 1]), dim=1)
        assert ((k - fit).norm(dim=(1, 3)) <= 1e-5 * k.norm(dim=(1, 3)).clamp_min(1e-12)).all()
    assert state['transformer.h.2.mlp.c_fc.weight'].count_nonzero().item() == 0
    assert state['transformer.h.2.mlp.c_proj.weight'].count_nonzero().item() == 0
    assert state['transformer.h.3.mlp.c_fc.weight'].count_nonzero().item() == 0
    assert state['transformer.h.3.mlp.c_proj.weight'].count_nonzero().item() == 0
    for name in ('c_v', 'c_proj'):
        assert state[f'transformer.h.2.attn.{name}.weight'].count_nonzero().item() == 0
    if rank == 0:
        w = state['transformer.h.0.mlp.c_proj.weight'].view(256, 2, 2048)
        a = anvil.writer_axis.cpu()
        assert torch.linalg.vector_norm(w - (w * a).sum(1, keepdim=True) * a) < 1e-5 * w.norm()
    if rank == 1:
        key = state['transformer.h.1.attn.c_k.weight'].view(H, 2, 8, 4, D)
        basis = anvil.key_band_basis.cpu().view(H, 2, 8, 4, 1)
        projected = basis * (basis * key).sum((1, 3), keepdim=True)
        assert (key - projected).norm() < 1e-5 * key.norm()
    result = dict(
        val_loss=evaluate(state, args.data_dir), train_seconds=round(elapsed, 2),
        steps=len(updates) + ACTUAL_IDENTITY_STEPS, identity_steps=ACTUAL_IDENTITY_STEPS, cut_steps=len(updates),
        seqs=train_count + IDENTITY_UPDATES * BATCH,
        tokens=(train_count + IDENTITY_UPDATES * BATCH) * settings.model.sequence_len,
        peak_cuda_gb=round(torch.cuda.max_memory_allocated() / 1e9, 3), average_samples=len(average_steps),
    )
    if rank == 0:
        all_used = torch.cat((identity_indices, used))
        assert all_used.unique().numel() == len(all_used) == result['seqs'] == TRAIN_ROWS - CUT_OMIT_BATCHES * settings.wide_rows
        metrics = metrics_records(updates, settings, identity_loss.item(),
                                  start_event.elapsed_time(identity_end) / 1000,
                                  cut_losses.tolist(), cut_peaks, start_event.elapsed_time(cut_end) / 1000)
        (args.output / 'metrics.jsonl').write_text(''.join(json.dumps(m) + '\n' for m in metrics))
        if not args.no_ckpt:
            torch.save(state, args.output / 'final.pt')
        (args.output / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
        print(json.dumps(result), flush=True)


def main():
    torch.set_grad_enabled(False)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data-dir', type=Path, default=Path('data'))
    parser.add_argument('--output', type=Path, default=Path('logs/speedrun'))
    parser.add_argument('--no-ckpt', action='store_true')
    args = parser.parse_args()
    settings = Settings()
    rank, world = int(os.environ['RANK']), int(os.environ['WORLD_SIZE'])
    if torch.cuda.is_initialized():
        raise RuntimeError('NCCL_ENV must be set before CUDA starts')
    os.environ.update({key: str(value) for key, value in NCCL_ENV.items()})  # before NCCL initializes
    torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
    device = torch.device('cuda', torch.cuda.current_device())
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('high')
    torch.distributed.init_process_group('nccl', device_id=device, pg_options=nccl_options())
    train_stages(args, settings, device, rank, world)
    CUT_GROUPS.clear()
    torch.distributed.destroy_process_group()


if __name__ == '__main__':
    main()
