"""Forward-only Noise training on eight H100s: track 2, the speedrun to validation loss 3.5.

Builds on qlabs-eng/noise#61 (the upstream commit in config.json) and keeps its three parts.

Identity phase: 255 updates of eight rows. The first 195 split each row into two 1,024-token
contexts. The last 60 use one 2,048-token context and do not update the queries, and their batches
are reordered within windows of six updates. Query credits are measured on one position of each
adjacent pair, at weight 2. At initialization block 1's rotary query/key heads also read along the
estimated mean of block 0's MLP write (structured_start).

Cut: 788 updates of 16 rows, two per GPU; updates 1-704 split each row into two 1,024-token
contexts. Root 6 (block 6) is replayed on every position along a full basis, root 5 (block 5) along
16 approximately orthonormal directions per token (root5_replay), and root 4 (block 4) on 132, 396
or 462 positions per row along 256 or 128 directions (shared_frame). The MLP route selector
approximates global top K (route_prepare). Root 4's positions are #61's systematic draw, with a
mass from the norm of root 5's credit times a factor from block 5's forward attention
(query_context). Two second-order sums of the readout expansion use 128 of the 4,096 classes. Query
credits are measured on 20, 28 or 32 of every 64 positions.

Three credit products take both operands in 8-bit floats (E4M3), an approximation: a block's credit
times mlp.c_proj in both phases (cut_mlp), and times attn.c_proj in the Cut (initial_hub).

Optimizers: as in #61, each GPU updates its block's matrices (not the value gate) with ANVIL and
Adam updates the rest. In the Cut's input embedding and four value tables, each group of 64
adjacent channels of a token row shares one bf16 second moment. The Cut's ANVIL (polar_kernels)
limits each gradient row's difference from its fast average, gates each polar step by the coherence
of the eight GPUs' gradients, takes the updates of c_v and attn.c_proj in metrics computed from the
block's own weights (an approximation), and rescales every hidden unit's c_fc row and c_proj
column, leaving the MLP's output unchanged up to rounding.

End: every parameter is blended with a weighted average of 48 weight snapshots taken from Cut update
238 on. The blend's coefficients and the snapshot schedule are constants of the code, and the blend
reads no row.

All 14,648 training rows feed exactly one update. Before the timer the script builds both models,
their optimizers and root 4's frames from seed 0, captures its CUDA graphs and compiles its kernels
on random tokens, runs the Cut's collectives and root 4's frame rebuild on zeros, the seed-0 weights
or an identity Gram, restores the training state these passes changed, and makes one 4 GiB
allocation so that the caching allocator holds free blocks. It also reads train.pt, splits it by
the seeded permutations and puts the Identity batches on the GPUs. No statistic of a training row
is computed before the timer, and validation runs after it.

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
import attention_wire  # noqa: E402
import id_kernels  # noqa: E402
import identity_lexical  # noqa: E402
import identity_spacing  # noqa: E402
import lexical_peers  # noqa: E402
import forward_kernels  # noqa: E402
import fixed_attention  # noqa: E402
import gate_head_dot  # noqa: E402
import cut_mlp  # noqa: E402
import cut_update_graph  # noqa: E402
import frozen_attention  # noqa: E402
import clean_anchor  # noqa: E402
import identity_head_product  # noqa: E402
import identity_vocab  # noqa: E402
import identity_centers  # noqa: E402
import coordinate_gate  # noqa: E402
import scan_operands  # noqa: E402
import value_row_owners  # noqa: E402
import paired_walsh  # noqa: E402
import terminal_panels  # noqa: E402
import replay_anchor  # noqa: E402
import pair_sampling  # noqa: E402
import route_prepare  # noqa: E402
import bin_attention  # noqa: E402
import query_bank  # noqa: E402
import selected_payload  # noqa: E402
import query_context  # noqa: E402
import query_sampling  # noqa: E402
import polar_kernels  # noqa: E402
import shared_frame  # noqa: E402
import root5_replay  # noqa: E402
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
    """Call after the random-token warmup, with every training state built from or restored to its seed-0 start."""
    _boundary(BEGIN_MARKER)


def end_training() -> None:
    """Call after the last update and the weight-average blend."""
    _boundary(END_MARKER)


SEED = 0
# Root 4 by stage: positions per row, and the frame's directions with how many span the leading weight subspace.
ROOT4_POSITIONS = 462        # updates 705-788
ROOT4_POSITIONS_SHORT = 396  # updates 129-704
ROOT4_POSITIONS_EARLY = 132  # updates 1-128
ROOT4_PROBES_EARLY, ROOT4_TOP_EARLY = 256, 224
ROOT4_PROBES_SHORT, ROOT4_TOP_SHORT = 128, 96
ROOT4_PROBES_LONG, ROOT4_TOP_LONG = 128, 96
ROOT4_FRAME_REFRESH = 48  # the frame is rebuilt for update 16 and multiples of this, except the 16 after short_end
FROZEN_QK_PREFIX = 1  # the Cut leaves the queries and keys of this many leading blocks as the identity phase left them
IDENTITY_UPDATES, IDENTITY_SCHEDULE = 255, 1831  # hand off to Cut after 255 of 1831 planned identity updates
EPS = torch.finfo(torch.float32).eps
HADAMARDS = {}
torch._dynamo.config.cache_size_limit = 64


def model_config():
    return GPTConfig(sequence_len=2048, vocab_size=4096, n_layer=8, n_head=8,
      n_kv_head=8, n_embd=512, window_pattern='SSSL')


@dataclass
class Settings:
    model: GPTConfig = field(default_factory=model_config)
    batch_history_sign: int = -1
    average_knots: int = 48
    early_short_cut_updates: int = 128
    short_cut_updates: int = 704
    post_switch_long_qk_boost: float = 1.25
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
    fc_sigma: float = 0.05
    route_k_late: int = 64  # routes kept per token in each scored block
    query_moment_sigma: float = 0.003
    depth_query_low: int = 20
    depth_query_high: int = 28
    depth_query_panel: int = 1024
    chain_sigma: float = 0.014
    chain_pps_floor: float = 0.25  # share of each token's draw probability that is uniform
    joint_root_groups: tuple = ((4,), (5,), (6,))
    chain_tokens: int = 2048
    query_replay_long_layers: tuple = (5,)
    gate_path_sigma: float = 0.01
    query_keys: int = 16
    key_sigma: float = 0.0045
    emb_scale: float = 600.0
    lambda_scale: float = 15.0
    resid_rate_gain: float = 0.3429971702850177
    x0_rate_gain: float = 1.3719886811400708


def hadamard(d, device, dtype):
    if (d, device, dtype) not in HADAMARDS:
        H = torch.ones(1, 1, device=device)
        while H.shape[0] < d:
            H = torch.cat([torch.cat([H, H], 1), torch.cat([H, -H], 1)], 0)
        HADAMARDS[d, device, dtype] = H.to(dtype)
    return HADAMARDS[d, device, dtype]


def average_ranks(tensor):
    torch.distributed.all_reduce(tensor, op=torch.distributed.ReduceOp.SUM)
    tensor.div_(torch.distributed.get_world_size())
    return tensor


def capture_forward(model, idx, weights, sigma):
    """GPT.forward (utils/model.py) on bf16 weights, by the kernels of forward_kernels, fixed_attention and cut_mlp,
    returning what the estimate reads: the Linears' inputs and outputs it uses, the embeddings' outputs, each block's
    input, clean mid (blocks 4 to 7) and output streams, each attention window's head-major (layers, B, 8, T, 64)
    buffers and the blocks' (8, tokens, *) stacks.
    weights: the Linears' bf16 weights by module name. sigma: the query moves' relative step."""
    inputs, outputs, blocks = {}, {}, {}
    b, t = idx.shape
    m = b * t
    dev = idx.device
    L = model.config.n_layer
    cos, sin = model.cos[0, :t, 0], model.sin[0, :t, 0]
    n_win = (6, 2)
    n_act = (6 - FROZEN_QK_PREFIX, 2)
    q_win = tuple(torch.empty((n, b, 8, t, 64), device=dev, dtype=torch.bfloat16) for n in n_win)
    k_win = tuple(torch.empty((n, b, 8, t, 64), device=dev, dtype=torch.bfloat16) for n in n_win)
    v_win = tuple(torch.empty((n, b, 8, t, 64), device=dev, dtype=torch.bfloat16) for n in n_win)
    qr_win = tuple(torch.empty((n, b, 8, t, 64), device=dev, dtype=torch.bfloat16) for n in n_act)
    kr_win = tuple(torch.empty((n, b, 8, t, 64), device=dev, dtype=torch.bfloat16) for n in n_act)
    sq_win = tuple(torch.empty((n, b, 8, t), device=dev, dtype=torch.float32) for n in n_act)
    st_win = tuple(torch.empty((n, b, 8, t), device=dev, dtype=torch.float32) for n in n_act)
    lse_win = tuple(torch.empty((n, b, 8, t), device=dev, dtype=torch.float32) for n in n_win)

    xn_stack, y_stack, n2_stack = (torch.empty((L, m, 512), device=dev, dtype=torch.bfloat16) for _ in range(3))
    hid_stack, act_stack = (torch.empty((L, m, 2048), device=dev, dtype=torch.bfloat16) for _ in range(2))
    psq_stack = torch.empty((L, m, 16), device=dev, dtype=torch.float32)

    emb5, x0, blk, xn_bf16 = cut_update_graph.gather_cut_embeddings(
        model.transformer.wte.weight, *(model.value_embeds[str(i)].weight for i in attention_wire.VE_LAYERS),
        idx, model.resid_lambdas, model.x0_lambdas, xn_stack[0].view(b, t, 512))
    e = emb5[0]
    inputs['transformer.wte'], outputs['transformer.wte'] = idx, e
    outputs['x0'] = x0
    xn_gate = None
    for i, block in enumerate(model.transformer.h):
        p = f'transformer.h.{i}.'
        has_v = str(i) in model.value_embeds
        ve = None
        w_gate = None
        if has_v:
            ve = emb5[1 + i // 2]
            outputs[f'value_embeds.{i}'] = ve
            inputs[p + 'attn.ve_gate'] = xn_gate
            w_gate = weights[p + 'attn.ve_gate']
        blocks[i] = blk
        inputs[p + 'attn.c_q'] = xn_bf16
        wi = 1 if (i % 4 == 3) else 0
        slot = (i // 4) if wi == 1 else (i - i // 4)
        aslot = -1 if i < FROZEN_QK_PREFIX else (slot if wi == 1 else slot - FROZEN_QK_PREFIX)
        gate_z = forward_kernels.qkv_proj_prep_slot(
            xn_bf16, weights[p + 'attn.qkv'], ve, w_gate, cos, sin,
            q_win[wi], k_win[wi], v_win[wi], qr_win[wi], kr_win[wi], sq_win[wi], st_win[wi],
            slot, aslot, sigma)
        if has_v:
            outputs[p + 'attn.ve_gate'] = gate_z
        y = fixed_attention.attention_lse_slot(
            q_win[wi], k_win[wi], v_win[wi], lse_win[wi], slot, model.window_sizes[i][0],
            out=y_stack[i].view(b, t, 512))
        inputs[p + 'attn.c_proj'] = y
        attn_out = F.linear(y, weights[p + 'attn.c_proj'])
        mid = forward_kernels.add_and_norm(blk, attn_out, norm_out=n2_stack[i].view(b, t, 512))
        if i >= 4:
            outputs[p + 'mlp.clean_mid'] = mid
        forward_kernels.mlp_fc_act_rms(n2_stack[i], weights[p + 'mlp.c_fc'], hid_stack[i], act_stack[i], psq_stack[i])
        mlp_out = F.linear(act_stack[i].view(b, t, 2048), weights[p + 'mlp.c_proj'])
        if i < L - 1:
            x, blk, xn_bf16, xn_gate = forward_kernels.add_out_and_mix_norm(
                mid, mlp_out, x0, model.resid_lambdas, model.x0_lambdas, i + 1, str(i + 1) in model.value_embeds,
                xn_out=xn_stack[i + 1].view(b, t, 512))
        else:
            x, fn_f32, fn_bf16 = forward_kernels.add_out_and_norm(mid, mlp_out)
        outputs[p + 'mlp.clean_out'] = x
    rms_stack = cut_mlp.finalize_psq_rms(psq_stack)
    inputs['lm_head'] = fn_f32
    inputs['lm_head_bf16'] = fn_bf16
    outputs['lm_head'] = F.linear(fn_bf16, weights['lm_head'])
    return (inputs, outputs, blocks, q_win, k_win, v_win, qr_win, kr_win, sq_win, st_win, lse_win,
            y_stack, n2_stack, hid_stack, act_stack, rms_stack)


class Capture:
    def __init__(self, model):
        self.model = model
        self.device = next(model.parameters()).device
        self.inputs, self.outputs, self.blocks = {}, {}, {}
        self.weights = None  # (the Linears' bf16 weights, set by Cut.bind_flat_layout)
    def capture(self, x, y, sigma):
        """One forward (capture_forward) whose returns the estimate reads from here. y: the targets."""
        self.y = y
        self.batch, self.length = x.shape
        (self.inputs, self.outputs, self.blocks, self.q_win, self.k_win, self.v_win, self.qr_win, self.kr_win,
         self.sq_win, self.st_win, self.lse_win, self.y_stack, self.n2_stack, self.hid_stack, self.act_stack,
         self.rms_stack) = capture_forward(self.model, x, self.weights, sigma)


class RowGenerators:
    """One estimated row's generators: frame signs, step signs, query seeds and readout classes.
    The Cut is its first row's set; its partner is the second row's."""
    def __init__(self, device, seed, rank):
        self.generator = torch.Generator(device).manual_seed(seed + 17 + 1000 * rank)
        self.sign_generator = torch.Generator(device).manual_seed(seed + 29 + 1000 * rank)
        self.query_generator = torch.Generator(device).manual_seed(seed + 41 + 1000 * rank)
        self.vocab_generator = torch.Generator(device).manual_seed(seed + 53)
    def graph_generators(self):
        return [self.generator, self.sign_generator, self.query_generator, self.vocab_generator]


class Cut(RowGenerators):
    def __init__(self, model, settings, seed, rank, world, publication, r4_frame, share_streams_from=None):
        self.mlp_publication = publication
        self.r4_frame = r4_frame
        self.model, self.s, self.world = model, settings, world
        self.capture = Capture(model)
        self.device = self.capture.device
        self.width = model.config.n_embd
        super().__init__(self.device, seed, rank)
        self.partner = RowGenerators(self.device, seed, rank)
        self.context_length = settings.model.sequence_len
        self.root4_positions = ROOT4_POSITIONS
        if share_streams_from is not None:
            self._side_stream = share_streams_from._side_stream
            self.route_pair_stream = share_streams_from.route_pair_stream
            self._rest_pack_stream = share_streams_from._rest_pack_stream
            self._rot_ready = share_streams_from._rot_ready
            self._context_streams = share_streams_from._context_streams
            self._hub_ready = share_streams_from._hub_ready
            self._dest5_buf = share_streams_from._dest5_buf
        else:
            self._side_stream = torch.cuda.Stream()
            self.route_pair_stream = torch.cuda.Stream()
            self._rest_pack_stream = torch.cuda.Stream()
            self._rot_ready = torch.cuda.Event()
            # the embedding tables' gradient sums, zeroed at the end of every estimate
            self._dest5_buf = torch.zeros((5, model.config.vocab_size, self.width),
                                          device=self.device, dtype=torch.float32)
        self._sources = [self]  # each estimated row's draw source (row 2 draws from the partner's generators)
        # lookups: a drawn bit as its sign, and a drawn readout class slot shifted by this rank
        self._bit_sign = torch.tensor([-1.0, 1.0], device=self.device)
        self._rank_slot = (torch.arange(32, device=self.device) + 4 * rank) & 31
        self._zero_f32 = torch.zeros((), device=self.device, dtype=torch.float32)
        # root 4's sampling offsets for this GPU's two rows: one seeded shift for all ranks, plus (rank, rank + 8) / 16
        u0 = torch.rand(1, dtype=torch.float64, generator=torch.Generator().manual_seed(seed + 23)).item()
        self._r4_offset_init = torch.tensor(
            [(u0 + rank / (2.0 * world)) % 1.0, (u0 + (rank + world) / (2.0 * world)) % 1.0],
            device=self.device, dtype=torch.float64)
        self._r4_offset = self._r4_offset_init.clone()
    def basis_signs(self, row):
        generator = self._sources[row].generator
        return self._bit_sign[torch.randint(0, 2, (self.width,), device=self.device, generator=generator)]
    def draws(self, x, y):
        """The estimate's draws, issued ahead of the graph's wait for the previous update. They read the generators,
        the targets, r4_frame's basis buffers and the counters they advance; no weight or activation. Roots 4 and 6
        take row 0's frame signs, and the other rows draw and discard as many."""
        rows = len(self._sources)
        t = x.numel() // rows
        self._frames_t = torch.stack([self.basis_signs(r) for r in range(rows)])
        tail_draws = [self._rank_slot[torch.randint(32, (self.model.config.vocab_size // 32,),
                                                    device=self.device, generator=self._sources[r].vocab_generator)]
                      for r in range(rows)]
        self._ix = clean_anchor.class_indices(tail_draws, self.model.config.vocab_size, self.device)
        rf = self.r4_frame
        r4_sign = self._bit_sign[torch.randint(0, 2, (rf.p,), device=self.device, generator=self._sources[0].generator)]
        for r in range(1, rows):
            torch.randint(0, 2, (rf.p,), device=self.device, generator=self._sources[r].generator)
        self._r4_frame_bf16 = rf.sample_frame_in_graph(r4_sign)
        self._frame6 = hadamard(self.width, self.device, torch.float32) * self.basis_signs(0)
        for r in range(1, rows):
            torch.randint(0, 2, (self.width,), device=self.device, generator=self._sources[r].generator)
        self._signs = {}  # each root's step signs
        for site, in self.s.joint_root_groups:
            drawn = [torch.randint(0, 2, (t, 1), device=self.device, generator=self._sources[r].sign_generator)
                     for r in range(rows)]
            self._signs[site] = self._bit_sign[torch.cat(drawn)]
        self._r4_offset.add_(0.6180339887498949).remainder_(1.0)
        self._divisor = (y.view(-1, self.context_length) != -1).sum() * self.world
        self._product_scale = (self._divisor.float().reciprocal(), self._zero_f32)
        self._lm_scale = (self._product_scale[0] * (1.0 / 64.0), self._zero_f32)
    def mlp_tables(self):
        """What the replays read of the MLP weights alone (the bf16 copies the MLP all-gather publishes) and of the
        drawn frames. capture_pair_graph issues them behind the MLP publication's event, ahead of the graph's wait
        for the rest of the previous update: nothing here reads an attention weight."""
        names = [f'transformer.h.{i}.mlp.' for i in range(self.model.config.n_layer)]
        w_fc = [self._bf16_weights[p + 'c_fc'] for p in names]
        out_t, *self._cproj_fp8 = mlp_replicas.prepare_cproj_fp8([self._bf16_weights[p + 'c_proj'] for p in names])
        w_out_t = self._w_out_t = [None] * 4 + list(out_t)
        self._packed6 = paired_walsh.packed_weights(w_fc[6], w_fc[7], w_out_t[6], w_out_t[7], self._frame6)
        ft_bf16 = self._r4_frame_bf16.T
        self._proj4 = torch.mm(w_fc[4], ft_bf16, out_dtype=torch.float32)
        self._j4_bf16 = torch.mm(w_out_t[4], ft_bf16)
        self._fc5_norm = root5_replay.normalize_fc5_rows(w_fc[5])
        first = min(group[0] for group in self.s.joint_root_groups)
        self._route_norms = self.mlp_publication.route_norms(first)
    def batched_key_contexts(self, operands, on_window):
        """Each attention window's contexts, on a stream of its own: its layers' hubs and centers (initial_hub) and
        the score variance of the layers whose queries train (query_context). on_window(item) is called as soon as a
        window's context is queued. Returns the windows' (window, layers, raw keys, lse, center)."""
        d, model = self.capture, self.model
        L, h, t = model.config.n_layer, model.config.n_head, d.length
        windows = {}
        for i in range(L):
            windows.setdefault(model.window_sizes[i][0], []).append(i)
        work = []
        self._query_strength = {}
        self._moment_inputs = {}  # (read by batched_key_scores_by_token)
        rows = d.batch
        items = list(windows.items())
        origin = torch.cuda.current_stream()
        if not hasattr(self, '_context_streams'):
            self._context_streams = {window: torch.cuda.Stream() for window, _ in items}
            self._hub_ready = {window: torch.cuda.Event() for window, _ in items}
        for stream in self._context_streams.values():
            stream.wait_stream(origin)
        hub_operands = (*operands, *self._attn_writers_fp8)
        for window, layers in items:
            wi = 1 if (layers[0] % 4 == 3) else 0  # the forward's group: blocks 3 and 7, or the six others
            stream = self._context_streams[window]
            q16, k16, v16, qr16, kr16 = (z[wi].view(-1, t, 64) for z in (d.q_win, d.k_win, d.v_win, d.qr_win, d.kr_win))
            sq, steps, lse = (z[wi].view(-1, t) for z in (d.sq_win, d.st_win, d.lse_win))
            for z in (*hub_operands, d.y_stack, q16, k16, v16, lse):
                z.record_stream(stream)
            with torch.cuda.stream(stream):
                hub, center = initial_hub.window_hubs(*hub_operands, layers, d.y_stack, rows, t)
                self._hub_ready[window].record(stream)
                frozen_heads = sum(i < FROZEN_QK_PREFIX for i in layers) * rows * h
                strength = query_context.variance_from_lse(
                    *(z[frozen_heads:] for z in (q16, k16, v16, hub, lse, center)), window)
                self._moment_inputs[window] = (q16, k16, v16, hub, qr16, sq, steps)
                self._query_strength[window] = strength
                work.append((window, layers, kr16, lse, center))
                on_window(work[-1])
                for z in (hub, center, strength):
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
        for g, (window, layers, _, lse, center) in enumerate(work):
            q16, k16, v16, hub16, q_raw, sq, steps = self._moment_inputs[window]
            frozen_rows = sum(i < FROZEN_QK_PREFIX for i in layers) * rows
            cut = frozen_rows * h
            active_map = maps[g][frozen_rows:]
            query_sampling.sample_query_scores_into(
                q16[cut:], k16[cut:], v16[cut:], hub16[cut:],
                q_raw, sq, cos, sin, lse[cut:], center[cut:], steps, by_row[:, :, :w], seeds,
                self._query_strength[window], active_map, window,
                draw_labels=d.inputs['transformer.wte'],
                depth=(rows, s.depth_query_low, s.depth_query_high, s.depth_query_panel))
    def internals(self):
        d = self.capture
        L = self.model.config.n_layer
        # every layer's weight credits from two batched GEMMs: query and key side by side, then value and writer
        layer_inputs = [d.inputs[f'transformer.h.{i}.attn.c_q'] for i in range(L)]
        writers = (self._writer_credit, [d.inputs[f'transformer.h.{i}.attn.c_proj'] for i in range(L)],
                   self.attention_layout.writers)
        attention_wire.write_attention(self._qkv, self._value_credit, layer_inputs, self._product_scale,
                                       self._packed, self.attention_layout.readers, writers,
                                       frozen_qk_prefix=FROZEN_QK_PREFIX)
        if getattr(self, '_attn_ready', None) is not None:
            self._attn_ready.record()
    def bind_flat_layout(self, optimizer):
        """The gradient wire's layout: the parameters in the update's order (ANVIL's matrices in their storage order,
        then the rest) without the MLP matrices, whose gradients have a wire of their own (chain_gradients). And every
        Linear's bf16 weight by module name: the blocks' matrices as views of the buffers their all-gathers fill,
        lm_head and ve_gate in the bf16 copies the Adam graph writes. Bound before the estimate graph's capture."""
        params = list(self.model.named_parameters())
        anvil = optimizer.optimizers[0]
        anvil_ids = ([id(q) for q in anvil.rank_major_order()])
        rank_of = {pid: k for k, pid in enumerate(anvil_ids)}
        flat_order = sorted(params, key=lambda item: rank_of.get(id(item[1]), len(anvil_ids)))
        last = {id(q) for k in anvil.rank_groups[-1] for q in anvil.batches[k][0]}
        positions = [n for n, (_, q) in enumerate(flat_order) if id(q) in last]
        lo, hi = positions[0], positions[-1] + 1  # the last comm group's parameters
        self._wire_order = flat_order[:lo] + flat_order[hi:]
        self.attention_layout = attention_wire.Layout(self._wire_order)
        self._lm_head_msq = optimizer._lm_head_msq
        self._rest_start = sum(len(s) for s in anvil.rank_stores[:-1])
        attn_recv = anvil.attn_recv_bf16  # (L, 4, D, D) bf16: [c_q, c_k, c_v, c_proj]
        self._reader_bf16_view, self._terminal_writers = attn_recv[:, 2], attn_recv[:, 3]
        self._bf16_weights = self.capture.weights = {**self.mlp_publication.weights, **optimizer._adam_bf16}
        for i in range(self.model.config.n_layer):
            p = f'transformer.h.{i}.attn.'
            self._bf16_weights[p + 'qkv'] = attn_recv[i, :3].view(-1, attn_recv.shape[-1])
            for j, n in enumerate(('c_q', 'c_k', 'c_v', 'c_proj')):
                self._bf16_weights[p + n] = attn_recv[i, j]
    def wide_step(self, x, y, order, optimizer, loss_sum, async_refresh=None):
        """A Cut update from this GPU's two rows: one replay of the two-row estimate graph (capture_pair_graph), which
        packs the gradients averaged over the rows, then the update. Row 2 draws from the partner's generators, set
        to this Cut's states one row's draws on, and this Cut's take theirs after the replay. order is the rows'
        position order for root 4's draw (pair_sampling.transition_orders). loss_sum (a 0-d device tensor)
        receives the sum of the replay's clean token losses. async_refresh=(frame, fresh_q0) rebuilds that root 4
        frame for the next update, from a seeded random start when fresh_q0 and else from its current basis: from the
        weights this replay reads, on _refresh_stream while the replay runs, committed after it."""
        partner = self.partner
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
            self._wide_order.copy_(order)
        # the replay, after the copies: update ANVIL scalars on main before _step_done so _early_stream sees them
        anvil = optimizer.optimizers[0]
        anvil._scalars.copy_(anvil.scalar_schedule[anvil.t])
        if async_refresh is not None:
            rf, fresh_q0 = async_refresh
            rf.prepare_gram(self._bf16_weights)
            self._gram_ready.record(main)
        self._step_done.record()
        with torch.cuda.stream(self._stage_stream):
            self._wide_graph.replay()
        if async_refresh is not None:
            self._refresh_stream.wait_event(self._gram_ready)
            with torch.cuda.stream(self._refresh_stream):
                rf.compute_staged_from_gram(fresh_q0=fresh_q0)
            self._refresh_done.record(self._refresh_stream)
        main.wait_stream(self._stage_stream)
        if async_refresh is not None:
            main.wait_event(self._refresh_done)
            async_refresh[0].commit_staged()
        self._replay_done.record()
        # the update's early part, right after the replay is launched and before the host waits for it (the
        # generators' hand-off reads only their host-side Philox seed and offset)
        self._early = self.early_update(optimizer)
        for mine, theirs in zip(self.graph_generators(), partner.graph_generators()):
            mine.set_state(theirs.get_state())
        self.update(optimizer)
        # on the replay's stream, so after this replay and before the next; the main stream does not wait for it
        with torch.cuda.stream(self._stage_stream):
            torch.sum(self._wide_loss, dim=(0, 1), out=loss_sum)
    def capture_pair_graph(self, x, y, warmup_stream=None):
        """Capture the estimate of two rows (x, y: (2, T)) as one graph, row 2 drawing its frames and signs
        from the partner's generators. Measures each generator's draws per row and restores the generators, root 4's
        block cursor and its offsets."""
        partner = self.partner
        self._wide_x, self._wide_y = x.clone(), y.clone()
        self._wide_order = pair_sampling.transition_orders(x.unsqueeze(0), y.unsqueeze(0))[0]
        generators = self.graph_generators() + partner.graph_generators()
        states = [g.get_state() for g in generators]
        default_state = torch.cuda.get_rng_state()
        def restore_rng():
            for generator, state in zip(generators, states):
                generator.set_state(state)
            torch.cuda.set_rng_state(default_state)
            self.r4_frame.reset_cursor()
            self._r4_offset.copy_(self._r4_offset_init)
        self._sources = [self, partner]
        try:
            side = warmup_stream if warmup_stream is not None else torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(3):
                    self.draws(self._wide_x, self._wide_y)
                    self.mlp_tables()
                    self.estimate(self._wide_x, self._wide_y)
            torch.cuda.current_stream().wait_stream(side)
            torch.cuda.synchronize()
            restore_rng()
            graph = torch.cuda.CUDAGraph()
            for generator in generators:
                graph.register_generator_state(generator)
            torch._C._cuda_clearCublasWorkspaces()
            self._step_done = torch.cuda.Event(external=True)  # the graph waits for its last record after its draws
            self._step_done.record()
            self._early_ready = torch.cuda.Event(external=True)  # recorded inside the graph
            self._early_ready.record()
            self._attn_ready = torch.cuda.Event(external=True)  # recorded inside the graph
            self._attn_ready.record()
            self._rest_ready = torch.cuda.Event(external=True)  # recorded inside the graph
            self._rest_ready.record()
            with torch.cuda.graph(graph):
                self.draws(self._wide_x, self._wide_y)
                torch.cuda.current_stream().wait_event(self.mlp_publication.published)
                self.mlp_tables()
                torch.cuda.current_stream().wait_event(self._step_done)
                self.estimate(self._wide_x, self._wide_y)
        finally:
            self._sources = [self]
        self._wide_graph, self._wide_loss = graph, self.capture.clean_loss
        restore_rng()
        before = [g.get_offset() for g in generators]
        graph.replay()
        torch.cuda.synchronize()
        steps = [g.get_offset() - b for g, b in zip(generators, before)]
        half = len(steps) // 2
        if steps[:half] != steps[half:]:
            raise ValueError(f'the pair graph draws unevenly per row: {steps}')
        self._row_offsets = steps[:half]
        restore_rng()
    def early_update(self, optimizer):
        """Start the update's collectives while the estimate graph still runs, each on a stream of its own behind the
        event the graph records when that part of the gradient wire is complete: the MLP chain (_early_ready), the
        other parameters' all-reduce (_rest_ready) and the attention all-to-all (_attn_ready). Returns the MLP
        stream."""
        anvil = optimizer.optimizers[0]
        wire = self._packed
        stream = self._early_stream = getattr(self, '_early_stream', None) or torch.cuda.Stream()
        stream.wait_event(self._early_ready)
        if getattr(self, '_means_done', None) is not None:  # (the averages read the weights this writes)
            stream.wait_event(self._means_done)
        with torch.cuda.stream(stream):
            anvil.early_mlp_chain(self._early_wire)
        rest_stream = self._rest_stream = getattr(self, '_rest_stream', None) or torch.cuda.Stream()
        rest_stream.wait_event(self._rest_ready)
        with torch.cuda.stream(rest_stream):
            anvil.rest_work = torch.distributed.all_reduce(
                wire[self._rest_start:], group=cut_group('rest'), async_op=True)
        attn_stream = self._attn_stream = getattr(self, '_attn_stream', None) or torch.cuda.Stream()
        attn_stream.wait_event(self._attn_ready)
        with torch.cuda.stream(attn_stream):
            anvil.attn_rs_work = torch.distributed.all_to_all_single(
                anvil.rank_receives[0], wire[:self._rest_start].view_as(anvil.rank_receives[0]),
                group=cut_group(0), async_op=True)
        return stream
    def update(self, optimizer):
        early, self._early = self._early, None
        if getattr(self, '_means_done', None) is not None:  # the averages read the weights this step writes
            torch.cuda.current_stream().wait_event(self._means_done)
            self._means_done = None
        anvil = optimizer.optimizers[0]
        wire = self._packed  # the bf16 gradient wire

        def finish_rest():  # between ANVIL's and the other optimizers' steps
            anvil.rest_work.wait()
            anvil.rest_work = None
            optimizer.optimizers[1]._captured_update.current_wire = wire
        optimizer.step(between=finish_rest)
        torch.cuda.current_stream().wait_stream(early)
        for work in anvil.gather_works:
            work.wait()
        anvil.gather_works = []
    def fused_descending_key_values(self, chain, g_top, x0, outs, after_extra):
        """The attention credits below the chain: the query moments on a side stream per window, the key credits with
        the raw value credits, the value gates' input credits and the descending value chain batched, and the terminal
        value credits after it, stored into self._qkv and self._value_credit. Returns the path scalars."""
        d, s, model = self.capture, self.s, self.model
        L, h, t = model.config.n_layer, model.config.n_head, d.length
        main, side = torch.cuda.current_stream(), self._side_stream
        # every layer's query and key credits by token, side by side (the value credits have their own buffer)
        rows = d.batch  # (several rows: (layer, row) pairs in place of layers, row-major within a layer)
        stored_width = 2 * self.width
        qkv = torch.empty((L, rows * t, stored_width), device=self.device, dtype=torch.bfloat16)
        maps = []
        query_seeds = None
        def launch_window(item):  # a window's query moments on the side stream as soon as its context is queued
            nonlocal query_seeds
            window, layers, *_ = item
            mapping = self.layer_map([i * rows + r for i in layers for r in range(rows)])
            maps.append(mapping)
            side.wait_stream(torch.cuda.current_stream())
            mapping.record_stream(main)
            for z in (qkv, mapping, *item[2:], *self._moment_inputs[window], self._query_strength[window]):
                z.record_stream(side)
            with torch.cuda.stream(side):
                if query_seeds is None:
                    query_sampling.clear_queries(qkv, FROZEN_QK_PREFIX)
                    contexts_per_row = rows // len(self._sources)
                    query_seeds = torch.stack([
                        torch.randint(0, 2**31 - 1, (L, contexts_per_row), dtype=torch.int32, device=self.device,
                                      generator=owner.query_generator)
                        for owner in self._sources], 1).flatten()
                self.batched_key_scores_by_token([item], qkv, [mapping], query_seeds)
        work = self.batched_key_contexts(chain['operands'], launch_window)
        key_scan = receiver_tiles.key_values_into
        gate_args = gate_head_dot.arguments(d)
        self._gate_dots = gate_args[1]
        packed = torch.empty((L * rows, t, self.width), device=self.device, dtype=torch.bfloat16)
        key_options = dict(gate_args=gate_args, packed=packed, batch_rows=rows)
        cos, sin = self.rope_tables(t)
        for g, (window, layers, k_raw, lse, center) in enumerate(work):
            main.wait_event(self._hub_ready[window])
            q16, k16, v16, hub16, *_ = self._moment_inputs[window]
            key_out = qkv.view(L * rows, t, stored_width)[:, :, self.width:2 * self.width]
            frozen_rows = sum(i < FROZEN_QK_PREFIX for i in layers) * rows
            cut = frozen_rows * h
            if frozen_rows:
                frozen_attention.raw_values(q16[:cut], k16[:cut], lse[:cut], hub16[:cut], window, h,
                                            out=packed[:frozen_rows])
                key_scan(
                    q16[cut:], k16[cut:], k_raw, lse[cut:], v16[cut:], hub16[cut:], center[cut:], cos, sin,
                    window, s.key_sigma, h, key_out, maps[g][frozen_rows:], **key_options)
            else:
                key_scan(q16, k16, k_raw, lse, v16, hub16, center, cos, sin,
                         window, s.key_sigma, h, key_out, maps[g], **key_options)
        ve_layers = [i for i in range(L) if has_ve(i, L)]
        gates = dict(zip(ve_layers, coordinate_gate.gate_inputs_direct(
            [d.blocks[i] for i in ve_layers],
            [model.transformer.h[i].attn.ve_gate.weight for i in ve_layers], s.gate_path_sigma, dots=self._gate_dots)))
        c_vs = torch.bmm(packed.view(L, rows * t, self.width), self._reader_bf16_view).unbind(0)
        args = ([gates.get(i) for i in range(L)], [d.blocks[i] for i in range(L)], c_vs,
                model.resid_lambdas.float(), x0, outs)
        prepared, path = scan_operands.run(*args, (chain[4], chain[5], chain[6]), g_top)
        after_extra(prepared)
        projected = torch.bmm(prepared[0][:L - 1], self._terminal_writers[:L - 1])
        all_sources = projected.view((L - 1) * rows, t, self.width)
        w = self.width
        ids = d.inputs['transformer.wte']
        ve_gates = [d.outputs[f'transformer.h.{i}.attn.ve_gate'] for i in ve_layers]
        lexical = (torch.stack(ve_gates), ids, self._dest5_buf[:4])
        self._ve_gate_outs = ve_gates
        value_source = torch.empty((L * rows, t, w), device=self.device, dtype=torch.bfloat16)
        for g, (window, layers, k_raw, lse, center) in enumerate(work):
            last = layers[-1] == L - 1  # block 7's source is its hub: token_value.reuse_terminal_layer
            keep = (len(layers) - last) * rows
            q16, k16 = self._moment_inputs[window][:2]
            token_value.transport(q16[:keep * h], k16[:keep * h], lse[:keep * h],
                                  all_sources, window, value_source, maps[g][:keep], lexical=lexical)
            if last:
                token_value.reuse_terminal_layer(packed[(L - 1) * rows:], value_source[(L - 1) * rows:],
                                                 lexical, table=(L - 1) // 2)
        self._value_credit = value_source.reshape(L, rows * t, w)
        self._qkv = qkv
        main.wait_stream(side)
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
    def probe_moments(self, x, y):
        cap = self.capture
        clean_loss, head, derivative, self._head_moments, self._target_clean = clean_anchor.readout(
            x, y, self._bf16_weights['lm_head'], self._frames_t, self._ix, self._lm_head_msq, EPS,
            cap.outputs['lm_head'].reshape(-1, self.model.config.vocab_size))
        return clean_loss.view(cap.y.shape), head.view(*cap.y.shape, -1), derivative
    def chain_credits(self, e, mids, outs, late_routes, r5_routes, prepare_from, y, g_top):
        """The roots' credits, top down. Root 6 on every position (terminal_panels.root_stats). Root 5 on every position,
        with root 6's credit carried down as its control (root5_replay). Root 4 on the positions pair_sampling draws,
        with root 5's credit carried down as its control. What needs nothing of the kernel that is running is
        prepared on route_pair_stream meanwhile. Returns the credits by block (0 to 4: root 4's, 5 and 6: their
        roots', 7: the readout's g_top), the embedding's credit ('emb') and root_carry's E4M3 copies of the credits
        ('operands')."""
        model, s = self.model, self.s
        L = model.config.n_layer
        weight = model.lm_head.weight.float()
        names = [f'transformer.h.{i}.mlp.' for i in range(L)]
        w_fc = [self._bf16_weights[p + 'c_fc'] for p in names]
        w_out_t, signs, r4_frame_bf16 = self._w_out_t, self._signs, self._r4_frame_bf16  # (Cut.mlp_tables, Cut.draws)
        lam_r, lam_0 = model.resid_lambdas.float(), model.x0_lambdas.float()
        xL = outs[-1]
        d = self.capture
        normalized = self.capture.inputs['lm_head']
        moments = self._head_moments
        base, target_w, meta6 = replay_anchor.indexed_tokens(xL, normalized, weight, y, self._target_clean, moments[0], moments[1])
        n = e.shape[0]
        rows = len(self._sources)  # physical rows own the probes for both of their halves
        t = n // rows
        step4, step6 = replay_anchor.signed_root_steps(
            mids[4], mids[6], signs[4], signs[6],
            s.chain_sigma * self.width ** -0.5, s.chain_sigma * 1e-6)
        groups = s.joint_root_groups
        replay_layers = lambda group: tuple(b for b in range(group[0] + 1, L) if b in s.query_replay_long_layers)
        active_query_layers = tuple(sorted({b for group in groups for b in replay_layers(group)}))
        main = torch.cuda.current_stream()
        route_stream = self.route_pair_stream
        main.wait_stream(route_stream)
        for tensor in (*late_routes, *r5_routes):
            tensor.record_stream(main)
        routes = [(None, None)] * prepare_from + list(zip(late_routes[0].unbind(0), late_routes[1].unbind(0)))

        # On route_stream while root 6 runs: root 5's inputs, root 4's sampling factor and attn.c_proj's E4M3 copies.
        route_stream.wait_stream(main)
        r5_inputs = (signs[5], mids[5], mids[6], mids[7], xL, target_w, moments[2], moments[3])
        forward5 = (d.q_win[0][4], d.k_win[0][4], d.v_win[0][4], d.lse_win[0][4], d.sq_win[0][3], d.y_stack[5])
        for z in (*r5_inputs, *forward5, self._terminal_writers):
            z.record_stream(route_stream)
        with torch.cuda.stream(route_stream):
            r5_pre = root5_replay.pack_inputs(*r5_inputs, chain_sigma=s.chain_sigma)
            r4_f5_factor = query_context.root4_fwd_disp_factor(*forward5, rows)
            self._attn_writers_fp8 = initial_hub.prepare_writers_fp8(self._terminal_writers)
            for z in (*r5_pre, r4_f5_factor, *self._attn_writers_fp8):
                z.record_stream(main)

        loss_change = terminal_panels.root_stats(
            step6, self._frame6, self._packed6[0], mids[6], w_out_t[6], routes[6][0], routes[6][1],
            lam_r[7], mids[7], w_fc[7], w_out_t[7], routes[7][0], routes[7][1],
            xL, target_w, moments[2], moments[3], moments[4], meta6, self._packed6)
        main.wait_stream(route_stream)
        credit6 = root5_replay.root6_credits_and_control(loss_change, step6, g_top, lam_r, self._frame6, r5_pre[0])
        # Root 4's attention inputs that do not depend on its positions, on route_stream while root 5 runs.
        route_stream.wait_stream(main)
        for z in (d.k_win[0][4], d.v_win[0][4], d.blocks[5], d.q_win[0][4], d.sq_win[0][3], d.y_stack[5],
                  w_out_t[4], r4_frame_bf16,
                  self._bf16_weights['transformer.h.5.attn.c_q'],
                  self._bf16_weights['transformer.h.5.attn.c_proj']):
            z.record_stream(route_stream)
        with torch.cuda.stream(route_stream):
            raw_own = self.own_query_inputs(active_query_layers, rows)
            shared_product, query_frame = query_bank.project_weights(w_out_t[4], r4_frame_bf16, raw_own[1][5])
            val_table = bin_attention.value_table(raw_own[3][5], raw_own[4][5])
        credit5, control_all, sizes_all = root5_replay.replay_root5(
            *r5_pre, *self._fc5_norm, w_out_t[5], w_fc[6], w_out_t[6], w_fc[7], w_out_t[7],
            r5_routes[0][0], routes[6][0], routes[7][0],
            r5_routes[1][0], routes[6][1], routes[7][1],
            lam_r[5], lam_r[6], lam_r[7], moments[4], meta6, credit6, r4_f5_factor, rows)
        # Root 4, both rows' positions as one batch.
        inside_rows, boost_all, take_all = pair_sampling.plan_positions(
            sizes_all, self._r4_offset, self.root4_positions, s.chain_pps_floor, self._wide_order)
        main.wait_stream(route_stream)
        for z in (raw_own[2][5], raw_own[3][5], raw_own[4][5], shared_product, query_frame, val_table):
            z.record_stream(main)
        route_stream.wait_stream(main)
        preload, radii, magnitudes, k = self._deferred_inputs
        for z in (mids[4], mids[5], mids[6], mids[7], xL, routes[6][0], routes[6][1], routes[7][0], routes[7][1],
                  step4, base, target_w, y, *moments, control_all,
                  preload, radii, magnitudes, inside_rows, raw_own[0][5], take_all, r4_frame_bf16):
            z.record_stream(route_stream)
        # On route_stream while block 5's attention replay is prepared: what needs only the drawn rows and the frame.
        with torch.cuda.stream(route_stream):
            (picked_mids, picked_xL, picked_routes, picked_clean, steps,
             picked_base, picked_target, picked_y, picked_moments,
             control_sel) = selected_payload.selected_payload(
                mids, xL, routes, step4, base, target_w, y, moments, control_all,
                take_all, 0, n, 4)
            paired_routes = route_prepare.prepare_routes(preload, radii, magnitudes, k, scale=s.chain_sigma,
                row_ids=inside_rows[0], partner_ids=inside_rows[1], row_length=t)
            r4_xh4 = torch.mm(picked_mids[4].to(torch.bfloat16), r4_frame_bf16.T, out_dtype=torch.float32)
            r4_inv0, r4_inv = replay_anchor.root_norm_inverses_frame(picked_mids[4], steps, r4_xh4)
            r4_xh5 = torch.mm(raw_own[0][5].index_select(0, take_all).to(torch.bfloat16),
                              r4_frame_bf16.T, out_dtype=torch.float32)
            r4_parts = visit_chain.split_parts(
                picked_mids[6], picked_mids[7], picked_xL, picked_target,
                picked_moments[2], picked_moments[3])
            r4_ctrl_h = torch.mm(control_sel.to(torch.bfloat16), r4_frame_bf16.T, out_dtype=torch.float32)
        mine = query_bank.prepare_selected(
            raw_own, inside_rows, take_all, inside_rows.reshape(-1), s.query_keys,
            shared_product, query_frame, self.context_length, precomputed_table=val_table)
        main.wait_stream(route_stream)
        for tensor in (*(z for z in picked_mids if z is not None), picked_xL,
                       *(z for z in picked_routes if z is not None), *(z for z in picked_clean if z is not None),
                       steps, picked_base, picked_target, picked_y, *picked_moments, control_sel,
                       *paired_routes, r4_xh4, r4_inv0, r4_inv, r4_xh5, *r4_parts, r4_ctrl_h):
            tensor.record_stream(main)
        picked_routes[4:6] = paired_routes[0].unbind(0)
        picked_clean[4:6] = paired_routes[1].unbind(0)
        table, correction, gathered = mine[3][5]
        route_stream.wait_stream(main)
        for z in (mine[2][5], mine[6][2], mine[5][0], mine[5][1], mine[0]):
            z.record_stream(route_stream)
        with torch.cuda.stream(route_stream):  # (the strong keys are rotated while block 4's visit runs)
            r4_kr, r4_rk, r4_sq = query_factored_gluon.rotate_keys(
                mine[2][5], mine[6][2], mine[5][0], mine[5][1], mine[0])
            self._rot_ready.record(route_stream)
        change, q_inv0, q_inv = visit_gluon_root.fused_root_visit_change(
            steps, self._proj4, self._j4_bf16, w_out_t[4],
            picked_routes[4], picked_clean[4], r4_inv0, r4_inv, lam_r[5], mine[1][5], r4_xh5)
        main.wait_event(self._rot_ready)
        for z in (r4_kr, r4_rk, r4_sq):
            z.record_stream(main)
        add_weights = query_factored_gluon.fused_query_replay_factored_rot(
            change, steps, lam_r[5], mine[6][0], mine[6][1], r4_kr, r4_rk, r4_sq,
            q_inv0, q_inv, mine[4][5], picked_routes[4])
        terminal_stats = visit_chain3.fused_resp_visit_readout_fast(
            change, r4_frame_bf16, w_out_t[4], picked_routes[4], steps, lam_r[5],
            picked_mids[5], w_fc[5], w_out_t[5], picked_routes[5], picked_clean[5], lam_r[6],
            add_weights, table, w_fc[6], w_out_t[6], picked_routes[6], picked_clean[6], lam_r[7],
            w_fc[7], w_out_t[7], picked_routes[7], picked_clean[7], picked_moments[4],
            *r4_parts, gathered, correction)
        replay_anchor.loss_and_credits_frame(
            terminal_stats, picked_base, picked_y, picked_moments[0], picked_moments[1],
            steps, control_sel, r4_frame_bf16, boost_all, out=control_all, dst_idx=take_all,
            ctrl_h=r4_ctrl_h)
        roots = [control_all] * 5 + [credit5, credit6, g_top]
        out = dict(enumerate(roots))
        embedding, operands = root_carry.embed(roots, lam_r, lam_0, e, s.chain_sigma)
        out['operands'] = operands
        out['emb'] = embedding
        return out
    def own_query_inputs(self, active_layers, rows):
        d, model = self.capture, self.model
        length, heads = self.s.chain_tokens, model.config.n_head
        cos, sin = self.rope_tables(d.length, repeat=length // d.length)
        inputs, w_q, keys, values, w_proj_t, windows = [], [], [], [], [], []
        for i, block in enumerate(model.transformer.h):
            if i not in active_layers:
                inputs.append(None), w_q.append(None), keys.append(None), values.append(None)
                w_proj_t.append(None), windows.append(model.window_sizes[i][0])
                continue
            prefix = f'transformer.h.{i}.attn.'
            wi = 1 if (i % 4 == 3) else 0
            slot = (i // 4) if wi == 1 else (i - i // 4)
            # each row's contexts joined, head-major (views when a row is one context)
            k, v = (z[wi][slot].view(rows, -1, heads, d.length, 64).transpose(1, 2).reshape(rows, heads, length, 64)
                    for z in (d.k_win, d.v_win))
            inputs.append(d.blocks[i].reshape(rows * length, -1))
            w_q.append(self._bf16_weights[prefix + 'c_q'])
            keys.append(k)
            values.append(v)
            w_proj_t.append(self._bf16_weights[prefix + 'c_proj'].T.contiguous())
            windows.append(model.window_sizes[i][0])
        return (inputs, w_q, keys, values, w_proj_t, cos, sin, windows, d.q_win[0][4], d.sq_win[0][3], d.length, d.y_stack[5])
    def estimate(self, x, y):
        d, model = self.capture, self.model
        x, y = x.view(-1, self.context_length), y.view(-1, self.context_length)
        d.capture(x, y, self.s.query_moment_sigma)
        L = model.config.n_layer
        yf = y.flatten()
        self._packed = self.attention_layout.allocate(x)  # the bf16 wire is packed here, inside the estimate graph
        e = d.outputs['transformer.wte'].flatten(0, 1)
        x0 = d.outputs['x0'].flatten(0, 1)
        first = min(group[0] for group in self.s.joint_root_groups)
        mids = [None if i < 4 else d.outputs[f'transformer.h.{i}.mlp.clean_mid'].flatten(0, 1) for i in range(L)]
        outs = [d.outputs[f'transformer.h.{i}.mlp.clean_out'].flatten(0, 1) for i in range(L)]
        radius, out_norm = self._route_norms
        count = self.s.route_k_late  # routes per token in a scored block, an approximate top K (root 5 uses 16)
        prepare_from = 6
        self._deferred_inputs = (d.hid_stack[first:prepare_from], radius[:prepare_from - first],
                                 out_norm[:prepare_from - first], count)
        offset = prepare_from - first
        main = torch.cuda.current_stream()
        rstream = self.route_pair_stream
        rstream.wait_stream(main)
        for z in (d.hid_stack, radius, out_norm):
            z.record_stream(rstream)
        with torch.cuda.stream(rstream):
            late_routes = route_prepare.prepare_routes(d.hid_stack[prepare_from:], radius[offset:],
                                                       out_norm[offset:], count, scale=self.s.chain_sigma)
            r5_routes = route_prepare.prepare_routes(d.hid_stack[5:6], radius[1:2],
                                                     out_norm[1:2], 16, scale=self.s.chain_sigma)
        d.clean_loss, head, g_top = self.probe_moments(outs[-1], yf)
        d.outputs.pop('lm_head')
        self.attention_layout.write_lm_head(head, d.inputs['lm_head_bf16'], self._packed, self._lm_scale)
        chain = self.chain_credits(e, mids, outs, late_routes, r5_routes, prepare_from, yf, g_top)
        self.chain_gradients(chain, g_top, x0, outs)
    def chain_gradients(self, chain, g_top, x0, outs):
        """The estimate's weight gradients from the chain's block credits (packed directly into the bf16 wire)."""
        d, model = self.capture, self.model
        lam_r = model.resid_lambdas.float()

        def mlp_first(prepared):  # inside the descending pass, ahead of the terminal value credits
            attn_proj, mlp_proj46 = prepared  # (blocks 0 to 3 and 7's MLP writers take attn_proj's: scan_operands)
            fc = cut_mlp.hidden_credits_rms(
                d.hid_stack, *chain['operands'], lam_r, *self._cproj_fp8, d.rms_stack, self.s.fc_sigma)
            mlp_writers = (*attn_proj[:4].unbind(0), *mlp_proj46.unbind(0), attn_proj[7])
            self._early_wire = attention_wire.full_mlp_products(
                mlp_writers, d.act_stack, fc, d.n2_stack, self._product_scale)
            self._writer_credit = attn_proj
            if hasattr(self, '_early_ready'):
                self._early_ready.record()
        scalars = self.fused_descending_key_values(chain, g_top, x0, outs, mlp_first)
        ve_x = [d.inputs[f'transformer.h.{i}.attn.ve_gate'] for i in attention_wire.VE_LAYERS]
        main, rest_pack = torch.cuda.current_stream(), self._rest_pack_stream
        rest_pack.wait_stream(main)
        for z in (d.inputs['transformer.wte'], chain['emb'], self._dest5_buf,
                  *self._ve_gate_outs, *ve_x, self._gate_dots, scalars[0], scalars[1], self._divisor, self._packed):
            z.record_stream(rest_pack)
        with torch.cuda.stream(rest_pack):
            self.attention_layout.pack_rest(
                d.inputs['transformer.wte'], chain['emb'], self._dest5_buf,
                self._ve_gate_outs, ve_x, self._gate_dots, scalars[0], scalars[1], self._divisor, self._packed)
            if getattr(self, '_rest_ready', None) is not None:
                self._rest_ready.record()
            self._dest5_buf.zero_()
        self.internals()
        main.wait_stream(rest_pack)


# BatchedAnvil's momentum schedule, scaled to its own length: (updates, warm-up, cool-down, the update from which the
# fast and slow momenta are blended).
RUN = (1194, 240, 50, 514)


HEAD_POLAR = ('q', 'k')  # the Cut ANVIL's polar per head for c_q and c_k: each head's c_q and c_k rows orthogonalized
# together (their own ANVIL batch, interleaving q and k per block)
LANE_BETA = 0.9  # ANVIL's lane energy EMA decay (NorMuon's beta2: 0.95)


def rotary_key_gain(head_dim, window):
    """Per rotary pair of a key head, spread(2048) / spread(1024), where spread(n) is sqrt(1 - |mean phase|^2) of the
    pair over the causal lags of an n-token context within window. polar_kernels.run_qk_anvil applies it to the key
    matrices' updates while the Cut's contexts are 1,024 tokens."""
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


def warm_cut_update(anvil, wire):
    """First uses of the Cut update's collectives before the timer, on zeroed scratch of the same sizes and dtypes."""
    publication = anvil.mlp_publication
    for g in reversed(range(len(anvil.rank_groups))):
        inbox, store, chunk = anvil.rank_receives[g], anvil.rank_stores[g], anvil.rank_chunks[g]
        dist.all_to_all_single(torch.zeros_like(inbox), torch.zeros_like(inbox), group=cut_group(g))
        dist.all_gather_into_tensor(torch.zeros_like(store), torch.zeros_like(store[:chunk]), group=cut_group(g))
    dist.all_gather_into_tensor(torch.zeros_like(anvil.attn_recv_bf16.view(-1)),
                                torch.zeros_like(anvil.attn_send_bf16), group=cut_group(0))
    dist.all_gather_into_tensor(torch.zeros_like(publication.received.view(-1)),
                                torch.zeros_like(publication.send), group=cut_group(publication.group_index))
    rest = torch.zeros_like(wire[sum(len(store) for store in anvil.rank_stores[:-1]):])
    dist.all_reduce(rest, group=cut_group('rest'))
    torch.cuda.synchronize()


PREFETCH_PRIORITY = -1  # the staging stream's priority (high: its kernels take free SMs first)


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
            factor = final + (1 - final) * (min(1.0, left / warmdown) ** 1.75)
            rows.append([beta, fast_beta, .98, weight, LANE_BETA,
                group['lr'] * factor, group['weight_decay'] * decay_factors[t]])
        self.scalar_schedule = torch.tensor(rows, dtype=torch.float32, device=device)
        by_shape = {}
        for p in group['params']:
            by_shape.setdefault((tuple(p.shape), self.head_ids.get(id(p), 1)), []).append(p)
        self.batches, self.batch_heads = [], []
        for (shape, heads), params in by_shape.items():
            self.batch_heads.append(heads)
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
            state['row_var'] = torch.zeros(per, shape[0], device=device)  # (polar_kernels: the rows' clip statistic)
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
        # the attention matrices' bf16 publication: this rank's send buffer and the all-gather's output
        width = self.batches[0][0][0].shape[0]
        self.attn_send_bf16 = torch.empty(self.rank_chunks[0], device=device, dtype=torch.bfloat16)
        self.attn_send_views = self.attn_send_bf16.view(2, 2, width, width)
        self.attn_recv_bf16 = torch.empty((dist.get_world_size(), 4, width, width), device=device, dtype=torch.bfloat16)

    def initialize_attn_publication(self, async_op=False):
        self.attn_send_bf16.copy_(self.rank_stores[0].view(dist.get_world_size(), -1)[dist.get_rank()])
        return dist.all_gather_into_tensor(self.attn_recv_bf16.view(-1), self.attn_send_bf16,
                                           group=cut_group(0), async_op=async_op)

    def store_rank_major(self):
        """Two communicator groups, the attention matrices [c_q, c_k, c_v, c_proj] and the MLP matrices [c_fc, c_proj].
        Each group's weights move into one buffer in which rank r's chunk holds block r's matrices, and every
        parameter becomes a view of its slot."""
        world = dist.get_world_size()
        units = self.shard_units()
        self.rank_groups = [tuple(k for u in units[:-1] for k in u), units[-1]]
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
        start = self.rank_offsets[k]
        return buffers[g][:, start:start + per * params[0].numel()].view(world, per, *params[0].shape)

    def polar_partners(self):
        """Groups of batch indices whose polar inputs (tall shapes transposed) share a non-square shape: each group's
        polar runs as one."""
        groups = {}
        for k, (params, *_) in enumerate(self.batches):
            rows, cols = params[0].shape
            if rows != cols and self.batch_heads[k] == 1:
                groups.setdefault((min(rows, cols), max(rows, cols)), []).append(k)
        return [ks for ks in groups.values() if len(ks) > 1]

    def shard_units(self):
        """The sharded step's units in step order: each polar-partner group at its last batch, the others alone."""
        merged = {k: ks for ks in self.polar_partners() for k in ks}
        return [tuple(merged.get(k, (k,))) for k in range(len(self.batches)) if k not in merged or k == merged[k][-1]]

    def run_attn_ops(self):
        """This rank's attention update: ANVIL on its block's c_v and c_proj on _vo_stream, in the metrics _vo_precond
        holds, and, unless its queries and keys are frozen, on its c_q and c_k on the current stream."""
        k0, k1 = self.rank_groups[0]  # the batch of c_q and c_k, and the batch of c_v and c_proj
        rank, per = dist.get_rank(), len(self.batches[k0][0]) // dist.get_world_size()
        sl = slice(rank * per, (rank + 1) * per)  # this rank's two matrices in either batch
        st0, st1 = self.batches[k0][1], self.batches[k1][1]
        r1_v, r1_o = self.batches[k1][2]
        cur = torch.cuda.current_stream()
        self._vo_stream.wait_stream(cur)
        with torch.cuda.stream(self._vo_stream):
            polar_kernels.run_vo_anvil(
                self.shard_grads[k1], self.shard_view(k1), self.attn_send_views[k1],
                st1['fast'][sl], st1['slow'][sl], st1['row_var'], st1['agree_ema'], self._vo_precond,
                self._scalars, r1_v, r1_o, self.polar_margin)
        if not any(id(p) in self.frozen_ids for p in self.batches[k0][0][sl]):
            polar_kernels.run_qk_anvil(
                self.shard_grads[k0], self.shard_view(k0), self.attn_send_views[k0],
                st0['fast'][sl], st0['slow'][sl], st0['row_var'], st0['agree_ema'], st0['col_energy'],
                self.qk_step_ratio, self.rotary_gain, self._scalars, self.polar_margin)
        cur.wait_stream(self._vo_stream)

    def run_mlp_ops(self):
        """This rank's MLP update: ANVIL on its block's c_fc and c_proj together, writing the new weights, the bf16
        copies the all-gather sends and the routes' norms."""
        k0, k1 = self.rank_groups[1]  # the batches of c_fc and of mlp.c_proj
        rank, per = dist.get_rank(), len(self.batches[k0][0]) // dist.get_world_size()
        sl = slice(rank * per, (rank + 1) * per)  # this rank's matrix in either batch
        (_, st0, (r0,)), (_, st1, (r1,)) = self.batches[k0], self.batches[k1]
        pub = self.mlp_publication
        polar_kernels.run_mlp_anvil(
            self.shard_grads[k0], self.shard_grads[k1],
            self.shard_view(k0), self.shard_view(k1), pub.send_views[0], pub.send_views[1],
            st0['fast'][sl], st1['fast'][sl], st0['slow'][sl], st1['slow'][sl],
            st0['row_var'], st1['row_var'], st0['agree_ema'], st1['agree_ema'], st0['gauge_alpha'],
            st0['energy'][sl], st1['energy'][sl], pub.send_norms,
            self._scalars, r0, r1, self.polar_margin)

    @torch.no_grad()
    def capture_shard_graphs(self):
        """Capture this rank's attention and MLP updates as two CUDA graphs that read the all-to-alls' inbox
        buffers (zeros here). First c_v's and attn.c_proj's metrics are computed once from the seed-0 weights, which
        compiles those kernels, and set back to the identity. The ANVIL state, the weights and the bf16 send buffers
        are restored after the captures."""
        self.receive_rank_major()
        saved = [{key: x.clone() for key, x in state.items()} for _, state, *_ in self.batches]
        saved_stores = [s.clone() for s in self.rank_stores]
        saved_attn_send = self.attn_send_bf16.clone()
        saved_mlp_send = self.mlp_publication.send.clone()
        self._scalars = self.scalar_schedule[0].clone()
        self.shard_grads = self.shard_buffers
        self._vo_k, self._fc_k = self.rank_groups[0][1], self.rank_groups[1][0]  # the batches of (c_v, c_proj), of c_fc
        self._vo_stream = torch.cuda.Stream()
        self._mlp_step_done = torch.cuda.Event()
        main, side = torch.cuda.current_stream(), torch.cuda.Stream()
        dev = self.rank_stores[0].device
        eye512 = torch.eye(512, device=dev, dtype=torch.float16).unsqueeze(0).expand(4, 512, 512).contiguous()
        self._vo_precond = eye512.clone()  # the metrics [I, P_V, P_O, P_fc] of polar_kernels.run_vo_anvil
        polar_kernels.warm_scratch(dev)
        enabled = torch.are_deterministic_algorithms_enabled()
        warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
        try:  # as Optimizers.step runs it (deterministic algorithms change the compiled kernels)
            torch.use_deterministic_algorithms(True)
            side.wait_stream(main)
            with torch.cuda.stream(side):
                polar_kernels.refresh_vo_metrics(self.shard_view(self._vo_k), self.shard_view(self._fc_k), self._vo_precond[1:])
                self._vo_precond.copy_(eye512)
                for _ in range(2):
                    self.run_attn_ops()
                    self.run_mlp_ops()
            main.wait_stream(side)
            torch.cuda.synchronize()
            self._attn_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._attn_graph):
                self.run_attn_ops()
            self._mlp_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._mlp_graph):
                self.run_mlp_ops()
        finally:
            torch.use_deterministic_algorithms(enabled, warn_only=warn_only)
        for (_, state, *_), copy in zip(self.batches, saved):
            for key, x in state.items():
                x.copy_(copy[key])
        for dst, src in zip(self.rank_stores, saved_stores):
            dst.copy_(src)
        self.attn_send_bf16.copy_(saved_attn_send)
        self.mlp_publication.send.copy_(saved_mlp_send)
        self.shard_grads = None
        torch.cuda.synchronize()

    @torch.no_grad()
    def early_mlp_chain(self, wire):
        """The MLP matrices' all-to-all, update graph and bf16 all-gather (Cut.early_update runs it on
        _early_stream)."""
        g = len(self.rank_groups) - 1
        torch.distributed.all_to_all_single(
            self.rank_receives[g], wire.view_as(self.rank_receives[g]), group=cut_group(g), async_op=True).wait()
        self._mlp_graph.replay()
        self._mlp_step_done.record()
        self.mlp_gather_work = self.mlp_publication.publish()

    @torch.no_grad()
    def step(self):
        """This rank's attention update and all-gather, behind the all-to-all Cut.early_update started. After
        updates 1, 2, 4, 8, 16 and every 32nd, recompute c_v's and attn.c_proj's metrics from this block's weights
        once the update's MLP step has finished (polar_kernels.refresh_vo_metrics)."""
        self.attn_rs_work.wait()
        self._attn_graph.replay()
        work = dist.all_gather_into_tensor(self.attn_recv_bf16.view(-1), self.attn_send_bf16,
                                           group=cut_group(0), async_op=True)
        self.gather_works = [self.mlp_gather_work, work]
        self.t += 1
        if self.t in (1, 2, 4, 8, 16) or (self.t % 32 == 0):
            torch.cuda.current_stream().wait_event(self._mlp_step_done)
            polar_kernels.refresh_vo_metrics(self.shard_view(self._vo_k), self.shard_view(self._fc_k), self._vo_precond[1:])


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
    """Adam with zero decay and shared embedding second moments. Its step replays cut_update_graph's captured graph,
    which keeps the moments in this optimizer's state."""
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self):
        updater = self._captured_update
        return updater.graphs[updater.current_wire.data_ptr()].replay()


def make_optimizer(model, recipe, steps):
    matrices, groups = [], {}
    for name, parameter in model.named_parameters():
        if name.startswith('transformer.h.') and parameter.ndim == 2 and 've_gate' not in name:
            matrices.append(parameter)
            continue
        scale = (recipe.emb_scale if ('wte' in name or 'value_embeds' in name)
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
    anvil.frozen_ids = {id(getattr(block.attn, f'c_{kind}').weight)
                        for block in model.transformer.h[:FROZEN_QK_PREFIX] for kind in HEAD_POLAR}
    anvil.head_ids = {id(getattr(block.attn, f'c_{kind}').weight): model.config.n_head
                      for block in model.transformer.h for kind in HEAD_POLAR}
    # ANVIL weight decay is scaled by late_cut_decay_multiplier (zero) after the first 275/1043 of the Cut updates.
    late_from = round(275 / 1043 * steps)
    decay_factors = tuple(recipe.late_cut_decay_multiplier if t >= late_from else 1.0 for t in range(steps))
    anvil.prepare_scalar_schedule(recipe.warmdown, recipe.final, decay_factors)
    mlp_group = cut_group(len(anvil.rank_groups) - 1)
    anvil.mlp_publication = mlp_replicas.MLPPublication(anvil, model, mlp_group)
    anvil.mlp_publication.initialize()
    anvil.initialize_attn_publication()
    opt = Optimizers(anvil, adam)
    opt._adam_bf16 = {name: torch.empty_like(module.weight, dtype=torch.bfloat16)
                      for name, module in model.named_modules()
                      if isinstance(module, nn.Linear) and (name == 'lm_head' or name.endswith('.ve_gate'))}
    opt._lm_head_msq = torch.empty((model.lm_head.weight.shape[0],), device=model.lm_head.weight.device, dtype=torch.float32)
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
        row[5] *= settings.wide_anvil_scale
        rows.append(row)
    anvil.scalar_schedule = torch.stack(rows)


MERGE_FROM, MERGE_EVERY = 0.3, 5
MERGE_DECAY = 0.02
MLP_WRITER_BLEND = 0.5  # end blend: the share of its block's coefficient that each mlp.c_proj takes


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

    decay = MERGE_DECAY
    tail = (1.0 - decay) ** np.arange(len(events) - 1, -1, -1, dtype=np.float64)
    native_mass = decay * tail
    native_mass[0] = tail[0]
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

    hi = np.clip(np.searchsorted(knots, events), 1, len(knots) - 1)
    lo = hi - 1
    right = (events - knots[lo]) / (knots[hi] - knots[lo])
    mass = np.bincount(lo, weights=native_mass * (1.0 - right), minlength=len(knots))
    mass += np.bincount(hi, weights=native_mass * right, minlength=len(knots))
    return {int(step): float(alpha) for step, alpha in zip(knots, mass / np.cumsum(mass))}


F32, BF16 = torch.float32, torch.bfloat16
BATCH, SEQ = 8, 2048
ID_SEQ_LEN = 2048  # the context of Identity updates 196-255 (updates 1-195: two 1,024-token contexts per row)
VOCAB, L, H, D = 4096, 8, 8, 512
HD = D // H
LR, BETA1, BETA2, ADAM_EPS = 0.006, 0.7, 0.98, 1e-8
LR_WTE, LR_VE, LR_LAMBDAS = 1.8, 1.8, 0.006
ANVIL_LR = 0.04
ANVIL_DECAY = 0.09  # identity-phase ANVIL decay (lr x wd, wd 2.25)
GATE_CHANNELS, SOFTCAP = 32, 15.0
SIGMA, FC_SIGMA, KEY_SIGMA = 0.005, 0.05, 0.003
POLAR_MARGIN = 1.1
ANVIL_RUN = (1194, 240)  # #44's ANVIL momentum warmup: the first 240 of 1194 updates (see anvil_betas)
SQUARE = ('attn.c_q', 'attn.c_k', 'attn.c_v', 'attn.c_proj')
START_BLOCK, START_RHO, START_CONTENT = 1, 0.9, 0.25
START_LAGS = (1, 1, 1, 1, 2, 2, 4, 8)


def id_has_ve(layer):
    return layer % 2 == (L - 1) % 2


VE_BLOCKS = tuple(i for i in range(L) if id_has_ve(i))


@torch.no_grad()
def pair_value_output(model):
    # Each attn.c_proj becomes c_v^T at the random c_proj's Frobenius norm (the second rescale absorbs rounding).
    for i in range(L):
        value = model.w(i, 'attn.c_v')
        output = model.w(i, 'attn.c_proj')
        original_norm = output.norm()
        paired = value.T * (original_norm / value.norm())
        output.copy_(paired * (original_norm / paired.norm()))


SHAPING_UPDATES = 195  # three update-shaping mechanisms act on identity updates 0..194 (two in value_row_owners)
SHAPING_ON = True  # (set while each graph is traced; False: no shaping, no query update, one 2,048-token context)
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
        # Layer-major, (L, 4, D, D) and (2 L, D, 4 D) with c_fc and c_proj alternating: rank r owns block r's matrices.
        self.square = self.square.view(4, L, D, D).transpose(0, 1).contiguous()
        self.wide = self.wide.view(2, L, D, 4 * D).transpose(0, 1).reshape(2 * L, D, 4 * D)
        self.gates = {i: torch.zeros(GATE_CHANNELS, H, device=device) for i in range(L) if id_has_ve(i)}
        self.wte = torch.randn(VOCAB, D, generator=g).to(device, BF16)
        self.lm_head = (0.001 * torch.randn(D, VOCAB, generator=g)).to(device)
        self.ve = {i: uni((VOCAB, D), s).to(device, BF16) for i in range(L) if id_has_ve(i)}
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
        self.grad['square'] = torch.zeros(self.square.shape, device=device, dtype=BF16)
        self.grad['wide'] = torch.zeros(self.wide.shape, device=device, dtype=BF16)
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
        self.rows = torch.randint(0, VOCAB, (IDENTITY_UPDATES, BATCH, SEQ + 1), device=device)
        self.loss = torch.zeros(1, device=device)
        self.step_t = torch.zeros((), device=device)
        self.rates = dict(square=torch.ones(L, 4, device=device),
        wide=torch.tensor([2.0, 1.0] * L, device=device))
        self.square_bf, self.wide_bf = self.square.to(BF16), self.wide.to(BF16)
        self.square_bf_plain = self.square[:, 1:4].to(BF16).contiguous()
        # each mlp.c_proj transposed in E4M3 with its scale, remade with wide_bf
        self.id_cproj_f8 = torch.empty((L, 4 * D, D), device=device, dtype=torch.float8_e4m3fn)
        self.id_cproj_sc = torch.empty((L,), device=device, dtype=F32)
        self.id_cproj_maxbits = torch.empty((L,), device=device, dtype=torch.int32)
        mlp_replicas.prepare_cproj_fp8_into(self.wide_bf[1::2], self.id_cproj_maxbits, self.id_cproj_f8, self.id_cproj_sc)
        self.shard = dict(wide=slice(rank * (self.wide.shape[0] // world), (rank + 1) * (self.wide.shape[0] // world)))
        self.lm_head_bf = self.lm_head.to(BF16)
        self.lm_head_t_bf = self.lm_head.T.to(BF16).contiguous()
        self.gates_bf = {i: g.to(BF16) for i, g in self.gates.items()}
        self.gather_group = dist.new_group(pg_options=nccl_options())
        self.sq_group = dist.new_group(pg_options=nccl_options())
        self.early_group = dist.new_group(pg_options=nccl_options())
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
    @torch.no_grad()
    def transfer_to_cut(self, cut_model, optimizer):
        """Hand this model to the Cut. This rank's block matrices and the replicated parameters are copied locally, and
        the two bf16 publications run meanwhile; c_v's and attn.c_proj's metrics are computed from the copies.
        ANVIL's state for this rank's block follows: every matrix's slow momentum, the fast momentum of all but
        attn.c_q, and the MLP matrices' lane energy."""
        anvil = optimizer.optimizers[0]
        r = self.rank
        block_r = cut_model.transformer.h[r]
        for kind in SQUARE:
            block_r.get_submodule(kind).weight.copy_(self.w(r, kind).T)
        attn_work = anvil.initialize_attn_publication(async_op=True)
        for kind in ('mlp.c_fc', 'mlp.c_proj'):
            block_r.get_submodule(kind).weight.copy_(self.w(r, kind).T)
        mlp_work = anvil.mlp_publication.initialize(async_op=True)
        w1_vo = anvil.shard_view(anvil._vo_k)
        w0_fc = anvil.shard_view(anvil._fc_k)
        assert w1_vo[0].data_ptr() == block_r.attn.c_v.weight.data_ptr()
        assert w1_vo[1].data_ptr() == block_r.attn.c_proj.weight.data_ptr()
        assert w0_fc[0].data_ptr() == block_r.mlp.c_fc.weight.data_ptr()
        polar_kernels.refresh_vo_metrics(w1_vo, w0_fc, anvil._vo_precond[1:])
        cut_model.transformer.wte.weight.copy_(self.wte)
        cut_model.lm_head.weight.copy_(self.lm_head.T)
        cut_model.resid_lambdas.copy_(self.lam_r)
        cut_model.x0_lambdas.copy_(self.lam_0)
        for i in VE_BLOCKS:
            cut_model.transformer.h[i].attn.ve_gate.weight.copy_(self.gates[i].T)
            cut_model.value_embeds[str(i)].weight.copy_(self.ve[i])
        optimizer.refresh_adam_bf16()
        name_of = {id(p): n for n, p in cut_model.named_parameters()}
        for params, state, _ in anvil.batches:
            per = len(params) // self.world
            for idx in range(r * per, (r + 1) * per):
                parts = name_of[id(params[idx])].split('.')
                assert int(parts[2]) == r
                kind = f'{parts[3]}.{parts[4]}'
                for key in ('slow', 'fast') if kind in SQUARE else ('fast', 'slow', 'energy'):
                    if (kind, key) != ('attn.c_q', 'fast'):
                        state[key][idx].copy_(self.w(r, kind, (self.anvil['square'][key], self.anvil['wide'][key])).T)
        attn_work.wait()
        mlp_work.wait()
        anvil.mlp_publication.published.record()
    def tensors(self):
        out = [self.square, self.wide, self.wte, self.lm_head, self.lam_r, self.lam_0, *self.gates.values(),
        *self.ve.values(), *self.m, *self.v]
        return out + [x for st in self.anvil.values() for x in st.values()]


def rope_pair(lag, rho, generator):
    half = HD // 2
    phase = 2 * math.pi * torch.rand(half, generator=generator)
    amplitude = rho ** (torch.arange(half, dtype=F32) / 2)
    q = torch.cat([amplitude * phase.cos(), amplitude * phase.sin()])
    q = q * math.sqrt(HD) / q.norm()
    angle = lag / 10000 ** (torch.arange(0, HD, 2, dtype=F32) / HD)
    q1, q2 = q[:half], q[half:]
    return q, torch.cat([q1 * angle.cos() + q2 * angle.sin(), q2 * angle.cos() - q1 * angle.sin()])


@torch.no_grad()
def structured_start(model):
    """Initialize block 1's rotary heads from block 0's initial MLP weights. Estimate its output mean
    and residual RMS with Gaussian ReLU-squared moments and independent hidden-unit variances.
    Add a rank-one lag projection along that mean to one quarter of each random query and key."""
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
        for kind, v in zip(('attn.c_q', 'attn.c_k'), rope_pair(START_LAGS[h], START_RHO, generator)):
            w = model.w(START_BLOCK, kind)
            w[:, cols] = START_CONTENT * w[:, cols] + torch.outer(carrier, v.to(mean.device))


def rotary(t, device):
    inv_freq = 1.0 / 10000 ** (torch.arange(0, HD, 2, dtype=F32, device=device) / HD)
    freqs = torch.outer(torch.arange(t, dtype=F32, device=device), inv_freq)
    return freqs.cos(), freqs.sin()


def forward_impl(model, idx, cos, sin, shaping: bool):
    """The Identity forward. Returns what identity_grad reads: x0, the blocks' output streams, normed inputs and
    activations, the MLP pre-activations and step sizes, the value gates' outputs, the value tables' rows, the normed
    final stream and the logits; then the attention's head-major (L, B, 8, T, 64) buffers and (L, B, T, 512) outputs.
    shaping: whether the queries are measured; when not, the raw-query buffers are the keys'."""
    b, t = idx.shape
    m = b * t
    dev = idx.device
    ve4, x0, mixed0, n1_0 = id_kernels.gather_id_embeddings(
        model.wte, model.owner_bank, idx, model.lam_r, model.lam_0)
    x, pending = x0, None

    q_all, k_all, v_all, kr_all = (torch.empty((L, b, H, t, HD), device=dev, dtype=BF16) for _ in range(4))
    sq_k_all, st_k_all = (torch.empty((L, b, H, t), device=dev, dtype=F32) for _ in range(2))
    if shaping:
        qr_all = torch.empty((L, b, H, t, HD), device=dev, dtype=BF16)
        sq_q_all, st_q_all = (torch.empty((L, b, H, t), device=dev, dtype=F32) for _ in range(2))
    else:
        qr_all, sq_q_all, st_q_all = kr_all, sq_k_all, st_k_all
    lse_all = torch.empty((L, b, H, t), device=dev, dtype=F32)
    o_all = torch.empty((L, b, t, D), device=dev, dtype=BF16)
    fc_steps = torch.empty((L, m), device=dev, dtype=F32)
    hiddens_stack = torch.empty((L, m, 4 * D), device=dev, dtype=BF16)

    streams = [None] * L
    n1s, n2s, acts, ve_gates = [], [], [], []
    for i in range(L):
        if i == 0:
            mixed, n1 = mixed0, n1_0
        else:
            prev_s = torch.empty((m, D), device=dev, dtype=F32)
            mixed, n1 = forward_kernels.id_mix_and_norm(x, pending, x0, model.lam_r, model.lam_0, i, prev_s)
            streams[i - 1] = prev_s
        n1s.append(n1)
        wk_i, wv_i, c_proj_w = model.square_bf[i, 1:] if shaping else model.square_bf_plain[i]
        ve, w_gate = (ve4[i // 2], model.gates_bf[i]) if id_has_ve(i) else (None, None)
        z = forward_kernels.id_qkv_proj_prep_slot(
            n1, model.square_bf[i, 0], wk_i, wv_i, ve, w_gate, cos, sin,
            q_all, k_all, v_all, qr_all, kr_all, sq_q_all, st_q_all, sq_k_all, st_k_all,
            i, b, t, KEY_SIGMA, shaping)
        if id_has_ve(i):
            ve_gates.append(z)
        window = t if (t <= SEQ // 2 or i % 4 == 3) else SEQ // 2
        fixed_attention.attention_lse_slot(q_all, k_all, v_all, lse_all, i, window, out=o_all[i])
        attn_out = torch.mm(o_all[i].view(m, D), c_proj_w)
        x, n2 = forward_kernels.id_add_and_norm(mixed, attn_out)
        n2s.append(n2)
        torch.mm(n2, model.wide_bf[2 * i], out=hiddens_stack[i])
        act = forward_kernels.id_act_and_step(hiddens_stack[i], fc_steps[i], FC_SIGMA)
        acts.append(act)
        pending = torch.mm(act, model.wide_bf[2 * i + 1].T)
    streams[L - 1], final_bf = forward_kernels.id_add_and_norm(x, pending)
    raw_f32 = torch.mm(final_bf, model.lm_head_bf, out_dtype=F32)
    return (x0, streams, n1s, n2s, acts, hiddens_stack, fc_steps, ve_gates, ve4, final_bf, raw_f32,
            q_all, k_all, v_all, qr_all, kr_all, sq_q_all, st_q_all, sq_k_all, st_k_all, lse_all, o_all)


IDENTITY_VOCAB_STRIDE = 4


# The Identity MLP products go to their owners by an all-to-all; _sum_local adds the eight senders' chunks.
@triton.jit
def _sum_local(Inbox, Output, SHARD: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    total = tl.full((B,), 0, tl.float32)
    for sender in tl.static_range(8):
        total += tl.load(Inbox + sender * SHARD + i).to(tl.float32)
    tl.store(Output + i, total.to(tl.bfloat16))


class WideExchange:
    def __init__(self, model):
        self.group = model.gather_group
        self.products = model.grad['wide']
        self.inbox = torch.empty_like(self.products).view(8, -1)
        self.work = None

    def write_all(self, left, right):
        id_kernels.at_b_layers(left, right, self.products)
        self.work = dist.all_to_all_single(self.inbox, self.products.view_as(self.inbox),
                                           group=self.group, async_op=True)

    def reduce(self, output):
        self.work.wait()
        self.work = None
        shard = self.inbox.shape[1]
        _sum_local[(shard // 1024,)](self.inbox, output, shard, 1024, num_warps=4)


# identity_grad's collectives: the wide gradients' all-to-all is issued as soon as they are complete (the
# gather_group communicator idles then), and their ANVIL update, all-gather and E4M3 c_proj copies run on wide_stream
# from there (the step's last reads of wide_bf and of those copies precede the fork).
def early_wide_update(model, n):
    """The wide matrices' ANVIL update and all-gather on a side stream once their all-to-all
    lands, then the gathered c_proj matrices' E4M3 copies. Returns the all-gather's input (kept referenced)."""
    if not hasattr(model, 'wide_stream'):
        model.wide_stream = torch.cuda.Stream()
    side = model.wide_stream
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        model.wide_exchange.reduce(model.owned['wide'])
        sl, st = model.shard['wide'], model.anvil['wide']
        new = anvil_math(model.wide[sl], model.owned['wide'], n, st['fast'][sl], st['slow'][sl], st['energy'][sl],
                         model.step_t, model.rates['wide'][sl])
        gather = dist.all_gather_into_tensor(model.wide_bf, new, group=model.gather_group, async_op=True)
        gather.wait()
        mlp_replicas.prepare_cproj_fp8_into(model.wide_bf[1::2], model.id_cproj_maxbits, model.id_cproj_f8, model.id_cproj_sc)
    return new


def identity_grad(model, idx, targets, rows_total, at):
    """#29's identity-path estimate: the clean pass on this GPU's rows idx [b, t], the readout cycle and the MLP steps
    on its tokens, all eight heads' queries, keys and values of its own row. The square matrices' gradients are
    reduce-scattered, the MLP matrices' sent to their owners by an all-to-all, the value tables' rows to theirs, and
    the rest all-reduced. Returns its tokens' clean losses, the collectives in flight, the square all-gather with its
    input, and the token count."""
    t = idx.shape[1]
    n, m = rows_total * t, idx.numel()
    rope32 = model.rope[t]
    (x0, streams, n1s, n2s, acts, hiddens, fc_steps, ve_gates, ve4, final_bf, raw_f32,
     q_all, k_all, v_all, qr_all, kr_all, sq_q_all, st_q_all, sq_k_all, st_k_all, lse_all, o_all) = forward_impl(
        model, idx, *rope32, SHAPING_ON)
    y = targets.reshape(-1)
    credit_top, token_losses, head_data = identity_vocab.credit_and_head(
        sys.modules[__name__], model, streams[L - 1], y, IDENTITY_VOCAB_STRIDE, raw_f32)
    credb, c_x0_gain, ct_e4, ct_sc, s8 = id_kernels.block_and_scalar_credits(
        credit_top, x0, *streams[:L - 1], model.lam_r, model.lam_0, model.grad['lam_r'], model.grad['lam_0'])
    first = 0 if SHAPING_ON else 1  # of a block's [c_q, c_k, c_v, c_proj], the first this update trains
    c_proj_bf = model.square_bf[:, 3] if SHAPING_ON else model.square_bf_plain[:, 2]
    targets_o = torch.bmm(credb, c_proj_bf.transpose(1, 2))
    hid = cut_mlp.hidden_credits_rms(
        hiddens, ct_e4, ct_sc, s8, model.id_cproj_f8, model.id_cproj_sc, fc_steps, 0.0, is_cut=False)
    model.wide_exchange.write_all([x for i in range(L) for x in (n2s[i], credb[i])],
                                  [x for i in range(L) for x in (hid[i], acts[i])])
    works = {'wide_update': early_wide_update(model, n)}
    lexical, boundaries, wte_pos = identity_lexical.prepare(model, ve_gates, at)
    got2 = torch.empty(3, L, m, H, HD, device=idx.device, dtype=BF16)
    hub_out = identity_centers.hub_dot(targets_o, o_all)
    main = torch.cuda.current_stream()
    if SHAPING_ON:
        assert t <= SEQ // 2  # _moment_queries_kernel has no window mask: every block's window must cover the context
        moment_kernels._moment_query_scores(
            q_all, k_all, v_all, targets_o, qr_all, sq_q_all, st_q_all, *rope32,
            lse_all, hub_out, got2[0], model.step_t)
    moment_kernels.moment_key_scores(
        q_all, k_all, v_all, targets_o, kr_all, sq_k_all, st_k_all, *rope32,
        lse_all, hub_out, got2[1], got2[2], short_window=SEQ // 2, lexical=lexical)
    works['transfer_frames'] = model.square_bf[1:L:2, 3].float() if SHAPING_ON else None
    side = model.owner_stream
    side.wait_stream(main)
    with torch.cuda.stream(side):
        model.lexical_peers.exchange(model.lexical_sums, boundaries, model.step_t, model.owner_in)
        works['published'] = value_row_owners.advance(model, n, works['transfer_frames'], sys.modules[__name__], at)
    boundaries.record_stream(side)
    if works['transfer_frames'] is not None:
        works['transfer_frames'].record_stream(side)
    # the trained square matrices' gradients, block-major in the leading 32 matrices of grad['square'], or 24
    sq_grad = model.grad['square'].view(-1, D, D)[:L * (4 - first)]
    sq_a = [x for i in range(L) for x in (*[n1s[i]] * (3 - first), o_all[i].view(m, D))]
    sq_b = [x for i in range(L) for x in (*(got2[j, i].view(m, D) for j in range(first, 3)), credb[i])]
    id_kernels.at_b_layers(sq_a, sq_b, sq_grad)
    works['square'] = dist.reduce_scatter_tensor(model.owned['square'][0, first:], sq_grad,
                                                 group=model.sq_group, async_op=True)
    gathers = id_anvil_update(model, works, n)
    identity_head_product.staged_product(
        final_bf, head_data, model.owner_early_wire[model.wte.numel():].view_as(model.lm_head))
    id_kernels.wte_csr_to_bf16(credit_top, c_x0_gain, wte_pos, boundaries, model.owner_early_wire[:model.wte.numel()])
    works['flat_early'] = value_row_owners.reduce_early(model)
    id_kernels.value_gate_credits_into(ve_gates, ve4, [got2[2, i] for i in VE_BLOCKS], [n1s[i] for i in VE_BLOCKS],
                                       [model.grad[f'gate{i}'] for i in VE_BLOCKS])
    works['small'] = value_row_owners.reduce_small(model)
    return token_losses, works, gathers, n


def anvil_betas(t):
    # ANVIL_RUN's momentum warmup (0.85 -> 0.93 over 240 of 1194 updates) scaled to the 1831-update identity
    # schedule lasts 368 updates, so all 255 identity updates are on the ramp.
    warm = round(ANVIL_RUN[1] * IDENTITY_SCHEDULE / ANVIL_RUN[0])
    lo, hi = 0.85, 0.93
    return lo + (hi - lo) * torch.clamp(t / warm, max=1.0)
ID_DECAY = 90  # the identity phase's last ID_DECAY updates: its Adam and ANVIL rates fall linearly towards ID_DECAY_FINAL
ID_DECAY_FINAL = 0.85


def id_rate_scale(step_t):
    left = (IDENTITY_UPDATES - step_t) / ID_DECAY
    return ID_DECAY_FINAL + (1 - ID_DECAY_FINAL) * torch.clamp(left, max=1.0)


@torch.compile(dynamic=False, options={'combo_kernels': True})
def anvil_math(w, g, n: int, fast, slow, energy, step_t, rates):
    beta = anvil_betas(step_t)
    g = g.float() / n
    fast.lerp_(g, 1 - beta)
    slow.lerp_(g, 1 - 0.98)
    x = g + beta * (fast - g)
    x = (x / (POLAR_MARGIN * torch.linalg.vector_norm(x, dim=(1, 2), keepdim=True) + 1e-6)).to(torch.float16)
    if x.shape[2] == 512:
        x = polar_kernels.square_polar(x)
    else:
        x = polar_kernels.mlp_polar(x)
    update = x.float()
    lane_mean = update.square().mean(1, keepdim=True)
    energy.lerp_(lane_mean, 1 - 0.9)
    gain = torch.rsqrt(torch.clamp(energy, min=1e-10))
    lane_len = update.size(1)
    u_norm = (lane_mean.sum(dim=(1, 2), keepdim=True) * lane_len).sqrt()
    g_norm = ((lane_mean * gain.square()).sum(dim=(1, 2), keepdim=True) * lane_len).sqrt().clamp_min(1e-10)
    scale = gain * (u_norm / g_norm)
    decay = ((slow * w) >= 0) * w * ANVIL_DECAY
    w.sub_(ANVIL_LR * id_rate_scale(step_t) * rates[:, None, None] * (update * scale + decay))
    return w.to(BF16)


def id_anvil_update(model, works, n):
    gathers = []
    main = torch.cuda.current_stream()
    if not hasattr(model, 'side_stream'):
        model.side_stream = torch.cuda.Stream()
    side = model.side_stream
    side.wait_stream(main)
    with torch.cuda.stream(side):
        works['square'].wait()
        r, st = model.rank, model.anvil['square']
        first = 0 if SHAPING_ON else 1  # (as in identity_grad: this block's four matrices, or the last three)
        new = anvil_math(model.square[r, first:], model.owned['square'][0, first:], n,
                         st['fast'][r, first:], st['slow'][r, first:], st['energy'][r, first:],
                         model.step_t, model.rates['square'][r, first:])
        copies = model.square_bf if SHAPING_ON else model.square_bf_plain
        gathers.append((dist.all_gather_into_tensor(copies, new, group=model.sq_group, async_op=True), new))
    return gathers


@torch.compile(dynamic=False, options={'combo_kernels': True})
def adam_math_early(wte, lm_head, lm_head_bf, lm_head_t_bf, wte_g, lm_g, n: int,
                    m0, v0, v1, step_t, shaping: bool):
    t = step_t + 1
    c1 = 1 - BETA1 ** t
    c2 = 1 - BETA2 ** t
    scale = id_rate_scale(step_t)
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
    p1 = lm_head - (LR * scale) * g1 / (torch.sqrt(v1_new) * inv_sqrt_c2 + ADAM_EPS)
    p1_bf = p1.to(BF16)
    lm_head.copy_(p1)
    lm_head_bf.copy_(p1_bf)
    lm_head_t_bf.copy_(p1_bf.T)
    v1.copy_(v1_new)


@torch.compile(dynamic=False, options={'combo_kernels': True})
def adam_math_small(ps, gs, gates_bf, n: int, ms, vs, lrs: tuple, step_t):
    t = step_t + 1
    c1, c2 = 1 - BETA1 ** t, 1 - BETA2 ** t
    scale = id_rate_scale(step_t)
    inv_sqrt_c2 = torch.rsqrt(c2)
    for index, (p, g, m, v, lr) in enumerate(zip(ps, gs, ms, vs, lrs)):
        lr = lr * scale
        g = g / n
        m_new = BETA1 * m + (1 - BETA1) * g
        v_new = BETA2 * v + (1 - BETA2) * g.square()
        p_new = p.float() - lr * (m_new / c1) / (torch.sqrt(v_new) * inv_sqrt_c2 + ADAM_EPS)
        p.copy_(p_new.to(p.dtype))
        if index >= 2:
            gates_bf[index - 2].copy_(p_new.to(BF16))
        m.copy_(m_new)
        v.copy_(v_new)


def train_step(model):
    rank = model.rank
    # the update's index: it selects the batch, the lexical plan's rows and the value tables' rate
    at = model.step_t.long().view(1)
    batch = model.rows.index_select(0, at)[0]
    # this rank's row as views of batch: two 1,024-token contexts, or one
    length = 1024 if SHAPING_ON else ID_SEQ_LEN
    idx, tgt = batch[rank, :-1].view(-1, length), batch[rank, 1:].view(-1, length)
    token_losses, works, gathers, n = identity_grad(model, idx, tgt, BATCH * idx.shape[0], at)
    value_row_owners.update_early(model, works, n, sys.modules[__name__])
    value_row_owners.update_small(model, works, n, sys.modules[__name__])
    main = torch.cuda.current_stream()
    main.wait_stream(model.side_stream)
    main.wait_stream(model.wide_stream)
    for work, _ in gathers:
        work.wait()
    torch.mean(token_losses, dim=0, keepdim=True, out=model.loss)
    model.step_t.add_(1)


class IdentityPhase:
    """The identity-path phase: compiled and captured as two CUDA graphs (updates 1-195, 196-255) on random tokens,
    then reset to its fresh state. bind_rows() puts its batches on the GPU before the timer; run() replays them."""
    def __init__(self, device, rank, world):
        self.order = np.random.default_rng((SEED + 1, 0)).permutation(TRAIN_ROWS)
        model = self.model = Model(device, rank, world)
        snapshot = [x.clone() for x in model.tensors()]
        global SHAPING_ON
        group = dist.new_group(pg_options=nccl_options())
        # (the value tables' rate at every update: the captured step selects its entry)
        steps = torch.arange(IDENTITY_UPDATES, device=device, dtype=F32)
        value_row_owners.bind(model, group, LR_VE * id_rate_scale(steps))
        model.wide_exchange = WideExchange(model)
        identity_lexical.allocate(model)
        self.spacing_tables = identity_spacing.tables(device)
        identity_spacing.arrange(model.rows.clone(), *self.spacing_tables)
        model.lexical_peers = lexical_peers.Exchange(model)
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                train_step(model)
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        torch._C._cuda_clearCublasWorkspaces()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            train_step(model)
        SHAPING_ON = False
        try:
            model.square_bf_plain.copy_(model.square_bf[:, 1:4])
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(2):
                    train_step(model)
            torch.cuda.current_stream().wait_stream(side)
            torch.cuda.synchronize()
            torch._C._cuda_clearCublasWorkspaces()
            self.plain_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.plain_graph, pool=self.graph.pool()):
                train_step(model)
        finally:
            SHAPING_ON = True
        # Restore the fresh state: weights, optimizer state, bf16 copies and the update counter.
        with torch.no_grad():
            for x, saved in zip(model.tensors(), snapshot):
                x.copy_(saved)
            model.cast_all()
            model.step_t.zero_()
        torch.cuda.synchronize()
        dist.barrier()
    def bind_rows(self, rows):
        """Put the identity batches on the GPU: batch i is rows order[BATCH * i:BATCH * (i + 1)], sorted by row index
        (the captured step reads model.rows[step_t]; run() reorders batches 195 on within windows of six)."""
        batches = rows[np.sort(self.order[:IDENTITY_UPDATES * BATCH].reshape(IDENTITY_UPDATES, BATCH), axis=1)]
        with torch.no_grad():
            self.model.rows.copy_(torch.from_numpy(batches))
    def run(self):
        identity_spacing.arrange(self.model.rows, *self.spacing_tables)
        identity_lexical.bind_training_plan(self.model)
        self.model.lexical_peers.bind(self.model.lexical_plan[1])
        for i in range(IDENTITY_UPDATES):
            if i == SHAPING_UPDATES:
                self.model.square_bf_plain.copy_(self.model.square_bf[:, 1:4])
            if i >= SHAPING_UPDATES:
                self.plain_graph.replay()
            else:
                self.graph.replay()
    def close(self):
        """Drops the graphs and the model (called after the timer, before validation)."""
        self.graph = self.plain_graph = None
        self.model = None


CURRICULUM_PREFIX = 0.5


def batch_history_order(token_ids, order, settings):
    batches = order.reshape(-1, settings.wide_rows)
    n_vocab = settings.model.vocab_size
    hist = np.empty((len(batches), n_vocab), dtype=np.float64)
    for i, members in enumerate(batches):
        hist[i] = np.bincount(token_ids[members].reshape(-1), minlength=n_vocab)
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
            lengths = np.sqrt(np.einsum('ij,ij->i', directions, directions))
            directions /= np.maximum(lengths[:, None], 1e-12)
            gram = np.einsum('iv,jv->ij', directions, directions)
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


def difficulty_order(rows, settings):
    n, batch = (len(rows), settings.cut_batch)
    token_ids = rows.numpy()[:, 1:]
    counts = np.bincount(token_ids.reshape(-1), minlength=settings.model.vocab_size)
    surprisal = -np.log((counts.astype(np.float64) + 1.0) / (counts.sum() + len(counts)))
    score = np.empty(n, dtype=np.float64)
    for start in range(0, n, 256):
        score[start:start + 256] = surprisal[token_ids[start:start + 256]].mean(axis=1)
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
    return plan.reshape(-1)


def metrics_records(updates, settings, identity_loss, identity_seconds, cut_losses, cut_peaks, cut_seconds):
    """metrics.jsonl in #59's format: the Identity phase's record, then one record per Cut update (updates: cut_updates'
    tuples). Each loss is the mean over the update's tokens on all ranks; cut_peaks are bytes; every Cut record takes
    cut_seconds."""
    rows, length = IDENTITY_UPDATES * BATCH, settings.model.sequence_len
    records = [dict(step=IDENTITY_UPDATES, phase='identity', phase_step=IDENTITY_UPDATES, seqs=rows,
                    tokens=rows * length, train_loss=identity_loss, train_seconds=round(identity_seconds, 2))]
    for step, (group, loss, peak) in enumerate(zip(updates, cut_losses, cut_peaks, strict=True), 1):
        seqs = rows + group[-1] * settings.cut_batch
        records.append(dict(step=step + IDENTITY_UPDATES, phase='cut', phase_step=step, seqs=seqs, tokens=seqs * length,
                            train_loss=loss, peak_cuda_gb=round(peak / 1e9, 3), train_seconds=round(cut_seconds, 2)))
    return records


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
    averages = None
    horizon = len(indices) // settings.cut_batch
    updates = cut_updates(horizon, settings)  # one ANVIL schedule row per update
    train_count = horizon * settings.cut_batch
    prefix_rows = int(MERGE_FROM * (len(pool_indices) // settings.wide_rows)) * settings.wide_rows
    if rank == 0:
        if args.output.exists() and any(args.output.iterdir()):
            raise FileExistsError(f'Choose an empty output directory: {args.output}')
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / 'config.json').write_text(
            json.dumps(
                dict(
                    script=__file__, world=world, seed=SEED, recipe=asdict(settings),
                    steps=len(updates) + IDENTITY_UPDATES,
                    epoch_updates=len(updates) + IDENTITY_UPDATES,
                    train_rows=train_count + IDENTITY_UPDATES * BATCH,
                    upstream='qlabs-eng/noise@38ede4198585896cd9219fefc618caee46d18a60',
                    torch_version=torch.__version__,
                ),
                indent=2,
            )
            + '\n'
        )

    def rank_slice(batch):
        per = len(batch) // world
        first = rank * per
        return batch[first : first + per].to(device)

    # The Cut captures its three estimate graphs on two rows of random tokens.
    noise = torch.randint(0, settings.model.vocab_size, (settings.cut_batch, settings.model.sequence_len + 1),
                          generator=torch.Generator().manual_seed(SEED))
    gc.collect()
    torch.cuda.empty_cache()
    model = make_model(device, SEED, settings.model)
    optimizer = make_optimizer(model, settings, horizon)
    publication = optimizer.optimizers[0].mlp_publication
    r4_frame_early = shared_frame.SharedRoot4Frame(
        ROOT4_PROBES_EARLY, ROOT4_TOP_EARLY, device, SEED + 1000, rank=rank, world=world)
    r4_frame_short = shared_frame.SharedRoot4Frame(
        ROOT4_PROBES_SHORT, ROOT4_TOP_SHORT, device, SEED + 2000, rank=rank, world=world)
    r4_frame_long = shared_frame.SharedRoot4Frame(
        ROOT4_PROBES_LONG, ROOT4_TOP_LONG, device, SEED + 3000, rank=rank, world=world)
    estimator = Cut(model, settings, SEED, rank, world, publication, r4_frame=r4_frame_long)
    widen_anvil_schedule(optimizer, updates, settings)
    estimator.bind_flat_layout(optimizer)  # (the graph packs the gradients in the update's layout)
    pair_rows = noise[:2].to(device)
    short = Cut(model, settings, SEED, rank, world, publication, r4_frame=r4_frame_short)
    short.context_length, short.root4_positions = 1024, ROOT4_POSITIONS_SHORT
    short.bind_flat_layout(optimizer)
    x, y = pair_rows[:, :-1].contiguous(), pair_rows[:, 1:].contiguous()
    for cut in (short, estimator):
        cut.capture_pair_graph(x, y)
    early_short = Cut(model, settings, SEED, rank, world, publication, share_streams_from=short, r4_frame=r4_frame_early)
    early_short.context_length, early_short.root4_positions = 1024, ROOT4_POSITIONS_EARLY
    early_short.bind_flat_layout(optimizer)
    early_short.capture_pair_graph(x, y, warmup_stream=estimator._side_stream)
    del pair_rows
    random_pairs = noise[:2].repeat(world, 1).to(device).view(1, world, 2, noise.size(1))[:, rank]
    # (compiles the kernel for the timed call's strides)
    pair_sampling.transition_orders(random_pairs[:, :, :-1], random_pairs[:, :, 1:])
    del random_pairs
    optimizer.optimizers[0].capture_shard_graphs()
    updater = cut_update_graph.AdamGraphs(
        estimator, optimizer, updates, settings, horizon, lm_head_msq=optimizer._lm_head_msq,
        bf16_mirrors={id(model.get_submodule(name).weight): buf for name, buf in optimizer._adam_bf16.items()})
    updater.capture([early_short._packed, short._packed, estimator._packed])
    optimizer.optimizers[1]._captured_update = updater
    del noise
    # Untimed, as in #44 (qlabs-eng/noise@3343973b, train_stages): read train.pt, split it by the seeded permutations
    # above and put the identity phase's batches on the GPU. No split or order here depends on the rows' contents;
    # load_rows only verifies their pinned hash.
    all_rows = load_rows(args.data_dir / 'train.pt', TRAIN_ROWS)
    cut_rows = all_rows.index_select(0, pool_indices)
    extra_rows = all_rows.index_select(0, extra_indices)
    identity.bind_rows(all_rows.numpy())
    del all_rows
    staged_rows = torch.empty((train_count, cut_rows.shape[1]), dtype=cut_rows.dtype, pin_memory=True)
    device_rows = torch.empty(staged_rows.shape, dtype=staged_rows.dtype, device=device)
    copy_stream = torch.cuda.Stream()
    torch.empty(4 * 2 ** 30, dtype=torch.uint8, device=device)  # Prime the allocator for timed temporary buffers.
    warm_cut_update(optimizer.optimizers[0], estimator._packed)  # (here: its scratch is cut from cached blocks)
    # cuBLAS warm-up of root 4's frame on both streams that use it: the seed-0 weights' Gram product, then the
    # rebuild on an identity Gram (warmup_cublas).
    refresh_stream = torch.cuda.Stream()
    cov_ready, refresh_done = torch.cuda.Event(), torch.cuda.Event()
    for cut in (early_short, short, estimator):
        cut._refresh_stream, cut._gram_ready, cut._refresh_done = refresh_stream, cov_ready, refresh_done
    r4_frame_early.prepare_gram(early_short._bf16_weights)
    r4_frame_early.warmup_cublas(torch.cuda.current_stream())
    refresh_stream.wait_stream(torch.cuda.current_stream())
    for rf in (r4_frame_early, r4_frame_short, r4_frame_long):
        rf.warmup_cublas(refresh_stream)
    torch.cuda.current_stream().wait_stream(refresh_stream)
    # For metrics.jsonl: this rank's sum of each Cut update's clean token losses (wide_step) and three timestamps of
    # the main stream, all read after the timer, as is rank 0's peak allocated bytes.
    cut_loss_sums = torch.full((len(updates),), float('nan'), device=device)
    start_event, identity_end, cut_end = (torch.cuda.Event(enable_timing=True) for _ in range(3))
    torch.cuda.reset_peak_memory_stats()
    gc.collect()
    gc.freeze()
    torch.cuda.synchronize()
    begin_training()
    start = time.perf_counter()
    start_event.record()
    def prepare_rows():
        order = torch.from_numpy(batch_history_order(cut_rows.numpy()[:, 1:], difficulty_order(cut_rows, settings),
                                                     settings))
        resume = prefix_rows + len(extra_rows)
        torch.index_select(cut_rows, 0, order[:prefix_rows], out=staged_rows[:prefix_rows])
        staged_rows[prefix_rows:resume].copy_(extra_rows)
        torch.index_select(cut_rows, 0, order[prefix_rows:], out=staged_rows[resume:])
        return order

    with ThreadPoolExecutor(max_workers=1) as pool:
        plan = pool.submit(prepare_rows)
        identity.run()
        order = plan.result()
    with torch.cuda.stream(copy_stream):
        training = device_rows.copy_(staged_rows, non_blocking=True)
        rank_rows = training.view(len(updates), world, 2, training.size(1))[:, rank]
        orders = pair_sampling.transition_orders(rank_rows[:, :, :-1], rank_rows[:, :, 1:])
    with torch.no_grad():
        identity.model.transfer_to_cut(model, optimizer)
        r4_frame_early.init_from_weights(early_short._bf16_weights)
    identity_end.record()
    anvil = optimizer.optimizers[0]
    torch.cuda.current_stream().wait_stream(copy_stream)
    average_steps = average_plan(updates, settings.average_knots)
    anvil_ids = {id(p) for b in anvil.batches for p in b[0]}
    replicated_params = [(n, p) for n, p in model.named_parameters() if id(p) not in anvil_ids]
    owned_masters = [s.view(world, -1)[rank] for s in anvil.rank_stores]
    avg_targets = [p for _, p in replicated_params] + owned_masters
    means_stream = torch.cuda.Stream()
    active = early_short
    short_end = settings.short_cut_updates
    stages = {settings.early_short_cut_updates + 1: short, short_end + 1: estimator}  # by their first update
    for step, group in enumerate(updates, 1):
        if step in stages:  # the stage's Cut takes over behind the last replay, at its generators' states
            previous, active = active, stages[step]
            torch.cuda.current_stream().wait_stream(previous._stage_stream)
            for source, dest in zip(previous.graph_generators(), active.graph_generators()):
                dest.set_state(source.get_state())
            if active is short:  # (with the first stage's streams and replay event)
                previous._stage_stream.wait_stream(torch.cuda.current_stream())
                for name in ('_stage_stream', '_replay_done', '_early_stream', '_rest_stream', '_attn_stream'):
                    setattr(short, name, getattr(previous, name))
                short._stage_stream.wait_stream(torch.cuda.current_stream())
            else:  # (2,048-token contexts from here: rotary_key_gain)
                anvil.rotary_gain.fill_(1.)
                if anvil.key_window == 2048:
                    anvil.qk_step_ratio.fill_(settings.post_switch_long_qk_boost)
                estimator._means_done = short._means_done
        begin, end = (group[0] - 1) * settings.cut_batch, group[-1] * settings.cut_batch
        batch = rank_slice(training[begin:end])
        # views of the device rows, copied into the graphs' inputs on the staging stream
        rows_in, rows_out = (batch[:, :-1], batch[:, 1:])
        # Root 4's frame for the next update is rebuilt while this update's replay runs (wide_step).
        nxt = step + 1
        if nxt in stages:
            async_refresh = (stages[nxt].r4_frame, True)
        elif (nxt == 16 or nxt % ROOT4_FRAME_REFRESH == 0) and not short_end < nxt <= short_end + 16:
            async_refresh = (active.r4_frame, False)
        else:
            async_refresh = None
        active.wide_step(rows_in, rows_out, orders[step - 1], optimizer, cut_loss_sums[step - 1],
                         async_refresh=async_refresh)
        if step in average_steps:
            if averages is None:
                averages = [p.detach().float().clone() for p in avg_targets]
            else:
                means_stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(means_stream):
                    current = [p.detach().float() for p in avg_targets]
                    torch._foreach_lerp_(averages, current, average_steps[step])
                    active._means_done = torch.cuda.Event()
                    active._means_done.record()
                del current
    cut_end.record()
    torch.cuda.current_stream().wait_stream(means_stream)
    last_block = model.config.n_layer - 1
    mlp_proj = model.transformer.h[rank].mlp.c_proj.weight
    mlp_writer = anvil.rank_offsets[anvil.rank_groups[-1][-1]]
    assert owned_masters[-1][mlp_writer:].data_ptr() == mlp_proj.data_ptr()
    assert owned_masters[-1][mlp_writer:].numel() == mlp_proj.numel()
    averages[-1][mlp_writer:].lerp_(owned_masters[-1][mlp_writer:], 1.0 - MLP_WRITER_BLEND)
    for master, avg in zip(owned_masters, averages[len(replicated_params):], strict=True):
        master.copy_(torch.lerp(master.float(), avg, 1.0 - 0.5 * rank / last_block))
    works = [dist.all_gather_into_tensor(store, master.clone(), group=cut_group(g), async_op=True)
             for g, (store, master) in enumerate(zip(anvil.rank_stores, owned_masters))]
    for (name, p), avg in zip(replicated_params, averages[:len(replicated_params)], strict=True):
        block = next((int(part) for part in name.split('.') if part.isdecimal()), last_block / 2)
        p.copy_(torch.lerp(p.float(), avg, 1.0 - 0.5 * block / last_block))
    for w in works:
        w.wait()
    torch.cuda.synchronize()
    end_training()
    elapsed = time.perf_counter() - start
    if rank == 0:
        cut_peaks = [torch.cuda.max_memory_allocated()] * len(updates)

    # The Cut rows in the order they were trained.
    used = pool_indices[order]
    used = torch.cat((used[:prefix_rows], extra_indices, used[prefix_rows:]))
    identity_loss = average_ranks(identity.model.loss.clone())
    # Every Cut update's clean loss, from the sums wide_step took (NaN where none was written).
    if not (torch.isfinite(identity_loss).all() and torch.isfinite(cut_loss_sums).all()):
        raise FloatingPointError('Non-finite training loss')
    cut_losses = average_ranks(cut_loss_sums / estimator._wide_loss.numel())
    identity.close()
    state = {name: value.detach().cpu() for name, value in model.state_dict().items()}
    result = dict(
        val_loss=evaluate(state, args.data_dir), train_seconds=round(elapsed, 2),
        steps=len(updates) + IDENTITY_UPDATES, identity_steps=IDENTITY_UPDATES, cut_steps=len(updates),
        seqs=train_count + IDENTITY_UPDATES * BATCH,
        tokens=(train_count + IDENTITY_UPDATES * BATCH) * settings.model.sequence_len,
        peak_cuda_gb=round(torch.cuda.max_memory_allocated() / 1e9, 3), average_samples=len(average_steps),
    )
    if rank == 0:
        all_used = torch.cat((identity_indices, used))
        assert all_used.unique().numel() == len(all_used) == result['seqs'] == TRAIN_ROWS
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
    torch.distributed.destroy_process_group()


if __name__ == '__main__':
    main()
