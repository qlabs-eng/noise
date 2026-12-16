"""Forward-only training of the 30M GPT speedrun model on 8xH100 (NVSwitch).

Two-phase forward-only recipe (393 total updates, 11,416 unique training sequences, <=1 epoch):
- Identity phase (123 updates = 99 narrow 8-row + 24 wide 16-row = 1,176 sequences):
  Zero-step readout moment model, 50% stratified telescopic R7/R6 MLP replay (`id_mlp_replay`),
  single-step finite-difference MLP/query/key credits, vocab-balanced batching, and multimem
  P2P ANVIL updates (`id_p2p_gather`, `id_fast_kernels`) with Block-6 attention (step 32) and
  Block-2 (step 36) retirement.
- Cut phase (270 updates = 40 early-short 16-row + 144 wide-short 32-row + 16 long0 32-row + 70 long1 64-row = 10,240 sequences):
  - Timed 3-stage streaming document selection and lexical herding (`document_selector`, `plan_host`)
    overlapped with Identity and short-context Cut updates.
  - Block-16 Walsh readout moment model (`clean_anchor`), fused 1-hop Atom Root-7/6/5 replay
    (`atom_root5`, `atom_decode_carry`), Block-5 Q/K tangent panel (`tangent_panel`), uniform-threshold
    Madow systematic PPS attention sampling (`query_sampling`, `receiver_tiles`, `moment_kernels`),
    and paired finite-step MLP tangent carry across active blocks (`cut_mlp`).
  - Structural pruning, tying, and selective freezing: Block-0/6 attention pruned, Block-2/3
    retired (logical Block-4 MLP exported into fixed-model Block 2), Block-1 rank-one Toeplitz
    attention (`b1_toeplitz`), Block-7 Q/K tied into 2 symmetric 4-head groups, and selective
    freezing at Cut steps 40 (block 0), 184 (blocks <= 1, keeping B1 writer), and 200 (blocks <= 4,
    keeping B4 MLP).
  - NVSwitch multimem collectives (`cut_symm`), fused ANVIL with own-role QK metric
    (`polar_kernels`), per-word VE & inverse-Gram `lm_head` Adam (`cut_update_graph`), and
    24-snapshot depth-weighted SWA merge (`snapshot_merge`).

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
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from utils.model import GPT, GPTConfig, has_ve
from utils.prepare_data import TRAIN_ROWS, load_rows
from utils.eval import evaluate
sys.path.insert(0, str(Path(__file__).resolve().parent))
import moment_kernels  # noqa: E402  (next to this file)
import receiver_tiles  # noqa: E402
import token_value  # noqa: E402
import cut_mlp  # noqa: E402
import snapshot_merge  # noqa: E402
import attention_wire  # noqa: E402
import id_kernels  # noqa: E402
import id_fast_kernels  # noqa: E402
import id_p2p_gather  # noqa: E402
import id_mlp_replay  # noqa: E402
import identity_batches  # noqa: E402
import forward_kernels  # noqa: E402
import fixed_attention  # noqa: E402
import cut_update_graph  # noqa: E402
import clean_anchor  # noqa: E402
import scan_operands  # noqa: E402
import atom_root5  # noqa: E402
import atom_decode_carry  # noqa: E402
import route_prepare  # noqa: E402
import query_sampling  # noqa: E402
import polar_kernels  # noqa: E402
import document_selector  # noqa: E402
import plan_host  # noqa: E402
import tangent_panel  # noqa: E402
import cut_symm  # noqa: E402
import b1_toeplitz  # noqa: E402
TBL5_SHARD_MODE = '8way'
VO_OWNER_BLK = {0: 5, 2: 7, 5: 4, 3: 1}
QK_OWNER_BLKS = {1: (7,), 6: (5,), 4: (4,)}

ANCHORED_LONG_OMIT = 8
FRZ0_STEPS = 16
FRZ1_ROWS_PER_RANK = 8
FRZ1_STEPS = 70
CUT_OMIT_BATCHES = 172 + 2 * ANCHORED_LONG_OMIT + (136 * 4 - FRZ0_STEPS * 4 - FRZ1_STEPS * FRZ1_ROWS_PER_RANK) // 2
ES_PLAN_STEPS = 64
ES_EXCHANGE = 24
SHORT_CUT_UPDATES = ES_PLAN_STEPS - ES_EXCHANGE
WIDE_SHORT_UPDATES = 144
FREEZE_STEP0 = SHORT_CUT_UPDATES + WIDE_SHORT_UPDATES
B0_FREEZE_STEP = 40
FREEZE_MAX_BLOCK0 = 1
FREEZE_STEP1 = FREEZE_STEP0 + FRZ0_STEPS
FREEZE_MAX_BLOCK1 = 4
KEEP_B4_MLP_FRZ1 = True
KEEP_B1_WRITER_LONG = True
B6_KEEP = 0
ID_B6_RETIRE_STEP = 32
B6_ATTN_OFF = False
B7_GROUPS = 2
B7_SYM44 = True
B7_KEEP = 8 if (B7_SYM44 or B7_GROUPS != 2) else 6


def _tc_mask_for(min_live_blk: int) -> int:
    if KEEP_B4_MLP_FRZ1 and min_live_blk >= 5:
        return 0
    return 3 if min_live_blk >= 5 else 31


THIN_WS_STEPS = 72


def kv_active_for_step(step):
    """Block-5 key-tangent schedule: off on EarlyShort, 2/8->3/8 on WideShort, 2/4 on Long0."""
    if step > FREEZE_STEP1 or step <= SHORT_CUT_UPDATES:
        return False
    if step <= FREEZE_STEP0:
        return 2 if (step - SHORT_CUT_UPDATES) <= THIN_WS_STEPS else 3
    return True


BEGIN_MARKER = 'NOISE_TRAINING_BEGIN'
END_MARKER = 'NOISE_TRAINING_END'


def _boundary(marker: str, release: bool = False) -> None:
    torch.cuda.synchronize()
    if torch.distributed.is_initialized():
        torch.distributed.barrier()
    if int(os.environ['RANK']) == 0:
        print(marker, flush=True)
    if release and torch.distributed.is_initialized():
        torch.distributed.barrier()


def begin_training() -> None:
    """Call after the random-token warmup, with every training state built from or restored to its seed start."""
    _boundary(BEGIN_MARKER, release=True)


def end_training() -> None:
    """Call after the last update and the weight-average blend."""
    _boundary(END_MARKER)


SEED = 0
FRAME_REFRESH_INTERVAL = 48
IDENTITY_UPDATES = 255  # capacity ceiling; active Identity schedule is 99 narrow + 24 wide (1,176 rows)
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
    early_short_cut_updates: int = SHORT_CUT_UPDATES
    short_cut_updates: int = SHORT_CUT_UPDATES
    late_cut_decay_multiplier: float = 0.0  # ANVIL weight-decay factor after the first 275/1043 of Cut updates
    cut_batch: int = 8
    wide_rows: int = 16  # rows per Cut update in early-short (16), wide-short/Long0 (32), Long1 (64)
    wide_lr_scale: float = 1.2  # AdamW's rates in the wide updates, relative to the schedule
    wide_anvil_scale: float = 1.2  # ANVIL's rate in the wide updates, relative to its schedule
    lr: float = 0.00336
    betas: tuple = (0.4, 0.995)
    warmdown: float = 0.70
    final: float = 0.35
    anvil_lr: float = 0.050
    anvil_wd: float = 2.75
    fast_weight: float = 0.65
    polar_margin: float = 1.1
    chain_sigma: float = 0.014
    key_sigma: float = 0.0045
    emb_scale: float = 600.0
    lambda_scale: float = 7.5
    resid_rate_gain: float = 1.25 * math.sqrt(2 / 17)
    x0_rate_gain: float = 4 * math.sqrt(2 / 17)


def average_ranks(tensor):
    torch.distributed.all_reduce(tensor, op=torch.distributed.ReduceOp.SUM)
    tensor.div_(torch.distributed.get_world_size())
    return tensor


def capture_forward(model, idx, weights, compact, word_plan, buffers, chain_sigma=0.014, route_gains_sq=None, min_live_blk=0, b1_tbl=None, wait_evs=None, cut_symm=None):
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
    outputs['far_mass'] = None
    outputs['far_mass7'] = None
    outputs['block_mass'] = torch.empty((2, b, 8, t // 64, t // 64), device=dev, dtype=torch.float16)
    outputs['block_mass5'] = outputs['block_mass'][1]
    outputs['block_mass7'] = torch.empty((b, B7_GROUPS, t // 64, t // 64), device=dev, dtype=torch.float16)
    xn_stack, n2_stack = (torch.empty((L, m, 512), device=dev, dtype=torch.bfloat16) for _ in range(2))
    y_stack = buffers.attention
    hid_stack = torch.empty((L, m, 2048), device=dev, dtype=torch.float8_e4m3fn)
    act_stack = torch.empty((L, m, 2048), device=dev, dtype=torch.bfloat16)
    mid_tc_stack = torch.empty((5, m, 512), device=dev, dtype=torch.bfloat16)
    xx_tc_stack = torch.empty((5, m), device=dev, dtype=torch.float32)
    outputs['mid_tc_stack'] = mid_tc_stack
    outputs['xx_tc_stack'] = xx_tc_stack
    outputs['m567_pack'] = (None, None, None, xx_tc_stack[2], xx_tc_stack[3], xx_tc_stack[4], None)
    _k_r5_fwd = 32 if min_live_blk < 5 else 16
    _k_late_fwd = 32 if min_live_blk < 5 else 16
    cand5 = torch.empty((1, m, 8 * _k_r5_fwd), device=dev, dtype=torch.int32) if route_gains_sq is not None else None
    cand67 = torch.empty((2, m, 8 * _k_late_fwd), device=dev, dtype=torch.int32) if route_gains_sq is not None else None
    outputs['route_cands'] = (cand5, cand67)

    if wait_evs is not None:
        _cur_s = torch.cuda.current_stream()
        _cur_s.wait_event(wait_evs[0])
    word_inputs = torch.empty_like(n2_stack[0])
    word_blk0 = torch.empty_like(n2_stack[0]) if b1_tbl is not None else None
    emb5, x0, blk, xn_bf16 = cut_update_graph.gather_cut_embeddings(
        model.transformer.wte.weight, idx, model.resid_lambdas, model.x0_lambdas,
        n2_stack[0].view(b, t, 512) if min_live_blk == 0 else None,
        word_plan=word_plan, word_inputs=word_inputs, word_blk0=word_blk0, write_blk0=(min_live_blk < 4))
    inputs['transformer.wte'] = idx
    outputs['x0'] = x0
    xn_gate = None
    b0_delta_word = None
    outputs['value_embeds.3'] = model.value_embeds['3'].weight
    for i, block in enumerate(model.transformer.h):
        if i in (2, 3):
            continue
        if wait_evs is not None and cut_symm is not None:
            if i == 0 and min_live_blk == 0:
                cut_symm.wait_mlp_ready(0)
            elif i == 1 and min_live_blk <= 1:
                cut_symm.wait_vo_ready(1)
            elif i == 4:
                cut_symm.wait_mlp_ready(4)
            elif i == 5:
                cut_symm.wait_attn_ready(5)
            elif i == 7:
                cut_symm.wait_attn_ready(7)
        p = f'transformer.h.{i}.'
        has_v = str(i) in model.value_embeds
        ve = None
        w_gate = None
        if has_v:
            ve = model.value_embeds[str(i)].weight
            outputs[f'value_embeds.{i}'] = ve
            inputs[p + 'attn.ve_gate'] = xn_gate
            w_gate = weights[p + 'attn.ve_gate']
        if i == 4:
            # The logical slot 4 now runs its two residual branches in
            # MLP -> attention order. Export the MLP in fixed-model block 2.
            outputs[p + 'mlp.clean_mid'] = blk
            forward_kernels.mlp_fc_act(n2_stack[i], weights[p + 'mlp.c_fc'],
                                        hid_stack[i], act_stack[i], save_hid=True)
            mlp_out = F.linear(act_stack[i].view(b, t, 2048), weights[p + 'mlp.c_proj'])
            blk = forward_kernels.add_and_norm(blk, mlp_out, xn_stack[i].view(b, t, 512))
            xn_bf16 = xn_stack[i].view(b, t, 512)
            if wait_evs is not None and cut_symm is not None and min_live_blk <= 4:
                cut_symm.wait_attn_ready(4)
        blocks[i] = blk
        if i == 0 or (i == 6 and B6_KEEP == 0):
            mid = blk
        else:
            inputs[p + 'attn.c_q'] = xn_bf16
            y = y_stack[i].view(b, t, 512)
            window = model.window_sizes[i][0]
            wi = 1 if i % 4 == 3 else 0
            slot = attention_wire.CUT_WINDOWS[wi].index(i)
            project = forward_kernels.qkv_proj_prep_slot
            projection_args = {}
            if i == 1 and b1_tbl is not None:
                _gseq = math.gcd(b, 4 if t >= 2048 else 2)
                _stgs = 2 if (t >= 2048 or b <= 4) else 3
                blk, xn_gate, v_b1_pk, gate_z, b1_a_tok, b1_flag = b1_toeplitz.b0_mix_and_proj_v_b1_word(
                    word_blk0, b0_delta_word, model.resid_lambdas, xn_stack[1].view(b, t, 512),
                    weights[p + 'attn.qkv'][1024:1536], ve, w_gate, b1_tbl, idx, word_plan, b, t,
                    gate_squares=(outputs['gate_squares'][0] if min_live_blk < 4 else None),
                    g_seq=_gseq, write_xn_full=(min_live_blk < 4), write_gate=(min_live_blk < 5))
                blocks[1] = blk
                inputs[p + 'attn.ve_gate'] = xn_gate
                inputs[p + 'attn.c_q'] = xn_stack[1].view(b, t, 512)
                outputs[p + 'attn.ve_gate'] = gate_z
                outputs['b1_exact_pack'] = (b1_a_tok, b1_flag)
                b1_toeplitz.b1_toeplitz_exact_gseq(v_b1_pk, b1_tbl, b1_a_tok, b1_flag, lse_win[wi][slot], window, y, g_seq=_gseq, stages=_stgs)
            else:
                if i == 7:
                    gate_z = fixed_attention.run_qkv_paired(
                        xn_bf16, weights[p + 'attn.qkv'], ve, w_gate, cos, sin,
                        q_win[wi], k_win[wi], v_win[wi], query_inv[wi], key_inv[wi], sq_win[wi], slot,
                        token_ids=idx if has_v else None, dup_qk=(not B7_SYM44 or m < 8192), pairs=(B7_KEEP // 2), sym44=B7_SYM44)
                else:
                    gate_z = project(
                        xn_bf16, weights[p + 'attn.qkv'], ve, w_gate, cos, sin,
                        q_win[wi], k_win[wi], v_win[wi], query_inv[wi], key_inv[wi], sq_win[wi], slot, keep=(B6_KEEP if i == 6 else (1 if compact and i == 3 else 8)),
                        token_ids=idx if has_v else None, **projection_args)
                if has_v:
                    outputs[p + 'attn.ve_gate'] = gate_z
                if i == 7:
                    fixed_attention.run_fa_paired(
                        q_win[wi], k_win[wi], v_win[wi], lse_win[wi], slot, window, out=y,
                        concentration=sq_win[wi][slot], bs=64, groups=B7_GROUPS, far_mass=None, block_mass=outputs['block_mass7'], subdiag=True, sym44=B7_SYM44, dup_meta=(not B7_SYM44 or m < 8192))
                else:
                    fixed_attention.attention_lse_slot(q_win[wi], k_win[wi], v_win[wi], lse_win[wi], slot, window,
                        out=y, concentration=None,
                        far_mass=None,
                        block_mass=outputs['block_mass'][i - 4] if (4 <= i <= 6 and i >= min_live_blk) else None,
                        keep=(B6_KEEP if i == 6 else ((1 if compact else 2) if i == 3 else 8)), clear_tail=i != 3, subdiag=(4 <= i <= 6 and i >= min_live_blk))
            inputs[p + 'attn.c_proj'] = y
            writer = weights[p + 'attn.c_proj']
            if i == 4:
                if m >= 8192:
                    x, blk, xn_bf16, xn_gate = forward_kernels.attn_proj_add_mix_norm_b4(
                        y, writer, blk, model.resid_lambdas,
                        xn_out=xn_stack[5].view(b, t, 512), gate_squares=outputs['gate_squares'][2])
                else:
                    attn_out = F.linear(y, writer)
                    x, blk, xn_bf16, xn_gate = forward_kernels.add_out_and_mix_norm(
                        blk, attn_out, x0, model.resid_lambdas, model.x0_lambdas, 5, True,
                        xn_out=xn_stack[5].view(b, t, 512), gate_squares=outputs['gate_squares'][2])
                outputs[p + 'mlp.clean_out'] = x
                continue
            if i in (1, 4, 5, 6, 7) and m >= 8192:
                tc_slot = 0 if i == 1 else (i - 3)
                _xx = xx_tc_stack[tc_slot] if i >= min_live_blk else None
                mid = forward_kernels.attn_proj_add_norm(
                    y, writer, blk, norm_out=n2_stack[i].view(b, t, 512),
                    xx_out=_xx, out=mid_tc_stack[tc_slot].view(b, t, 512),
                    k_in=(B6_KEEP * 64 if i == 6 else (B7_KEEP * 64 if i == 7 else 512)))
            else:
                if compact and i == 3:
                    attn_out = F.linear(y.view(m, 512)[:, :64], writer[:, :64]).view(b, t, 512)
                elif i == 6 and B6_KEEP < 8:
                    attn_out = F.linear(y.view(m, 512)[:, :B6_KEEP * 64], writer[:, :B6_KEEP * 64]).view(b, t, 512)
                elif i == 7 and B7_KEEP < 8:
                    attn_out = F.linear(y.view(m, 512)[:, :B7_KEEP * 64], writer[:, :B7_KEEP * 64]).view(b, t, 512)
                else:
                    attn_out = F.linear(y, writer)
                if i == 3:
                    x, blk, xn_bf16, xn_gate = forward_kernels.add_out_and_mix_norm(
                        blk, attn_out, x0, model.resid_lambdas, model.x0_lambdas, 4, False,
                        xn_out=xn_stack[4].view(b, t, 512), gate_squares=None)
                    outputs[p + 'mlp.clean_out'] = x
                    continue
                if i in (1, 4, 5, 6, 7):
                    tc_slot = 0 if i == 1 else (i - 3)
                    _xx = xx_tc_stack[tc_slot] if i >= min_live_blk else None
                    mid = forward_kernels.add_and_norm(
                        blk, attn_out, norm_out=n2_stack[i].view(b, t, 512),
                        xx_out=_xx, out=mid_tc_stack[tc_slot].view(b, t, 512))
                else:
                    mid = forward_kernels.add_and_norm(blk, attn_out, norm_out=n2_stack[i].view(b, t, 512))
        if i >= 4 or i == 1:
            outputs[p + 'mlp.clean_mid'] = mid
        units = cut_mlp.INPUT_UNITS if i == 0 else 2048
        hidden = hid_stack[i].flatten()[:m * units].view(m, units)
        active = act_stack[i].flatten()[:m * units].view(m, units)
        reader, writer = weights[p + 'mlp.c_fc'][:units], weights[p + 'mlp.c_proj'][:, :units]
        if i == 0:
            delta = forward_kernels.word_mlp_forward(word_inputs, reader, writer, hidden, active, word_plan[2], save_hid=(min_live_blk == 0))
            b0_delta_word = delta
            mlp_out = delta.view(b, t, 512)
        else:
            if wait_evs is not None and cut_symm is not None:
                if i == 1 and min_live_blk <= 1:
                    cut_symm.wait_mlp_ready(1)
                elif i >= 5:
                    cut_symm.wait_mlp_ready(i)
            if route_gains_sq is not None and i == 5:
                forward_kernels.mlp_fc_act_cand(n2_stack[i], reader, hidden, active, cand5[0], route_gains_sq[1], _k_r5_fwd)
            elif route_gains_sq is not None and i in (6, 7):
                forward_kernels.mlp_fc_act_cand(n2_stack[i], reader, hidden, active, cand67[i - 6], route_gains_sq[i - 4], _k_late_fwd)
            else:
                forward_kernels.mlp_fc_act(n2_stack[i], reader, hidden, active, save_hid=(i >= (4 if (KEEP_B4_MLP_FRZ1 and min_live_blk == 5) else min_live_blk)))
            if wait_evs is not None and KEEP_B1_WRITER_LONG and min_live_blk >= 4 and i == 1 and cut_symm is not None:
                cut_symm.wait_b1_ready()
            mlp_out = F.linear(active.view(b, t, units), writer)
        if i == 1:
            x, blk2, blk3, blk, xn_bf16 = forward_kernels.fused_b1_b2_b3_mix_norm(
                mid, mlp_out, x0, model.resid_lambdas, model.x0_lambdas,
                n2_stack[4].view(b, t, 512), mid_tc_stack[1].view(b, t, 512), xx_tc_stack[1])
            outputs[p + 'mlp.clean_out'] = x
            blocks[2] = blk2
            outputs['transformer.h.2.mlp.clean_out'] = blk2
            blocks[3] = blk3
            outputs['transformer.h.3.mlp.clean_out'] = blk3
            inputs['transformer.h.3.attn.ve_gate'] = inputs['transformer.h.1.attn.ve_gate']
            outputs['transformer.h.3.attn.ve_gate'] = outputs['transformer.h.1.attn.ve_gate']
            xn_gate = None
        elif i == 0 and b1_tbl is not None:
            outputs[p + 'mlp.clean_out'] = mid
        elif i < L - 1:
            _b6_off_next = (i == 5 and B6_KEEP == 0)
            x, blk, xn_bf16, xn_gate = forward_kernels.add_out_and_mix_norm(
                mid, mlp_out, x0, model.resid_lambdas, model.x0_lambdas, i + 1, str(i + 1) in model.value_embeds,
                xn_out=(n2_stack[6].view(b, t, 512) if _b6_off_next else xn_stack[i + 1].view(b, t, 512)),
                word_slots=word_plan[1] if i == 0 else None,
                gate_squares=outputs['gate_squares'][i // 2] if i % 2 == 0 else None,
                blk_out=(mid_tc_stack[3].view(b, t, 512) if _b6_off_next else None),
                xx_out=(xx_tc_stack[3] if _b6_off_next else None))
            outputs[p + 'mlp.clean_out'] = x
        else:
            x, fn_bf16, ro_stats = forward_kernels.add_out_and_norm(mid, mlp_out)
            outputs[p + 'mlp.clean_out'] = x
    inputs['lm_head'] = fn_bf16
    inputs['lm_head_ro'] = ro_stats
    inputs['lm_head_bf16'] = fn_bf16
    if wait_evs is not None:
        torch.cuda.current_stream().wait_event(wait_evs[3])
    outputs['lm_head'] = F.linear(fn_bf16, weights['lm_head'])
    return (inputs, outputs, blocks, q_win, k_win, v_win, query_inv, key_inv, sq_win, lse_win,
            y_stack, n2_stack, hid_stack, act_stack)


class ForwardBuffers:
    def __init__(self, device, rows, length):
        heads = (1, rows, 8, length)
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
        self.qkv = torch.zeros((2, layers, rows * length, width), device=device, dtype=torch.bfloat16)
        self.raw = torch.zeros((layers * rows, length, width), device=device, dtype=torch.bfloat16)
        self.dots = torch.empty((4, rows, length, heads), device=device, dtype=torch.float32)
        long_heads = rows * heads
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
    def capture(self, x, y, chain_sigma=0.014, route_gains_sq=None, min_live_blk=0, wait_evs=None, cut_symm=None):
        """One forward (capture_forward) whose returns the estimate reads from here. y: the targets."""
        self.y = y
        self.batch, self.length = x.shape
        (self.inputs, self.outputs, self.blocks, self.q_win, self.k_win, self.v_win, self.query_inv, self.key_inv,
         self.sq_win, self.lse_win, self.y_stack, self.n2_stack, self.hid_stack,
         self.act_stack) = capture_forward(
            self.model, x, self.weights, self.compact_projection, self.word_plan, self.buffers,
            chain_sigma=chain_sigma, route_gains_sq=route_gains_sq, min_live_blk=min_live_blk,
            b1_tbl=getattr(self, 'b1_tbl', None), wait_evs=wait_evs, cut_symm=cut_symm)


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
    def __init__(self, model, settings, seed, rank, world, publication, route_sens=None):
        self.mlp_publication = publication
        self.route_sens = route_sens
        self._use_kv = False
        self._min_live_blk = 0
        self.model, self.s, self.world = model, settings, world
        self.capture = Capture(model)
        self.device = self.capture.device
        self.width = model.config.n_embd
        super().__init__(self.device, seed, rank)
        self.partner = RowGenerators(self.device, seed, rank)
        self.context_length = settings.model.sequence_len
        self.rank = rank
        self._side_stream = torch.cuda.Stream()
        self._tv_stream = torch.cuda.Stream()
        self.route_pair_stream = torch.cuda.Stream()
        self._rest_pack_stream = torch.cuda.Stream()
        self._lm_read_done = torch.cuda.Event()
        # the embedding tables' gradient sums, zeroed again at the end of every estimate (chain_gradients)
        self._dest5_buf = torch.zeros(model.config.vocab_size * (4 * self.width + 64),
                                      device=self.device, dtype=torch.float32)
        self._sources = [self]  # each estimated row's draw source (row 2 draws from the partner's generators)
        # Two lookups, each read by one gather per draw: a drawn bit as its sign (0 -> -1, 1 -> +1), and a drawn
        # readout class slot shifted by this rank ((slot + 4 * rank) mod 32).
        self._bit_sign = torch.tensor([-1.0, 1.0], device=self.device)
        self._rank_slot = (torch.arange(32, device=self.device) + 4 * rank) & 31
        self._zero_f32 = torch.zeros((), device=self.device, dtype=torch.float32)
    def draws(self, y):
        """Draw all readout/KV/QR/replay random fields and scales in 1 randint + 1 5-CTA Triton unpack kernel."""
        rows = len(self._sources)
        self._ix = None
        self._root6_axis = None
        ntok = y.numel()
        words = max(512, ntok // 8 + int(ntok > 4096))
        split2 = (rows == 2)
        if split2:
            raw0 = torch.randint(0, 1 << 30, (640,), dtype=torch.int32, device=self.device, generator=self._sources[0].generator)
            raw1 = torch.randint(0, 1 << 30, (640,), dtype=torch.int32, device=self.device, generator=self._sources[1].generator)
        else:
            raw0 = torch.randint(0, 1 << 30, (max(1280, rows * 32 + 8 + words),), dtype=torch.int32, device=self.device, generator=self._sources[0].generator)
            raw1 = raw0
        if self._use_kv:
            assert split2 or 32 * rows + 8 + words <= raw0.numel() - 32
            self._lag_draw = raw0[-32:]
        (self._frames_t, self._replay_draw,
         self._divisor, p_sc, l_sc) = query_sampling.unpack_cut_draws(
            raw0, raw1, y, rows, split2, words, self.world)
        self._product_scale = (p_sc, self._zero_f32)
        self._lm_scale = (l_sc, self._zero_f32)
    def mlp_tables_inline(self):
        names = [f'transformer.h.{i}.mlp.' for i in range(self.model.config.n_layer)]
        w_fc = [self._bf16_weights[p + 'c_fc'] for p in names]
        w_cp = [self._bf16_weights[p + 'c_proj'] for p in names]
        tc_cfcs = (w_fc[1], w_fc[4], w_fc[5], w_fc[6], w_fc[7])
        _mlp_min = 4 if (KEEP_B4_MLP_FRZ1 and self._min_live_blk == 5) else self._min_live_blk
        self._tc_wfc_pack, self._packed6, self._packed5, self._cproj_fp8 = cut_mlp.prepare_mlp_tables_fused(
            w_cp, tc_cfcs, self.cut_symm,
            min_live_blk=self._min_live_blk, mlp_min=_mlp_min, tc_mask=_tc_mask_for(self._min_live_blk))
        self._w_out_t = [None] * 8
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
        win_layers = (((5,), (7,)) if self._min_live_blk >= 5 else
                      (((4, 5), (7,)) if self._min_live_blk >= 4 else attention_wire.CUT_WINDOWS))
        items = [(model.window_sizes[layers[0]][0], layers) for layers in win_layers]
        origin = torch.cuda.current_stream()
        if not hasattr(self, '_context_streams'):
            self._context_streams = {window: torch.cuda.Stream() for window, _ in items}
            self._hub_ready = {window: torch.cuda.Event() for window, _ in items}
        for stream in self._context_streams.values():
            stream.wait_stream(origin)
        hub_operands = (*operands, *self._attn_writers_fp8)
        for window, layers in items:
            wi = int(layers[0] == 7)
            stream = self._context_streams[window]
            if self._min_live_blk >= 4 and wi == 0:
                _sl0 = 2 if self._min_live_blk >= 5 else 1
                q16, k16, v16 = (z[wi][_sl0:].view(-1, t, 64) for z in (d.q_win, d.k_win, d.v_win))
                query_inv, key_inv, sq, lse = (z[wi][_sl0:].view(-1, t) for z in (d.query_inv, d.key_inv, d.sq_win, d.lse_win))
            else:
                q16, k16, v16 = (z[wi].view(-1, t, 64) for z in (d.q_win, d.k_win, d.v_win))
                query_inv, key_inv, sq, lse = (z[wi].view(-1, t) for z in (d.query_inv, d.key_inv, d.sq_win, d.lse_win))
            for z in (*hub_operands, d.y_stack, q16, k16, v16, lse, sq):
                z.record_stream(stream)
            with torch.cuda.stream(stream):
                block7 = layers[0] == 7
                hubs = (self.receiver.hub, self.receiver.center) if block7 else None
                if not block7:
                    hub, center, hub_sq = moment_kernels.window_hubs(*hub_operands, layers, d.y_stack, rows, t,
                                                                  buffers=hubs, packed=False, emit_norm_sq=True, b6_keep=8)
                else:
                    hub, center, hub_sq = moment_kernels.window_hubs(*hub_operands, layers, d.y_stack, rows, t,
                                                                  buffers=hubs, packed=False, emit_norm_sq=True, keep=B7_KEEP)
                self._hub_ready[window].record(stream)
                active = slice(0 if (block7 or self._min_live_blk >= 4) else rows * model.config.n_head, None)
                strength = sq[active]
                group_s = sq[active]
                self._moment_inputs[window] = (q16, k16, v16, hub, query_inv, sq, hub_sq)
                self._query_strength[window] = strength
                self._query_group_s[window] = group_s
                work.append((window, layers, key_inv, lse, center))
                on_window(work[-1])
                for z in (hub, center, strength, group_s):
                    z.record_stream(origin)
                if hub_sq is not None:
                    hub_sq.record_stream(origin)
        return work
    def batched_key_scores_by_token(self, work, qkv, maps, seeds):
        """Write each active layer's query moments into columns [0, width) of the (layers, tokens, 2 width) buffer qkv
        (window group g's layers at maps[g]; seeds: one draw per (layer, row) for the sampled queries)."""
        d, model = self.capture, self.model
        h, t = model.config.n_head, d.length
        hd = self.width // h
        cos, sin = self.rope_tables(t, cols=hd // 2)
        w = self.width
        rows = d.batch
        by_row = qkv.view(-1, t, qkv.shape[-1])
        t46, t5, t7 = self.query_tiles
        for g, (window, layers, _, lse, center) in enumerate(work):
            q16, k16, v16, hub16, query_inv, sq, hub_sq = self._moment_inputs[window]
            first = 0 if (layers[0] == 7 or self._min_live_blk >= 4) else rows
            active = slice(first * h, None)
            is_b7 = (layers[0] == 7)
            if is_b7:
                query_sampling.pair_query_scores_madow_into(
                    q16[active], k16[active], v16[active], hub16[active],
                    query_inv[active], cos, sin, lse[active], center[active], by_row[:, :, :w], seeds,
                    maps[g][first:], window, rows, d.outputs['block_mass7'],
                    hub_sq=(hub_sq[active] if hub_sq is not None else None),
                    concentration=sq[active], pps_128=True, floor_mix=0.10,
                    tau7=1.0 / 20.0, pmin7=1.0 / 16.0, near_extra=0, b7_groups=B7_GROUPS, b7_sym44=B7_SYM44)
            else:
                bm_q = d.outputs['block_mass'][1:2] if self._min_live_blk >= 5 else d.outputs['block_mass'][:2]
                query_sampling.sample_query_scores_madow_into(
                    q16[active], k16[active], v16[active], hub16[active],
                    query_inv[active], cos, sin, lse[active], center[active], by_row[:, :, :w], seeds,
                    maps[g][first:], window, rows, bm_q.reshape(-1, t // 64, t // 64),
                    hub_sq=(hub_sq[active] if hub_sq is not None else None),
                    pps_128=False, floor_mix=0.10,
                    tau=1.0 / 20.0, pmin=1.0 / 16.0,
                    near_extra=0, tail_keep=8)
    def internals(self):
        d = self.capture
        layers = attention_wire.ACTIVE_ATTENTION_LAYERS
        layer_inputs = [d.inputs[f'transformer.h.{i}.attn.c_q'] for i in layers]
        writers = ([self._writer_credit[i] for i in layers], [d.inputs[f'transformer.h.{i}.attn.c_proj'] for i in layers],
                   [self.attention_layout.writers[i] for i in layers])
        attention_wire.write_attention(self._qkv, self._value_credit, layer_inputs, self._product_scale,
                                       self._packed, self.attention_layout.readers, writers,
                                       live=64 if d.compact_projection else 128, aux_stream=self._tv_stream, min_live_blk=self._min_live_blk, b6_keep=B6_KEEP, b7_groups=B7_GROUPS, b7_sym44=B7_SYM44)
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
        self._anvil = anvil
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
    def wide_step(self, x, y, batch_metadata, optimizer, loss_sum, refresh_rs=False, use_kv=False, min_live_blk=0, sync_tail=False):
        """Apply the Cut update, refreshing route sensitivities from published weights when scheduled."""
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
        self._pending_means_ev = getattr(self, '_means_done', None)
        self._means_done = None
        anvil = optimizer.optimizers[0]
        sc_s = anvil._sc_stream
        sc_s.wait_event(anvil._attn_done)
        sc_s.wait_event(anvil.mlp_publication.published)
        with torch.cuda.stream(sc_s):
            anvil._scalars.copy_(anvil.scalar_schedule[anvil.t])
            anvil._scalars_ready.record(sc_s)
        self._step_done.record()
        mode = (use_kv, min_live_blk) if (use_kv, min_live_blk) in self._wide_graphs else use_kv
        self._sl_pending = False
        if anvil.t in (4, 8) or anvil.t % 16 == 0:
            self._refresh_stream.wait_event(anvil._attn_done)
            self._refresh_stream.wait_event(anvil._lm_done)
            self._refresh_stream.wait_event(anvil._rest_done)
            with torch.cuda.stream(self._refresh_stream):
                anvil._self_logit_graph.replay()
                anvil._sl_done.record(self._refresh_stream)
            self._sl_pending = True
        with torch.cuda.stream(self._stage_stream):
            self._wide_graphs[mode].replay()
        self._r4_gram_pending = False
        _need_rs_bar = bool(refresh_rs) and self.route_sens is not None
        if _need_rs_bar:
            self._refresh_stream.wait_event(anvil._rest_done)
            self._refresh_stream.wait_event(anvil._attn_done)
            self._refresh_stream.wait_event(anvil.mlp_publication.published)
            self._refresh_stream.wait_event(anvil._lm_done)
            with torch.cuda.stream(self._refresh_stream):
                self.route_sens.run_staged()
                self._gram_ready.record(self._refresh_stream)
                self._refresh_done.record(self._refresh_stream)
            self._r4_gram_pending = True
        main.wait_stream(self._stage_stream)
        if _need_rs_bar:
            main.wait_event(self._refresh_done)
            self.route_sens.commit_staged()
        self._replay_done.record()
        # the update's early part, right after the replay is launched and before the host waits for it (the
        # generators' hand-off reads only their host-side Philox seed and offset)
        self._early = self.early_update(optimizer, need_bar5=(sync_tail or _need_rs_bar))
        if pairwise:
            for mine, theirs in zip(self.graph_generators(), partner.graph_generators()):
                mine.set_state(theirs.get_state())
        _next_t = anvil.t + 1
        _need_sl_bar = (_next_t in (4, 8) or _next_t % 16 == 0)
        self.update(optimizer, sync_tail=sync_tail, need_bar1=(sync_tail or _need_rs_bar or _need_sl_bar))
        # on the replay's stream, so after this replay and before the next; the main stream does not wait for it
        with torch.cuda.stream(self._stage_stream):
            torch.sum(self._wide_losses[mode], dim=(0, 1), out=loss_sum)
    def capture_pair_graph(self, x, y, warmup_stream=None, stage_modes=None):
        """Capture the estimate behind the publication and update events on random tokens.
        Restore both rows' generators and the default generator after warmup, capture and replay."""
        partner = self.partner
        self._wide_x, self._wide_y = x.clone(), y.clone()
        stage_rows = x.numel() // self.context_length
        self.capture.buffers = ForwardBuffers(x.device, stage_rows, self.context_length)
        self.receiver = ReceiverBuffers(x.device, self.model.config.n_layer, stage_rows, self.context_length,
                                        self.width, self.model.config.n_head)
        self.batch_metadata = torch.empty((1, 4, x.numel()), dtype=torch.int16, device=x.device)
        forward_kernels.plans(x.unsqueeze(0), self.batch_metadata)
        self.batch_metadata = self.batch_metadata[0]
        self.capture.sorted_pos = self.batch_metadata[0]
        self.capture.word_plan = self.batch_metadata[1:]
        generators = self.graph_generators() + partner.graph_generators()
        states = [g.get_state() for g in generators]
        default_state = torch.cuda.get_rng_state()
        def restore_rng():
            for generator, state in zip(generators, states):
                generator.set_state(state)
            torch.cuda.set_rng_state(default_state)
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
            for mode_key in modes:
                if isinstance(mode_key, tuple):
                    use_kv, min_live_blk = mode_key[0], int(mode_key[1])
                else:
                    use_kv, min_live_blk = bool(mode_key), 0
                self._use_kv = use_kv
                self._min_live_blk = min_live_blk
                restore_rng()
                dist.barrier()
                with torch.cuda.stream(side):
                    for _ in range(3):
                        self.draws(self._wide_y)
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
                    self.estimate(self._wide_x, self._wide_y)
                attention_wire.flush_pending_tables()
                if pool is None:
                    pool = graph.pool()
                self._wide_graphs[mode_key] = graph
                self._wide_losses[mode_key] = self.capture.clean_loss
        finally:
            self._use_kv = False
            self._min_live_blk = 0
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
    def early_update(self, optimizer, need_bar5: bool = False):
        """Launch decoupled lm_head (bar3) at _lm_ready AND MLP V5 + idle-rank head-metric offload (bar4..bar5) at _early_ready."""
        anvil = optimizer.optimizers[0]
        _mev = getattr(self, '_pending_means_ev', None)
        step_after = anvil.t + 1
        is_hm = (step_after in (1, 2, 4, 8, 16) or step_after % 16 == 0)
        lm_stream = self._lm_stream = getattr(self, '_lm_stream', None) or torch.cuda.Stream(priority=PREFETCH_PRIORITY)
        lm_stream.wait_event(self._lm_ready)
        if _mev is not None:
            lm_stream.wait_event(_mev)
        if getattr(self, '_r4_gram_pending', False):
            lm_stream.wait_event(self._gram_ready)
        if getattr(self, '_sl_pending', False):
            lm_stream.wait_event(anvil._sl_done)
        with torch.cuda.stream(lm_stream):
            if getattr(anvil, '_hm_wait_pending', False):
                anvil.cut_symm.wait_hm_ready()
                anvil._hm_wait_pending = False
            anvil._lm_v5_graph.replay()
            if is_hm:
                anvil._hm_local_cov_graph.replay()
            anvil._lm_done.record(lm_stream)
        stream = self._early_stream = getattr(self, '_early_stream', None) or torch.cuda.Stream(priority=PREFETCH_PRIORITY)
        stream.wait_event(self._early_ready)
        stream.wait_event(anvil._scalars_ready)
        if is_hm:
            stream.wait_event(anvil._lm_done)
        if _mev is not None:
            stream.wait_event(_mev)
        if getattr(self, '_r4_gram_pending', False):
            stream.wait_event(self._gram_ready)
            self._r4_gram_pending = False
        _is_vo_ref = (step_after in (1, 2, 4, 8, 16) or step_after % 32 == 0)
        _do_bar5 = need_bar5 or _is_vo_ref
        with torch.cuda.stream(stream):
            if not is_hm:
                (anvil._mlp_frozen1_graph if anvil.t >= FREEZE_STEP1 else (anvil._mlp_frozen0_graph if anvil.t >= FREEZE_STEP0 else (anvil._mlp_b0frz_graph if anvil.t >= B0_FREEZE_STEP else anvil._mlp_v4_graph))).replay()
                if _do_bar5:
                    anvil._bar5_graph.replay()
            else:
                anvil._bar4_graph.replay()
                if self.rank == 3:
                    anvil._bar4_hm_ev.record(stream)
                if self.rank not in (2, 3):
                    _fmax = (FREEZE_MAX_BLOCK0 if KEEP_B4_MLP_FRZ1 else FREEZE_MAX_BLOCK1) if anvil.t >= FREEZE_STEP1 else (FREEZE_MAX_BLOCK0 if anvil.t >= FREEZE_STEP0 else (0 if anvil.t >= B0_FREEZE_STEP else -1))
                    if self.rank > _fmax:
                        anvil._mlp_work_graph.replay()
                    elif KEEP_B1_WRITER_LONG and anvil.t >= FREEZE_STEP0 and self.rank == 1:
                        anvil._mlp_b1_wo_graph.replay()
                if _do_bar5:
                    anvil._bar5_graph.replay()
            anvil.mlp_publication.published.record(stream)
        if is_hm:
            if self.rank == 3:
                hm_s = anvil._hm_stream
                hm_s.wait_event(anvil._bar4_hm_ev)
                with torch.cuda.stream(hm_s):
                    anvil._hm_rank3_async_graph.replay()
                    anvil._hm_done.record(hm_s)
                anvil._hm_pending = True
            anvil._hm_wait_pending = True
        rest_stream = self._rest_stream = getattr(self, '_rest_stream', None) or torch.cuda.Stream(priority=PREFETCH_PRIORITY)
        rest_stream.wait_event(self._rest_ready)
        rest_stream.wait_event(anvil._lm_done)
        if anvil._vo_refresh_pending:
            rest_stream.wait_event(anvil._vo_refresh_done)
        if _mev is not None:
            rest_stream.wait_event(_mev)
        if getattr(self, '_sl_pending', False):
            rest_stream.wait_event(anvil._sl_done)
        with torch.cuda.stream(rest_stream):
            (anvil._rest_frz1_graph if anvil.t >= FREEZE_STEP1 else anvil._rest_v5_graph).replay()
            anvil._rest_done.record(rest_stream)
        self._last_upd_streams = (stream, lm_stream, rest_stream)
        return (stream, lm_stream, rest_stream)
    def update(self, optimizer, sync_tail: bool = False, need_bar1: bool = False):
        (early, lm_stream, rest_stream), self._early = self._early, None
        anvil = optimizer.optimizers[0]
        main = torch.cuda.current_stream()
        attn_s = anvil._attn_stream
        if getattr(self, '_attn_ready', None) is not None:
            attn_s.wait_event(self._attn_ready)
        else:
            attn_s.wait_stream(main)
        attn_s.wait_event(anvil._scalars_ready)
        if anvil._vo_refresh_pending:
            attn_s.wait_event(anvil._vo_refresh_done)
            anvil._vo_refresh_pending = False
        _mev = getattr(self, '_pending_means_ev', None)
        if _mev is not None:
            self._pending_means_ev = None
            attn_s.wait_event(_mev)
        if getattr(self, '_sl_pending', False):
            self._sl_pending = False
            attn_s.wait_event(anvil._sl_done)
        with torch.cuda.stream(attn_s):
            (anvil._post_frozen1_graph if anvil.t >= FREEZE_STEP1 else (anvil._post_frozen0_graph if anvil.t >= FREEZE_STEP0 else anvil._post_est_graph)).replay()
            if need_bar1:
                anvil._bar1_graph.replay()
            anvil._attn_done.record(attn_s)
        anvil.t += 1
        _vo_frz = FREEZE_MAX_BLOCK1 if anvil.t >= FREEZE_STEP1 else (FREEZE_MAX_BLOCK0 if anvil.t >= FREEZE_STEP0 else -1)
        if (anvil._lag_refresh_graph is not None and anvil._lag_blk > _vo_frz
                and (anvil.t in (1, 2, 4, 8) or anvil.t % 16 == 0)):
            with torch.cuda.stream(attn_s):
                anvil._lag_refresh_graph.replay()
        if anvil._vo_refresh_graph is not None and anvil.vo_blk > _vo_frz and (anvil.t in (1, 2, 4, 8, 16) or anvil.t % 32 == 0):
            rs = anvil._vo_refresh_stream
            rs.wait_stream(attn_s)
            rs.wait_event(anvil.mlp_publication.published)
            rs.wait_event(anvil._rest_done)
            with torch.cuda.stream(rs):
                anvil._vo_refresh_graph.replay()
                anvil._vo_refresh_done.record(rs)
            anvil._vo_refresh_pending = True
        if sync_tail:
            main.wait_stream(lm_stream)
            main.wait_stream(attn_s)
            main.wait_stream(early)
            main.wait_stream(rest_stream)
            if getattr(anvil, '_hm_pending', False):
                main.wait_event(anvil._hm_done)
                anvil._hm_pending = False
    def fused_descending_key_values(self, chain, g_top, x0, outs, after_keyscan, after_scan, arc_box=None, use_tc4=True):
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
        if len(self._sources) == 2:
            query_seeds = torch.stack([
                torch.randint(0, 2**31 - 1, (L, contexts_per_row), dtype=torch.int32, device=self.device,
                              generator=owner.query_generator)
                for owner in self._sources], 1).flatten()
        else:
            query_seeds = torch.randint(0, 2**31 - 1, (L * rows,), dtype=torch.int32, device=self.device,
                                        generator=self.query_generator)
        def launch_window(item):  # each window's query plan & moments run directly on its own context stream
            window, layers, *_ = item
            stream = torch.cuda.current_stream()
            mapping = self.layer_map([i * rows + r for i in layers for r in range(rows)])
            maps.append(mapping)
            mapping.record_stream(main)
            for z in (qkv, mapping, query_seeds, d.inputs['transformer.wte'], *item[2:],
                      *self._moment_inputs[window], self._query_strength[window], self._query_group_s[window], d.outputs['far_mass'], d.outputs['block_mass'], d.outputs['block_mass7']):
                if z is not None:
                    z.record_stream(stream)
            self.batched_key_scores_by_token([item], qkv[0], [mapping], query_seeds)
        work = self.batched_key_contexts(chain['operands'], launch_window)
        key_scan = receiver_tiles.key_values_into
        gate_args = receiver_tiles.gate_dot_arguments(d, self.receiver.dots)
        self._gate_dots = gate_args[1]
        packed = self.receiver.raw
        key_options = dict(gate_args=gate_args, packed=packed, batch_rows=rows, receiver_seeds=self._replay_draw)
        cos, sin = self.rope_tables(t)
        key_out = qkv[1].view(L * rows, t, stored_width)
        tv_ks = self._tv_stream
        w1_k, l1_k, ki1_k, lse1_k, cen1_k = work[1]
        q16_1k, k16_1k, v16_1k, hub16_1k, _, _, hub_sq_1k = self._moment_inputs[w1_k]
        _is_frz1 = (self._min_live_blk >= 5)
        _tau = 1.0 / 20.0
        _pmin = 1.0 / 16.0
        tv_ks.wait_stream(main)
        for z in (q16_1k, k16_1k, ki1_k, lse1_k, v16_1k, hub16_1k, hub_sq_1k, cen1_k, cos, sin,
                  key_out, maps[1], packed, self._replay_draw, d.outputs['block_mass7'], *gate_args[0], gate_args[1], gate_args[2]):
            z.record_stream(tv_ks)
        _use_b7_g4 = B7_SYM44 and (rows * t >= 8192)
        with torch.cuda.stream(tv_ks):
            tv_ks.wait_event(self._hub_ready[w1_k])
            if _use_b7_g4:
                sched_b7 = receiver_tiles.build_madow_schedule_cut_b7_g4(
                    d.outputs['block_mass7'], self._replay_draw, maps[1], rows, t, w1_k,
                    madow_tau=_tau, madow_pmin=_pmin, hub_sq=hub_sq_1k, near_tiles=1)
                receiver_tiles.key_values_b7_g4_into(
                    q16_1k, k16_1k, ki1_k, lse1_k, v16_1k, hub16_1k, cen1_k, cos, sin,
                    w1_k, s.key_sigma, h, key_out, maps[1], packed, rows, gate_args, sched_b7)
            else:
                sched_b7 = receiver_tiles.build_madow_schedule_cut(
                    d.outputs['block_mass7'], None, self._replay_draw, maps[1], rows * B7_KEEP, 0, rows, h, t, w1_k,
                    is_b7=True, madow_tau=_tau, madow_pmin=_pmin, hub_sq=hub_sq_1k,
                    tail_start=0, tail_keep=B7_KEEP, b7_groups=B7_GROUPS, min_layer=7, near_tiles=1, near_b6=1, b7_sym44=B7_SYM44)
                key_scan(q16_1k, k16_1k, ki1_k, lse1_k, v16_1k, hub16_1k, cen1_k, cos, sin,
                         w1_k, s.key_sigma, h, key_out, maps[1], keep=8,
                         skip_first_keys=False, has_l1=False, b1_pack=None,
                         schedule=sched_b7, tail_keep=B7_KEEP, **key_options)
        w0_k, l0_k, ki0_k, lse0_k, cen0_k = work[0]
        _has_l1 = (1 in l0_k)
        _l1_h = (rows * h) if (_has_l1 and (self._min_live_blk <= 1 or w0_k < t)) else 0
        _h_tot_w0 = len(l0_k) * rows * h
        _n_cta_w0 = _h_tot_w0 - _l1_h
        main.wait_event(self._hub_ready[w0_k])
        q16_0k, k16_0k, v16_0k, hub16_0k, _, _, hub_sq_0k = self._moment_inputs[w0_k]
        hub_sq_w0 = hub_sq_0k[_l1_h:]
        sched_w0 = receiver_tiles.build_madow_schedule_cut(
            d.outputs['block_mass'], None, self._replay_draw, maps[0], _n_cta_w0, _l1_h, rows, h, t, w0_k,
            is_b7=False, madow_tau=_tau, madow_pmin=_pmin, hub_sq=hub_sq_w0,
            tail_start=_h_tot_w0, tail_keep=8,
            min_layer=(5 if _is_frz1 else 4), near_tiles=1, near_b6=1,
            )
        _b1t = getattr(d, 'b1_tbl', None)
        _b1p = (_b1t, *d.outputs['b1_exact_pack'], d.lse_win[0][0]) if _b1t is not None else None
        key_scan(q16_0k, k16_0k, ki0_k, lse0_k, v16_0k, hub16_0k, cen0_k, cos, sin,
                 w0_k, s.key_sigma, h, key_out, maps[0], keep=8,
                 skip_first_keys=(self._min_live_blk <= 1), has_l1=_has_l1,
                 b1_pack=_b1p, schedule=sched_w0, tail_keep=8, **key_options)
        main.wait_stream(tv_ks)
        after_keyscan()
        ve_layers = [i for i in range(L) if has_ve(i, L)]
        gates = attention_wire.probe_gate_inputs(
            [d.blocks[i] for i in ve_layers],
            [model.transformer.h[i].attn.ve_gate.weight for i in ve_layers], self._gate_dots, d.outputs['gate_squares'],
            start_slot=2 if self._min_live_blk >= 4 else 0)
        raw = packed.view(L, rows * t, self.width)
        c_vs_buf = torch.empty((L - 1, rows * t, self.width), device=self.device, dtype=torch.bfloat16)
        tv_stream = self._tv_stream
        tv_stream.wait_stream(main)
        for z in (raw, self._reader_bf16_view, c_vs_buf):
            z.record_stream(tv_stream)
        if self._min_live_blk >= 5:
            with torch.cuda.stream(tv_stream):
                torch.mm(raw[7], self._reader_bf16_view[6], out=c_vs_buf[6])
            torch.mm(raw[5], self._reader_bf16_view[4], out=c_vs_buf[4])
        elif self._min_live_blk >= 4:
            with torch.cuda.stream(tv_stream):
                torch.mm(raw[7], self._reader_bf16_view[6], out=c_vs_buf[6])
            torch.bmm(raw[4:6], self._reader_bf16_view[3:5], out=c_vs_buf[3:5])
        else:
            with torch.cuda.stream(tv_stream):
                torch.mm(raw[1], self._reader_bf16_view[0], out=c_vs_buf[0])
                torch.mm(raw[7], self._reader_bf16_view[6], out=c_vs_buf[6])
            torch.bmm(raw[4:6], self._reader_bf16_view[3:5], out=c_vs_buf[3:5])
        main.wait_stream(tv_stream)
        c_vs_buf.record_stream(main)
        c_vs = c_vs_buf.unbind(0)
        args = (gates, [d.blocks[i] for i in range(L)], c_vs,
                model.resid_lambdas.float(), x0, outs)
        av_all, av7_full, arc_ready = arc_box[0]
        if arc_ready is not None:
            main.wait_event(arc_ready)
            av_all.record_stream(main); av7_full.record_stream(main)
        _c5_scan = chain[5] if self._min_live_blk >= 5 else g_top
        _c6_scan = chain[6] if self._min_live_blk >= 5 else g_top
        prepared, path = scan_operands.run_tc(
            *args, (chain[4], _c5_scan, _c6_scan), (chain['credit7'] if self._min_live_blk >= 5 else g_top), model.x0_lambdas,
            av_all, av7_full, c5=chain.get('c5'),
            use_tc4=(self._min_live_blk < 5), min_layer=(0 if self._min_live_blk <= 1 else self._min_live_blk),
            c5_slice=chain.get('c5_slice'), tc_mask=_tc_mask_for(self._min_live_blk),
            keep_b4_mlp=KEEP_B4_MLP_FRZ1, skip_ve1=(self._min_live_blk >= 5), b6_attn_off=(B6_KEEP == 0))
        after_scan(prepared, path)
        w = self.width
        ids = d.inputs['transformer.wte']
        ve_gates = [d.outputs[f'transformer.h.{i}.attn.ve_gate'] for i in ve_layers]
        ve_gates_stack = torch.stack(ve_gates)
        lexical = (ve_gates_stack, ids, self._dest5_buf)
        self._ve_gate_outs = ve_gates
        value_out = packed[rows:]
        if self._min_live_blk < 5:
            proj1 = torch.empty((rows * t, w), device=self.device, dtype=torch.bfloat16)
            window1, layers1, _, lse1, _ = work[1]
            window0, layers0, _, lse0, _ = work[0]
            q16_1, k16_1 = self._moment_inputs[window1][:2]
            q16_0, k16_0 = self._moment_inputs[window0][:2]
            s4, s5 = (1, 2) if self._min_live_blk <= 1 else (0, 1)
            tv_stream = self._tv_stream
            tv_stream.wait_stream(main)
            _b1t = getattr(d, 'b1_tbl', None)
            _b1_in = self._m1_out_tc if self._min_live_blk >= 4 else self._writer_credit[1]
            if self._min_live_blk >= 4:
                map_b1 = self.layer_map([1 * rows + r for r in range(rows)])
            else:
                assert layers1[0] == 7 and layers0[0] == 1
                map_b1 = maps[0][:rows]
            _b1_tensors = (d.outputs['b1_exact_pack'][0], d.outputs['b1_exact_pack'][1], d.lse_win[0][0]) if _b1t is not None else (d.q_win[0][0], d.k_win[0][0], d.lse_win[0][0])
            for z in (self._mid_bf_tc, proj1, _b1_in, self._terminal_writers, map_b1,
                      q16_1, k16_1, lse1, q16_0, k16_0, lse0, value_out, maps[1], maps[0],
                      ve_gates_stack, ids, self._dest5_buf, packed, self._replay_draw, *_b1_tensors):
                z.record_stream(tv_stream)
            with torch.cuda.stream(tv_stream):
                proj7 = torch.mm(self._mid_bf_tc[7], self._terminal_writers[7])
                token_value.transport_dense_single(
                    q16_1, k16_1, lse1,
                    proj7.view(rows, t, w), min(window1, 256), value_out, maps[1],
                    lexical=None, keep=B7_KEEP, batch_rows=rows, receiver_seeds=self._replay_draw, ht_mode=0, pair_qk=True, b7_g4=_use_b7_g4)
                if self._min_live_blk < 5:
                    torch.mm(_b1_in, self._terminal_writers[1], out=proj1)
                    assert _b1t is not None
                    _b1_a, _b1_flg = d.outputs['b1_exact_pack']
                    b1_toeplitz.b1_toeplitz_tv_exact(
                        proj1.view(rows, t, w), _b1t, _b1_a, _b1_flg, d.lse_win[0][0],
                        value_out, map_b1, lexical=lexical, write_out=(self._min_live_blk < 4))
            proj45 = torch.bmm(self._mid_bf_tc[4:6], self._terminal_writers[4:6])
            assert min(window0, 256) == 256
            token_value.transport_dense_w256_fused(
                q16_0[s4 * rows * h:(s5 + 1) * rows * h],
                k16_0[s4 * rows * h:(s5 + 1) * rows * h],
                lse0[s4 * rows * h:(s5 + 1) * rows * h],
                proj45.view(2, rows, t, w),
                value_out, maps[0][s4 * rows:(s5 + 1) * rows], rows, group=2, tail_keep=8)
            main.wait_stream(tv_stream)
        token_value.scatter_raw_lexical_57(packed, ve_gates_stack, ids, self._dest5_buf, b7_keep=B7_KEEP, sorted_pos=d.sorted_pos)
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
            normalized=cap.inputs['lm_head'], weight_f32=self._bf16_weights['lm_head'],
            need_kv_v3=bool(self._use_kv), bf16_credit=True, need_r4=False,
            replay_tokens=(self.kv_context_range(cap)[1] if self._use_kv else None))
        return clean_loss.view(cap.y.shape), head.view(*cap.y.shape, -1), derivative
    def kv_context_range(self, d):
        if d.batch == 8 and d.length == 1024:
            take = int(self._use_kv)
            start = 0
        else:
            take = 2 if d.length == 2048 else 4
            start = (self.rank % (d.batch // take)) * take
        return slice(start, start + take), slice(start * d.length, (start + take) * d.length)

    def chain_credits(self, late_routes, r5_routes, prepare_from, g_top, rstream_pack, kv_early_pack=None):
        """Measure routed Atom Root-7/6/5 credits and Block-5 Q/K tangent-panel carry."""
        model, s = self.model, self.s
        lam_r, lam_0 = model.resid_lambdas.float(), model.x0_lambdas.float()
        d = self.capture
        moments = self._head_moments
        if len(self._fused_readout_pack) == 7:
            _, _, meta6, v8b0, v8b1, ro_nu_pack, plane = self._fused_readout_pack
        else:
            _, _, meta6, v8b0, v8b1 = self._fused_readout_pack
            ro_nu_pack, plane = None, None
        n = d.inputs['transformer.wte'].numel()
        main = torch.cuda.current_stream()

        # Launch Block-5 Q/K tangent-panel replay on _side_stream.
        c5 = None
        c5_slice = None
        if kv_early_pack is not None:
            side = self._side_stream
            side.wait_stream(main)
            for z in (*plane, ro_nu_pack, lam_r, self._lag_draw):
                z.record_stream(side)
            wqk5, cos5, sin5, probes, raw_q, key, reg = kv_early_pack
            for z in (d.q_win[0][2], d.k_win[0][2], d.v_win[0][2], d.lse_win[0][2], d.y_stack[5]):
                z.record_stream(side)
            with torch.cuda.stream(side):
                ctx, tok = self.kv_context_range(d)
                c5_part = tangent_panel.replay(
                    raw_q, wqk5, key, d.v_win[0][2][ctx],
                    d.lse_win[0][2][ctx], d.y_stack[5].view(d.batch, d.length, 8, 64)[ctx],
                    reg, cos5, sin5, probes, plane, ro_nu_pack[:, tok], lam_r[6] * lam_r[7],
                    k_gain=(2.0 if d.batch == 8 else 1.5), q_gain=(4.0 / 3.0 if d.batch == 8 else 1.0),
                    lag_draw=self._lag_draw, near=3, slots=4, block=32)
                c5 = c5_part
                c5_slice = (tok.start, tok.stop) if c5_part.shape[0] < n else None

        route_stream = self.route_pair_stream
        main.wait_stream(route_stream)
        step6, v8a, v8m, sq5, sq6, sq7, sunit, attn_writers_fp8 = rstream_pack
        self._attn_writers_fp8 = attn_writers_fp8
        for tensor in (*late_routes, *r5_routes, step6, v8m, sq5, sq6, sq7, *attn_writers_fp8,
                       *self._tc_wfc_pack, *self._cproj_fp8, *self._packed6, *self._packed5,
                       *(t for t in self._w_out_t if t is not None)):
            if isinstance(tensor, torch.Tensor):
                tensor.record_stream(main)
        routes = [(None, None)] * prepare_from + list(zip(late_routes[0].unbind(0), late_routes[1].unbind(0)))
        mid_tc = d.outputs['mid_tc_stack']
        x_last_bf = d.outputs[f'transformer.h.{model.config.n_layer - 1}.mlp.clean_out'].flatten(0, 1)
        r5_pre = (x_last_bf, mid_tc[4], self._bf16_weights['lm_head'], moments[2], d.y.reshape(-1), sq5, sq6, sq7)

        beta67, rad67, beta5, rad5, f5_f8, f6_f8, fb_f8, sc9 = atom_root5.compute_atom_betas_r65(
            self._packed6, self._packed5,
            self._tc_wfc_pack[2][2], self._tc_wfc_pack[2][3], self._tc_wfc_pack[2][4],
            r5_routes[0][0], r5_routes[1][0],
            routes[6][0], routes[6][1], lam_r[6], lam_r[7],
            routes[7][0], routes[7][1],
            moments[4], meta6, r5_pre,
            chain_sigma=s.chain_sigma, s_mult_r6=0.175, s_mult_r5=0.175)
        has_c5 = (c5 is not None)
        need_out76 = (self._min_live_blk >= 5)
        if has_c5 and c5_slice is None:
            main.wait_stream(side)
            c5.record_stream(main)
            credit7, credit6, credit5, embedding, shared_op, attn_sc, mlp_sc, _ = atom_decode_carry.decode_and_carry_hi_nofwht(
                beta67, rad67, beta5, rad5,
                r5_routes[0][0], routes[6][0], routes[7][0],
                f5_f8, f6_f8, fb_f8, sc9,
                mid_tc[2], mid_tc[3], mid_tc[4], g_top,
                lam_r, lam_0,
                br=8, nw=2, has_c5=True, c5_full=c5, emb_bf16=True,
                store_out76=need_out76, store_out5_mode=(2 if need_out76 else 0))
        else:
            o5_mode = 2 if need_out76 else (1 if has_c5 else 0)
            credit7, credit6, credit5, embedding, shared_op, attn_sc, mlp_sc, emb_hi = atom_decode_carry.decode_and_carry_hi_nofwht(
                beta67, rad67, beta5, rad5,
                r5_routes[0][0], routes[6][0], routes[7][0],
                f5_f8, f6_f8, fb_f8, sc9,
                mid_tc[2], mid_tc[3], mid_tc[4], g_top,
                lam_r, lam_0,
                br=8, nw=2, has_c5=has_c5, c5_slice=c5_slice,
                skip_b4_ops=(self._min_live_blk >= 5), emb_bf16=True,
                store_out76=need_out76, store_out5_mode=o5_mode)
            if has_c5:
                main.wait_stream(side)
                c5.record_stream(main)
                atom_decode_carry.finish_carry_c5_tail_nofwht(
                    credit5, c5, emb_hi, lam_r, lam_0,
                    embedding, shared_op, attn_sc, mlp_sc,
                    c5_slice=c5_slice, br=2, nw=2, emb_bf16=True, compact_out5=(o5_mode == 1))
        out = {4: None, 5: credit5, 6: credit6, 7: credit7, 'credit7': credit7,
               'operands': (shared_op[:4], attn_sc), 'mlp_operands': (shared_op, mlp_sc),
               'emb': embedding}
        if has_c5:
            out['c5'] = c5
            out['c5_slice'] = c5_slice
        return out
    def estimate(self, x, y):
        d, model = self.capture, self.model
        x, y = x.view(-1, self.context_length), y.view(-1, self.context_length)
        _wevs = (self._anvil._rest_done, self._anvil._attn_done, self.mlp_publication.published, self._anvil._lm_done) if hasattr(self, '_anvil') else None
        d.capture(x, y, route_gains_sq=self.route_sens.gains_sq, min_live_blk=self._min_live_blk, wait_evs=_wevs, cut_symm=getattr(self, 'cut_symm', None))
        L = model.config.n_layer
        yf = y.flatten()
        x0 = d.outputs['x0'].flatten(0, 1)
        mids = [None if i < 4 else d.outputs[f'transformer.h.{i}.mlp.clean_mid'].flatten(0, 1) for i in range(L)]
        outs = [d.outputs[f'transformer.h.{i}.mlp.clean_out'].flatten(0, 1) for i in range(L)]
        prepare_from = 6
        main = torch.cuda.current_stream()
        kv_early_pack = None
        if self._use_kv:
            cos_t, sin_t = self.rope_tables(d.length, cols=32)
            side = self._side_stream
            side.wait_stream(main)
            blk5 = d.blocks[5]
            w_qk5 = self._bf16_weights['transformer.h.5.attn.qkv'][:1024]
            w_o5 = self._bf16_weights['transformer.h.5.attn.c_proj']
            for z in (cos_t, sin_t, blk5, w_qk5, w_o5):
                z.record_stream(side)
            with torch.cuda.stream(side):
                ctx, tok = self.kv_context_range(d)
                probes, reg = tangent_panel.prepare(w_o5, 0.0625, blk5[ctx])
                self._lm_read_done.record(side)
                raw_q, raw_k = tangent_panel.raw_images(blk5[ctx], w_qk5, cos_t, sin_t)
                kv_early_pack = w_qk5, cos_t, sin_t, probes, raw_q, raw_k, reg
        rstream = self.route_pair_stream
        rstream.wait_stream(main)
        cand5, cand67 = d.outputs['route_cands']
        for z in (d.hid_stack, d.act_stack, d.n2_stack, cand5, cand67, mids[4], mids[5], mids[6], mids[7], self._terminal_writers, self.route_sens.gains, self.route_sens.inv_gains_sq):
            z.record_stream(rstream)
        step6, v8a, v8m, sq5, sq6, sq7, sunit = d.outputs['m567_pack']
        for _li in range(L):
            self._bf16_weights[f'transformer.h.{_li}.mlp.c_fc'].record_stream(rstream)
            self._bf16_weights[f'transformer.h.{_li}.mlp.c_proj'].record_stream(rstream)
        if self._root6_axis is not None:
            self._root6_axis.record_stream(rstream)
        with torch.cuda.stream(rstream):
            self.mlp_tables_inline()
            late_routes, r5_routes = route_prepare.prepare_routes_fused_3L(
                cand67, d.hid_stack[prepare_from:], self.route_sens.inv_gains_sq[2:4], d.act_stack[prepare_from:],
                cand5, d.hid_stack[5:6], self.route_sens.inv_gains_sq[1:2], d.act_stack[5:6])
            attn_writers_fp8 = moment_kernels.prepare_writers_fp8(self._terminal_writers[1:], live3=0, min_live_blk=self._min_live_blk, skip_b6=(B6_KEEP == 0))
            _mlp_min_n2 = 4 if (KEEP_B4_MLP_FRZ1 and self._min_live_blk == 5) else self._min_live_blk
            n2_f8_t = attention_wire.prepare_n2_5L_e4m3_t(d.n2_stack, min_live_blk=_mlp_min_n2)
        rstream_pack = (step6, v8a, v8m, sq5, sq6, sq7, sunit, attn_writers_fp8)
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
            rest_pack.wait_event(self._lm_read_done)
        chain = self.chain_credits(late_routes, r5_routes, prepare_from, g_top, rstream_pack, kv_early_pack=kv_early_pack)
        self._n2_f8_t_cur = n2_f8_t
        self._cur_routes567 = (r5_routes[0][0], late_routes[0][0], late_routes[0][1])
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
        if getattr(self, '_lm_ready', None) is not None:
            self._lm_ready.record(rest_pack)
        _wte_w = model.transformer.wte.weight
        for z in (d.inputs['transformer.wte'], d.word_plan, d.sorted_pos, chain['emb'], self._dest5_buf, self._divisor, self._packed, _wte_w):
            z.record_stream(rest_pack)
        with torch.cuda.stream(rest_pack):
            self.attention_layout.scatter_wte_only(
                d.inputs['transformer.wte'], chain['emb'], self._dest5_buf, None, None, word_plan=d.word_plan, sorted_pos=d.sorted_pos)
            _wte_n = 4096 * 512
            _ve_n = self._dest5_buf.numel() - _wte_n
            atom_decode_carry.wte_fwht_probe_pack(
                self._dest5_buf[_ve_n:], _wte_w,
                self._packed[self.attention_layout.table_offset + _ve_n:],
                self._divisor, self.s.chain_sigma)
        if not hasattr(self, '_arc_stream'):
            self._arc_stream = torch.cuda.Stream(device=self.device)
        arc_s = self._arc_stream
        arc_box = []
        ve_part_box = []

        r5_idx, r6_idx, r7_idx = self._cur_routes567

        def after_keyscan():  # Fused cc_e5m2+cx_part in hidden_credits -> 1-launch FP8 TMA WGMMA on _arc_stream!
            m_tok = d.hid_stack.shape[1]
            mid_tc_stack = d.outputs['mid_tc_stack']
            xx_tc_stack = d.outputs['xx_tc_stack']
            wfc_f8_t, wfc_sc, rr_stack = self._tc_wfc_pack
            wfc7_bf16 = self._bf16_weights['transformer.h.7.mlp.c_fc']
            tc_mask_cur = _tc_mask_for(self._min_live_blk)
            slot_off_ak = 3 if self._min_live_blk >= 6 else (2 if self._min_live_blk >= 5 else (1 if self._min_live_blk >= 4 else 0))
            eff_tc_mask = tc_mask_cur & (((1 << 5) - 1) ^ ((1 << slot_off_ak) - 1))
            if not (self._min_live_blk < 5):
                eff_tc_mask &= ~2
            need_tc = (eff_tc_mask != 0)
            cc_f8 = torch.empty((5, m_tok, 2048), device=self.device, dtype=torch.float8_e5m2) if need_tc else None
            cx_part = torch.empty((5, m_tok, 16), device=self.device, dtype=torch.float32) if need_tc else None
            hc_done = torch.cuda.Event() if need_tc else None
            rstream.wait_stream(main)
            for z in (d.hid_stack, *chain['mlp_operands'], lam_r, *self._cproj_fp8, d.word_plan[1],
                      d.act_stack[0], d.n2_stack, *self._product_scale, self._early_wire,
                      xx_tc_stack, rr_stack):
                z.record_stream(rstream)
            if need_tc:
                cc_f8.record_stream(rstream); cx_part.record_stream(rstream)
            mlp_min = 4 if (KEEP_B4_MLP_FRZ1 and self._min_live_blk == 5) else self._min_live_blk
            with torch.cuda.stream(rstream):
                fc0, fc_e5m2_t = cut_mlp.hidden_credits_e5m2_t(
                    d.hid_stack, *chain['mlp_operands'], lam_r, *self._cproj_fp8,
                    word_slots=d.word_plan[1], token_activations=d.act_stack[0],
                    tc_fused=((cc_f8, xx_tc_stack, rr_stack, cx_part, self._min_live_blk < 5) if need_tc else None),
                    min_live_blk=mlp_min, tc_mask=tc_mask_cur, hc_done_event=hc_done)
                attention_wire.reader_mlp_products_fp8_t(
                    fc0, fc_e5m2_t, d.n2_stack, self._product_scale, self._mlp_packets, n2_f8_t=self._n2_f8_t_cur, min_live_blk=mlp_min)
            if need_tc:
                arc_s.wait_stream(main)
                arc_s.wait_event(hc_done)
                for z in (cc_f8, cx_part, d.hid_stack, mid_tc_stack, xx_tc_stack, wfc_f8_t, wfc_sc, wfc7_bf16,
                          r5_idx, r6_idx, r7_idx):
                    z.record_stream(arc_s)
                with torch.cuda.stream(arc_s):
                    av_all, av7_full = cut_mlp.tc2048_compute_v4_fp8(
                        cc_f8, cx_part, d.hid_stack, mid_tc_stack, xx_tc_stack,
                        wfc_f8_t, wfc_sc, wfc7_bf16, r5_idx, r6_idx, r7_idx, self._min_live_blk < 5,
                        k_late=32, min_live_blk=self._min_live_blk, skip_b7_routed=True, tc_mask=tc_mask_cur)
                    arc_ready = torch.cuda.Event()
                    arc_ready.record(arc_s)
                    arc_box.append((av_all, av7_full, arc_ready))
            else:
                arc_box.append((None, None, None))
            rest_pack.wait_stream(main)
            for z in (*ve_z, *ve_x, self._gate_dots):
                z.record_stream(rest_pack)
            with torch.cuda.stream(rest_pack):
                ve_part_box.append(self.attention_layout.ve_gate_reduce_only(
                    ve_z, ve_x, self._gate_dots, d.inputs['transformer.wte'].numel(), self.device, min_live_blk=self._min_live_blk))

        def after_scan(prepared, path):  # Single-pass scan_operands.run_tc already fused tc2048 apply + lambdas!
            mid_bf, m46_out, m1_out = prepared
            self._mid_bf_tc = mid_bf
            self._m1_out_tc = m1_out
            self._writer_credit = list(mid_bf.unbind(0))
            mlp_writers = (mid_bf[0], m1_out, mid_bf[2], mid_bf[3], m46_out[0], m46_out[1], m46_out[2], g_top)
            rstream.wait_stream(main)
            for z in (mid_bf, m46_out, m1_out, g_top, d.act_stack, *self._product_scale, self._early_wire):
                z.record_stream(rstream)
            _b1_frz1 = KEEP_B1_WRITER_LONG and (self._min_live_blk == 5)
            if _b1_frz1:
                tvs = self._tv_stream
                tvs.wait_stream(main)
                for z in (m46_out, d.act_stack, lam_r, *self._product_scale, self._early_wire):
                    z.record_stream(tvs)
                with torch.cuda.stream(tvs):
                    alpha_b1 = self._product_scale[0] * lam_r[4]
                    attention_wire.writer_mlp_b1_only(m46_out[0], d.act_stack[1], (alpha_b1, self._product_scale[1]), self._mlp_packets[1][1])
            with torch.cuda.stream(rstream):
                _mlp_min_w = 4 if (KEEP_B4_MLP_FRZ1 and self._min_live_blk == 5) else self._min_live_blk
                attention_wire.writer_mlp_products(
                    mlp_writers, d.act_stack, self._product_scale, self._mlp_packets,
                    min_live_blk=_mlp_min_w, keep_b1=(KEEP_B1_WRITER_LONG and self._min_live_blk == 4))
                if _b1_frz1:
                    rstream.wait_stream(tvs)
                if hasattr(self, '_early_ready'):
                    self._early_ready.record()

        scalars = self.fused_descending_key_values(chain, g_top, x0, outs, after_keyscan, after_scan, arc_box=arc_box, use_tc4=True)
        rest_pack.wait_stream(main)
        for z in (self._dest5_buf, scalars[0], scalars[1], self._divisor, self._packed):
            z.record_stream(rest_pack)
        with torch.cuda.stream(rest_pack):
            self.attention_layout.pack_rest(
                d.inputs['transformer.wte'], chain['emb'], self._dest5_buf,
                self._ve_gate_outs, ve_x, self._gate_dots, scalars[0], scalars[1], self._divisor, self._packed,
                pre_wte=True, ve_part=ve_part_box[0], min_live_blk=self._min_live_blk, use_sparse=True, skip_ve1=(self._min_live_blk >= 5))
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


def _choose_links(qk,vo,ve,banks,out_perm=None):
    dev = qk[0].device
    h = torch.arange(8, device=dev)
    v = vo[0].reshape(8, 64, 512)
    w = vo[1].T.reshape(8, 64, 512)
    power = v @ v.mT
    if ve is not None:
        u = ve.float().reshape(-1, 8, 64).transpose(0, 1)
        power = power + (u.mT @ u) * (512.0 / u.shape[1])
    E = (power * (w @ w.mT)).sum((1, 2))
    if B7_GROUPS == 2 and B7_SYM44:
        q = qk[0].float().reshape(8, 2, 32, 512)
        k = qk[1].float().reshape(8, 2, 32, 512)
        q0, q1 = q[:, 0].transpose(0, 1).contiguous(), q[:, 1].transpose(0, 1).contiguous()
        k0, k1 = k[:, 0].transpose(0, 1).contiguous(), k[:, 1].transpose(0, 1).contiguous()
        A = torch.bmm(q0, q0.transpose(1, 2)) + torch.bmm(q1, q1.transpose(1, 2))
        Dq = torch.bmm(q0, q1.transpose(1, 2)) - torch.bmm(q1, q0.transpose(1, 2))
        C = torch.bmm(k0, k0.transpose(1, 2)) + torch.bmm(k1, k1.transpose(1, 2))
        Dk = torch.bmm(k0, k1.transpose(1, 2)) - torch.bmm(k1, k0.transpose(1, 2))
        M = (A * C + Dq * Dk).sum(0)
        diag = M.diagonal().clamp_min(1e-12).sqrt()
        S = M / (diag[:, None] * diag[None, :])
        En = E / E.mean().clamp_min(1e-12)
        r0_all = h[:, None].expand(8, 8).reshape(64)
        r1_all = h[None, :].expand(8, 8).reshape(64)
        score0 = En[None, :] * S.index_select(0, r0_all)
        score1 = En[None, :] * S.index_select(0, r1_all)
        diff = score0 - score1
        diff = torch.where(h[None, :] == r0_all[:, None], 1.0e6, torch.where(h[None, :] == r1_all[:, None], -1.0e6, diff))
        ord8 = diff.argsort(dim=1, descending=True)
        tot = score0.gather(1, ord8[:, :4]).sum(1) + score1.gather(1, ord8[:, 4:]).sum(1)
        tot = torch.where(r0_all < r1_all, tot, -1.0e30)
        best = tot.argmax().unsqueeze(0)
        best_ord = ord8.index_select(0, best).squeeze(0)
        best_r0 = r0_all.index_select(0, best).expand(4)
        best_r1 = r1_all.index_select(0, best).expand(4)
        ka = torch.empty_like(h)
        ka.scatter_(0, best_ord, torch.cat((best_r0, best_r1)))
        if out_perm is not None:
            out_perm.copy_(best_ord)
    else:
        p = h ^ 1
        ka = torch.where(E > E[p], h, p)
        ka = torch.where(E == E[p], h & ~1, ka)
        four = E.view(2, 4).argmax(1) * 1 + torch.arange(2, device=dev) * 4
        gather4 = four.repeat_interleave(4)
        ka = torch.where(h < 4, ka, gather4)
    for W in (qk, *banks):
        for a in W:
            a.copy_(a.reshape(8, 64, 512).index_select(0, ka).reshape(512, 512))

@torch.no_grad()
def tie_last_routes(model):
    # Choose representatives using replicated BF16 factors on every rank.
    block = model.square_bf[7]
    owners = ()
    if model.rank == 7:
        moments = model.anvil['square']
        owners = tuple([bank[7, 0].T, bank[7, 1].T]
                       for bank in (model.square, moments['slow'], moments['fast']))
    _choose_links([block[0].T, block[1].T], [block[2].T.float(), block[3].T.float()],
                  model.ve[7], owners, out_perm=model.b7_hperm)


def value_space_metric(weights, table, dst, heads):
    width = 64 * heads
    v = weights[0, :width].view(heads, 64, 512).bfloat16()
    e = table[:, :width].view(4096, heads, 64).transpose(0, 1).bfloat16()
    g = torch.bmm(v, v.mT, out_dtype=torch.float32)
    g.add_(torch.bmm(e.mT, e, out_dtype=torch.float32), alpha=1.0 / 4096)
    rms2 = g.diagonal(dim1=-1, dim2=-2).mean()
    upper = g.abs().sum(-1).amax()
    scale = torch.maximum(rms2, upper / 18).clamp_min(1.e-12)
    eye = torch.eye(64, device=g.device)
    t = 0.1 * (g / scale) - eye
    c = polar_kernels.VO_CHEB6_C
    t2 = t @ t
    t3 = t @ t2
    lo = c[0] * eye + c[1] * t + c[2] * t2 + c[3] * t3
    hi = c[4] * t + c[5] * t2 + c[6] * t3
    p = lo + t3 @ hi
    p = p * (math.sqrt(width) / p.norm().clamp_min(1.e-12))
    dst.zero_()
    dst.view(8, 64, 8, 64).diagonal(dim1=0, dim2=2).permute(2, 0, 1)[:heads].copy_(p)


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
            lane_power = 0.625
            rows.append([beta, fast_beta, .98, lane_power, LANE_BETA,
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
                state['row_energy'] = torch.zeros(4096, device=device)
            elif shape == (512, 512):
                state['row_energy'] = torch.zeros(1024, device=device)
            owned = params[rank * per:(rank + 1) * per]
            if heads > 1:
                state['col_energy'] = torch.zeros(heads, 1, shape[1], device=device)
                gains = [np.ones(shape[0]), np.tile(rotary_key_gain(shape[0] // heads, self.key_window), heads)]
                self.rotary_gain = torch.tensor(np.stack(gains), device=device, dtype=torch.float32)[:, :, None]
                self.qk_step_ratio = torch.full((len(owned), 1, 1), ratio, device=device, dtype=torch.float32)
                self.vo_blk = VO_OWNER_BLK.get(rank, None)
                self.qk_blks = QK_OWNER_BLKS.get(rank, ())
                self.rotary_gain_by_blk = {
                    b: torch.tensor(
                        np.stack([np.ones(shape[0]), np.tile(rotary_key_gain(shape[0] // heads, self.key_windows[b]), heads)]),
                        device=device, dtype=torch.float32)[:, :, None]
                    for b in range(world)
                }
                self.qk_step_ratio_by_blk = {
                    b: torch.full((2, 1, 1), ratio, device=device, dtype=torch.float32) for b in range(world)
                }
                self.vo_ratios_by_blk = {b: (1.25 * ratio, ratio * (0.5 if b < 2 else 1.0)) for b in range(world)}
                self._qk_state = {
                    b: {
                        'col_energy': torch.zeros(heads, 1, shape[1], device=device),
                        'row_energy': torch.zeros(1024, device=device),
                        'agree_ema': torch.zeros(heads, device=device),
                    }
                    for b in self.qk_blks
                }
                self._vo_row_energy = torch.zeros(1024, device=device)
                self._vo_agree_ema = torch.zeros(2, device=device)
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
        self._attn_stream = torch.cuda.Stream(priority=PREFETCH_PRIORITY)
        self._sc_stream = torch.cuda.Stream(priority=0)
        self._rest_done = torch.cuda.Event(external=True)
        self._attn_done = torch.cuda.Event(external=True)
        self._lm_done = torch.cuda.Event(external=True)
        self._scalars_ready = torch.cuda.Event()
        self._hm_stream = torch.cuda.Stream(priority=0)
        self._hm_done = torch.cuda.Event()
        self._bar4_hm_ev = torch.cuda.Event()
        self._hm_wait_pending = False
        self._rest_done.record()
        self._attn_done.record()
        self._lm_done.record()
        self._scalars_ready.record()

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

    def rank_major_order(self):
        """The batches' parameters in storage order (groups, rank chunks, batches, shard rows)."""
        world = dist.get_world_size()
        return [p for ks in self.rank_groups for r in range(world) for k in ks
                for p in self.batches[k][0][r * (len(self.batches[k][0]) // world):
                                            (r + 1) * (len(self.batches[k][0]) // world)]]

    def shard_view(self, k, buffers=None, blk=None):
        params, g = self.batches[k][0], self.rank_group_of[k]
        world = dist.get_world_size()
        per = len(params) // world
        if buffers is None:
            owner = dist.get_rank() if blk is None else blk
            start = self.rank_offsets[k] + owner * self.rank_chunks[g]
            return self.rank_stores[g][start:start + per * params[0].numel()].view(per, *params[0].shape)
        if g == 1 and dist.get_rank() == 0:
            shape = (cut_mlp.INPUT_UNITS, 512) if k == 2 else (512, cut_mlp.INPUT_UNITS)
            packets = buffers[g].flatten()[:world * self.mlp_sizes[0]].view(world, 2, -1)
            return packets[:, k - 2].view(world, 1, *shape)
        start = self.rank_offsets[k]
        return buffers[g][:, start:start + per * params[0].numel()].view(world, per, *params[0].shape)

    def run_attn_ops_v5(self, freeze_max_blk: int = -1):
        k0, k1 = self.rank_groups[0]
        per = len(self.batches[k0][0]) // dist.get_world_size()
        st0, st1 = self.batches[k0][1], self.batches[k1][1]
        cs = self.cut_symm
        cur = torch.cuda.current_stream()
        b_vo = self.vo_blk
        do_vo = (b_vo is not None and b_vo > freeze_max_blk)
        live_qks = tuple(b for b in self.qk_blks if b > freeze_max_blk)

        def _do_vo():
            sl_v = slice(b_vo * per, (b_vo + 1) * per)
            r1_v, r1_o = self.vo_ratios_by_blk[b_vo]
            polar_kernels.run_vo_anvil_v5(
                cs.attn_vo_wire_mc[b_vo], 0,
                self.shard_view(k1, blk=b_vo), cs.attn_recv_mc_vo[b_vo],
                st1['fast'][sl_v], st1['slow'][sl_v], self._vo_agree_ema, self._vo_precond,
                self._scalars, r1_v, r1_o, self.polar_margin, pair_steps=(b_vo == 4),
                row_energy=self._vo_row_energy)
            cs.signal_vo_ready(b_vo)

        def _do_qk(bq: int, use_alt_scratch: bool = False):
            sl_q = slice(bq * per, (bq + 1) * per)
            qst = self._qk_state[bq]
            if bq == 7:
                polar_kernels.paired_qk_v5(
                    cs.attn_qk_wire_mc[7], 0,
                    self.shard_view(k0, blk=7), cs.attn_recv_mc_qk[7],
                    st0['fast'][sl_q], st0['slow'][sl_q], qst['agree_ema'], qst['col_energy'],
                    self.qk_step_ratio_by_blk[7], self.rotary_gain_by_blk[7], self._scalars, self.polar_margin,
                    row_energy=qst['row_energy'], lag_factor=self._lag_factor, scratch=(self._qk7_scratch if use_alt_scratch else None), groups=B7_GROUPS, sym44=B7_SYM44)
            else:
                polar_kernels.run_qk_anvil_v5(
                    cs.attn_qk_wire_mc[bq], 0,
                    self.shard_view(k0, blk=bq), cs.attn_recv_mc_qk[bq],
                    st0['fast'][sl_q], st0['slow'][sl_q], qst['agree_ema'], qst['col_energy'],
                    self.qk_step_ratio_by_blk[bq], self.rotary_gain_by_blk[bq], self._scalars, self.polar_margin,
                    row_energy=qst['row_energy'], lag_factor=self._lag_factor, n_heads=(B6_KEEP if bq == 6 else 8))
            cs.signal_qk_ready(bq)

        if do_vo and live_qks:
            self._vo_stream.wait_stream(cur)
            with torch.cuda.stream(self._vo_stream):
                _do_vo()
            for bq in live_qks:
                _do_qk(bq, False)
            cur.wait_stream(self._vo_stream)
        elif do_vo:
            _do_vo()
        elif len(live_qks) == 2:
            self._qk2_stream.wait_stream(cur)
            with torch.cuda.stream(self._qk2_stream):
                _do_qk(live_qks[1], True)
            _do_qk(live_qks[0], False)
            cur.wait_stream(self._qk2_stream)
        elif len(live_qks) == 1:
            _do_qk(live_qks[0], False)

    def run_mlp_ops_v5(self, writer_only: bool = False):
        """V5 NVSwitch multimem.ld_reduce MLP ANVIL + local_sq + fused multimem.st (ZERO 8-peer P2P!)."""
        k0, k1 = self.rank_groups[1]
        rank, per = dist.get_rank(), len(self.batches[k0][0]) // dist.get_world_size()
        sl = slice(rank * per, (rank + 1) * per)
        (_, st0, (r0,)), (_, st1, (r1,)) = self.batches[k0], self.batches[k1]
        pub = self.mlp_publication
        cs = self.cut_symm
        units = cut_mlp.INPUT_UNITS if rank == 0 else 2048
        fn = polar_kernels.run_mlp_writer_only_v5 if writer_only else polar_kernels.run_mlp_anvil_v5
        fn(
            cs.mlp_wire_mc_self, cs.mlp_sq_mc_self, units,
            self.shard_view(k0), self.shard_view(k1), cs.mlp_recv_mc_self0, cs.mlp_recv_mc_self1,
            st0['fast'][sl], st1['fast'][sl], st0['slow'][sl], st1['slow'][sl],
            st0['agree_ema'], st1['agree_ema'], st0['gauge_alpha'],
            st0['energy'][sl], st1['energy'][sl], pub.weight_norms,
            self._scalars, r0, r1, self.polar_margin, self.writer_axis,
            row_energy=st0['row_energy'], cut_symm=cs)
        cs.signal_mlp_ready(rank)

    @torch.no_grad()
    def capture_unified_update_graph(self, updater):
        """Capture Cut update CUDA graphs for lm_head, MLP ANVIL, head-metric offload, 8-way sharded CutAdam, and attention ANVIL."""
        rank = dist.get_rank()
        cs = self.cut_symm
        saved_u = updater.snapshot()
        saved_anvil = [{key: x.clone() for key, x in state.items()} for _, state, *_ in self.batches]
        saved_stores = [x.clone() for x in self.rank_stores]
        saved_attn_send = self.attn_send_bf16.clone()
        saved_attn_recv = cs.attn_recv.clone()
        saved_mlp_send = self.mlp_publication.send.clone()
        saved_mlp_norms = self.mlp_publication.weight_norms.clone()
        saved_tbl5 = cs.tbl5_slab.clone()
        saved_key_phase = self.key_phase.clone() if rank == 3 else None
        saved_kb_inputs = self.key_band_inputs.clone() if rank == 1 else None
        saved_qk_state = {b: {k: v.clone() for k, v in d_.items()} for b, d_ in self._qk_state.items()}
        saved_vo_re = self._vo_row_energy.clone()
        saved_vo_ag = self._vo_agree_ema.clone()

        s_main = torch.cuda.Stream()

        def _lm_body():
            cs.pool.barrier(channel=3)
            updater.run_lm_head_sharded(cs, use_lm_clock=True)

        has_mlp = rank not in (2, 3)
        def _mlp_body():
            cs.pool.barrier(channel=4)
            if has_mlp:
                self.run_mlp_ops_v5()

        def _rest_body():
            cs.pool.barrier(channel=2)
            updater.run_5tbl_fused_persist(cs, freeze_ve1_skip=False)
            updater.run_small_and_clock(cs)
            cs.pool.barrier(channel=6)

        def _rest_frz1_body():
            cs.pool.barrier(channel=2)
            updater.run_5tbl_fused_persist(cs, freeze_ve1_skip=True)
            updater.run_small_and_clock(cs)
            cs.pool.barrier(channel=6)

        def _post_body():
            cs.pool.barrier(channel=0)
            self.run_attn_ops_v5(-1)

        def _mlp_b0frz_body():
            cs.pool.barrier(channel=4)
            if has_mlp and rank > 0:
                self.run_mlp_ops_v5()

        def _mlp_frozen0_body():
            cs.pool.barrier(channel=4)
            if has_mlp:
                if rank > FREEZE_MAX_BLOCK0:
                    self.run_mlp_ops_v5()
                elif KEEP_B1_WRITER_LONG and rank == 1:
                    self.run_mlp_ops_v5(writer_only=True)

        def _post_frozen0_body():
            cs.pool.barrier(channel=0)
            self.run_attn_ops_v5(FREEZE_MAX_BLOCK0)

        def _mlp_frozen1_body():
            cs.pool.barrier(channel=4)
            if has_mlp:
                if rank > (FREEZE_MAX_BLOCK0 if KEEP_B4_MLP_FRZ1 else FREEZE_MAX_BLOCK1):
                    self.run_mlp_ops_v5()
                elif KEEP_B1_WRITER_LONG and rank == 1:
                    self.run_mlp_ops_v5(writer_only=True)

        def _post_frozen1_body():
            cs.pool.barrier(channel=0)
            self.run_attn_ops_v5(FREEZE_MAX_BLOCK1)

        def _restore_all():
            updater.restore(saved_u)
            for (_, state, *_), prev in zip(self.batches, saved_anvil):
                for key, value in prev.items():
                    state[key].copy_(value)
            for dst, src in zip(self.rank_stores, saved_stores):
                dst.copy_(src)
            self.attn_send_bf16.copy_(saved_attn_send)
            cs.attn_recv.copy_(saved_attn_recv)
            for b_, d_ in self._qk_state.items():
                for k_, v_ in d_.items():
                    v_.copy_(saved_qk_state[b_][k_])
            self._vo_row_energy.copy_(saved_vo_re)
            self._vo_agree_ema.copy_(saved_vo_ag)
            self.mlp_publication.send.copy_(saved_mlp_send)
            self.mlp_publication.weight_norms.copy_(saved_mlp_norms)
            cs.tbl5_slab.copy_(saved_tbl5)
            if rank == 3:
                self.key_phase.copy_(saved_key_phase)
            if rank == 1:
                self.key_band_inputs.copy_(saved_kb_inputs)
            cs.publish_attn_weights_full(self.attn_send_bf16)
            cs.publish_mlp_weights_full(self.mlp_publication.send)
            cs.reset_b1_flags(capture_mode=True)

        enabled = torch.are_deterministic_algorithms_enabled()
        warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
        try:
            torch.use_deterministic_algorithms(True)
            s_main.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s_main):
                for _ in range(2):
                    _restore_all()
                    _lm_body()
                    updater.run_hm_local_cov(cs)
                    cs.pool.barrier(channel=4)
                    if has_mlp:
                        self.run_mlp_ops_v5()
                    elif rank == 3:
                        updater.run_hm_rank3_solve_publish(cs)
                    cs.pool.barrier(channel=5)
                    _mlp_frozen0_body()
                    _mlp_frozen1_body()
                    _rest_body()
                    _rest_frz1_body()
                    _post_body()
            torch.cuda.current_stream().wait_stream(s_main)
            torch.cuda.synchronize()
            _restore_all()
            torch.cuda.synchronize()
            dist.barrier()
            self._lm_v5_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._lm_v5_graph, stream=s_main):
                _lm_body()
            self._hm_local_cov_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._hm_local_cov_graph, stream=s_main):
                updater.run_hm_local_cov(cs)
            self._mlp_v4_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._mlp_v4_graph, stream=s_main):
                _mlp_body()
            _mp = self._mlp_v4_graph.pool()
            self._mlp_b0frz_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._mlp_b0frz_graph, stream=s_main, pool=_mp):
                _mlp_b0frz_body()
            self._mlp_frozen0_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._mlp_frozen0_graph, stream=s_main, pool=_mp):
                _mlp_frozen0_body()
            self._mlp_frozen1_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._mlp_frozen1_graph, stream=s_main, pool=_mp):
                _mlp_frozen1_body()
            self._bar4_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._bar4_graph, stream=s_main, pool=_mp):
                cs.pool.barrier(channel=4)
            self._bar5_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._bar5_graph, stream=s_main, pool=_mp):
                cs.pool.barrier(channel=5)
            self._mlp_work_graph = None
            if has_mlp:
                self._mlp_work_graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self._mlp_work_graph, stream=s_main, pool=_mp):
                    self.run_mlp_ops_v5()
            self._mlp_b1_wo_graph = None
            if KEEP_B1_WRITER_LONG and rank == 1:
                self._mlp_b1_wo_graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self._mlp_b1_wo_graph, stream=s_main, pool=_mp):
                    self.run_mlp_ops_v5(writer_only=True)
            self._hm_rank3_async_graph = None
            if rank == 3:
                self._hm_rank3_async_graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self._hm_rank3_async_graph, stream=s_main):
                    updater.run_hm_rank3_solve_publish(cs)
                    cs.signal_hm_ready()
            self._rest_v5_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._rest_v5_graph, stream=s_main):
                _rest_body()
            self._rest_frz1_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._rest_frz1_graph, stream=s_main, pool=self._rest_v5_graph.pool()):
                _rest_frz1_body()
            self._post_est_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._post_est_graph, stream=s_main):
                _post_body()
            self._post_frozen0_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._post_frozen0_graph, stream=s_main):
                _post_frozen0_body()
            self._post_frozen1_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._post_frozen1_graph, stream=s_main):
                _post_frozen1_body()
            self._bar1_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._bar1_graph, stream=s_main, pool=self._post_est_graph.pool()):
                cs.pool.barrier(channel=1)
            with torch.cuda.stream(s_main):
                self._lm_v5_graph.replay()
                self._hm_local_cov_graph.replay()
                self._mlp_v4_graph.replay()
                self._mlp_b0frz_graph.replay()
                self._bar5_graph.replay()
                self._bar4_graph.replay()
                if self._mlp_work_graph is not None:
                    self._mlp_work_graph.replay()
                elif self._hm_rank3_async_graph is not None:
                    self._hm_rank3_async_graph.replay()
                self._bar5_graph.replay()
                self._rest_v5_graph.replay()
                self._post_est_graph.replay()
                self._mlp_frozen0_graph.replay()
                self._post_frozen0_graph.replay()
                self._mlp_frozen1_graph.replay()
                self._post_frozen1_graph.replay()
            torch.cuda.synchronize()
            dist.barrier()
            _restore_all()
            cs.packed.zero_()
            cs.early_wire.zero_()
            cs.lm_col_f32.zero_()
            cs.head_cov_f32.zero_()
            cs.mlp_sq_f32.zero_()
            cs.attn_sq_f32.zero_()
            cs.clear_rank3_wire()
            torch.cuda.synchronize()
            dist.barrier()
        finally:
            torch.use_deterministic_algorithms(enabled, warn_only=warn_only)

    @torch.no_grad()
    def capture_shard_graphs(self):
        """Capture VO pullback refresh graph on seed weights and initialize V5 ANVIL streams/scratch."""
        rank = dist.get_rank()
        self._scalars = self.scalar_schedule[0].clone()
        self._vo_k, self._fc_k = self.rank_groups[0][1], self.rank_groups[1][0]  # the batches of (c_v, c_proj), of c_fc
        has_vo = (self.vo_blk is not None)
        if rank == 3:
            self.key_phase = torch.zeros((H, HD // 2), device=self._scalars.device)
        self._vo_stream = torch.cuda.Stream()
        self._qk2_stream = torch.cuda.Stream()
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
        self._vo_precond = eye512.clone()
        polar_kernels.warm_scratch(dev)
        self._lag_refresh_graph = None
        if self.qk_blks:
            assert len(self.qk_blks) == 1 and not has_vo
            self._lag_blk = self.qk_blks[0]
            groups, stride = (B7_GROUPS, 4 if B7_SYM44 else 2) if self._lag_blk == 7 else (8, 1)
            self._lag_factor = torch.eye(64, device=dev, dtype=torch.float16).expand(2 * groups, -1, -1).clone()
            def refresh_lag():
                weights = self.shard_view(self.rank_groups[0][0], blk=self._lag_blk)
                self._lag_factor.copy_(polar_kernels.qk_lag_factor(weights, groups, stride))
            side.wait_stream(main)
            with torch.cuda.stream(side):
                for _ in range(2):
                    refresh_lag()
                self._lag_refresh_graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self._lag_refresh_graph, stream=side):
                    refresh_lag()
                self._lag_factor.copy_(torch.eye(64, device=dev, dtype=torch.float16))
            main.wait_stream(side)
        self._qk7_scratch = [t.clone() for t in polar_kernels._SCRATCH['qk']] if (7 in self.qk_blks) else None
        enabled = torch.are_deterministic_algorithms_enabled()
        warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
        try:
            torch.use_deterministic_algorithms(True)
            side.wait_stream(main)
            with torch.cuda.stream(side):
                if has_vo:
                    _bv = self.vo_blk
                    _wfc_v = self.mlp_publication.received[_bv][:2048 * 512].view(2048, 512)
                    for _ in range(2):
                        polar_kernels.refresh_vo_pullback_cheb6(self.shard_view(self._vo_k, blk=_bv), _wfc_v, self._vo_precond[1:], block_three=False, live_dim=(B6_KEEP * 64 if _bv == 6 else (B7_KEEP * 64 if _bv == 7 else 512)))
                        if _bv in (1, 5, 7):
                            value_space_metric(self.shard_view(self._vo_k, blk=_bv),
                                               self.cut_symm.tbl5_views[str(_bv)], self._vo_precond[1],
                                               B7_KEEP if _bv == 7 else 8)
                    self._vo_precond.copy_(eye512)
            main.wait_stream(side)
            torch.cuda.synchronize()
            self._vo_refresh_graph = torch.cuda.CUDAGraph() if has_vo else None
            if self._vo_refresh_graph is not None:
                _bv = self.vo_blk
                _wfc_v = self.mlp_publication.received[_bv][:2048 * 512].view(2048, 512)
                with torch.cuda.graph(self._vo_refresh_graph):
                    polar_kernels.refresh_vo_pullback_cheb6(self.shard_view(self._vo_k, blk=_bv), _wfc_v, self._vo_precond[1:], block_three=False, live_dim=(B6_KEEP * 64 if _bv == 6 else (B7_KEEP * 64 if _bv == 7 else 512)))
                    if _bv in (1, 5, 7):
                        value_space_metric(self.shard_view(self._vo_k, blk=_bv),
                                           self.cut_symm.tbl5_views[str(_bv)], self._vo_precond[1],
                                           B7_KEEP if _bv == 7 else 8)
                self._vo_refresh_graph.replay()
                self._vo_precond.copy_(eye512)
            torch.cuda.synchronize()
        finally:
            torch.use_deterministic_algorithms(enabled, warn_only=warn_only)
        torch.cuda.synchronize()


class Optimizers:
    def __init__(self, *optimizers):
        self.optimizers = optimizers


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
    """State container for Cut's Adam moments (exp_avg, exp_avg_sq); updates execute via cut_update_graph CUDA graphs."""
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay))

    def step(self, closure=None):
        raise RuntimeError('CutAdam updates are executed via cut_update_graph CUDA graphs')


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
        else recipe.lambda_scale if 'lambdas' in name else 2.5 if 've_gate' in name else 1)
        groups.setdefault(scale, []).append(parameter)
    adam = CutAdam(
      [{'params': ps, 'lr': recipe.lr * scale} for scale, ps in groups.items()],
      betas=recipe.betas, eps=1e-8, weight_decay=0.0,
    )
    anvil = BatchedAnvil(matrices, recipe.anvil_lr, recipe.anvil_wd, steps,
      polar_margin=recipe.polar_margin, fast_weight=recipe.fast_weight)
    anvil.key_window = model.window_sizes[dist.get_rank()][0]
    anvil.key_windows = [model.window_sizes[i][0] for i in range(model.config.n_layer)]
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
    anvil.mlp_publication = cut_mlp.MLPPublication(anvil, model, mlp_group, cut_symm=anvil.cut_symm)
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


WS_RAMP_STEPS = 16
WS_ANVIL_START, WS_ANVIL_CAP = 1.16, 1.54


def widen_anvil_schedule(optimizer, updates, settings):
    """ANVIL's per-update scalars for these updates: each the mean of its steps' rows, the rate scaled."""
    anvil = optimizer.optimizers[0]
    table, rows = anvil.scalar_schedule, []
    peak_anv = settings.anvil_lr * settings.wide_anvil_scale
    q_idx = 0
    for group in updates:
        row = table[group[0] - 1:group[-1]].mean(0)
        if len(group) > 2:
            frac_wide = min(1., (len(group) - 2) / 2)
            scale = max(1., len(group) / 4)
            exponent = (1.0 + 0.65 * frac_wide) * scale ** 0.72
            row[0:3] = row[0:3] ** exponent
            row[4] = row[4] ** exponent
            row[5] *= settings.wide_anvil_scale * (1.0 + 0.85 * frac_wide)
            frac = min(1.0, q_idx / max(1, WS_RAMP_STEPS - 1))
            cap_anv = WS_ANVIL_START + (WS_ANVIL_CAP - WS_ANVIL_START) * frac
            row[5] = row[5].clamp_max(peak_anv * (1.0 + (cap_anv - 1.0) * frac_wide))
            if scale > 1.0:
                p_f1 = max(0.0, min(1.0, (group[0] - 721) / max(1.0, updates[-1][-1] - 721)))
                row[5] *= scale ** (0.85 - 0.50 * p_f1)
            q_idx += 1
        else:
            row[5] *= settings.wide_anvil_scale
        rows.append(row)
    anvil.scalar_schedule = torch.stack(rows)
    rates = anvil.scalar_schedule[:, 5]
    decay = anvil.scalar_schedule[:, 6]
    active_mass = rates.square() * decay
    envelope = rates.pow(-2)
    decay.mul_(envelope * (active_mass.sum() / (active_mass * envelope).sum().clamp_min(1e-20)))

    energy = rates.square()
    midpoint = (energy.cumsum(0) - 0.5 * energy) / energy.sum()
    multiplier = torch.sqrt(1.0 + 0.5 * (1.0 - 2.0 * midpoint))
    qk_mult = 1.20 * multiplier
    anvil.scalar_schedule = torch.cat((anvil.scalar_schedule, qk_mult[:, None]), dim=1)


MERGE_FROM, MERGE_EVERY = 0.3, 5
MERGE_DECAY = 0.02
MLP_WRITER_BLEND = 1.00  # end blend: the share of its block's coefficient that each mlp.c_proj takes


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
    knots = knots[1::2]
    mass = np.exp(np.maximum(0.0, knots - FREEZE_STEP1) / 48.0)
    alpha = mass / np.cumsum(mass)
    return {int(step): float(w) for step, w in zip(knots, alpha)}


F32, BF16 = torch.float32, torch.bfloat16
BATCH, SEQ = 8, 2048
ID_SEQ_LEN = 1024  # wide Identity updates use four 1,024-token contexts per GPU (4,096 tok/GPU)
VOCAB, L, H, D = 4096, 8, 8, 512
HD = D // H
LR, BETA1, BETA2 = 0.006, 0.7, 0.98
LR_WTE, LR_VE, LR_LAMBDAS = 1.8, 1.8, 0.006
GATE_CHANNELS = 32
SQUARE = ('attn.c_q', 'attn.c_k', 'attn.c_v', 'attn.c_proj')
START_BLOCK, START_CONTENT = 1, 0.0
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


NARROW_UPDATES = 99
B2_RETIRE_STEP = 36
SHAPING_UPDATES = 135
SHAPING_ON = True  # (set while each graph is traced; False: no shaping, no query update, one 2,048-token context)
WIDE_ON = False  # (set while wide Identity graphs are traced: 2 rows per GPU = 16 rows per update)
REPLAY_ON = False  # (set while Identity inter-block R7+R6 replay graphs are traced)
WIDE_SHAPING_STEPS = (SHAPING_UPDATES - NARROW_UPDATES) // 2
WIDE_TAIL_STEPS = 6
WIDE_KEY_LOCK_COUNT = 2  # low blocks whose K freezes immediately on widening
ALLOC_WIDE_STEPS = (IDENTITY_UPDATES - NARROW_UPDATES) // 2
TOTAL_WIDE_STEPS = WIDE_SHAPING_STEPS + WIDE_TAIL_STEPS
USED_ID_ROWS = BATCH * (NARROW_UPDATES + 2 * TOTAL_WIDE_STEPS)
assert USED_ID_ROWS <= IDENTITY_UPDATES * BATCH
assert (2 * TOTAL_WIDE_STEPS) % identity_batches.WINDOW == 0
SHAPING_END_STEP = NARROW_UPDATES + WIDE_SHAPING_STEPS
ACTUAL_IDENTITY_STEPS = NARROW_UPDATES + TOTAL_WIDE_STEPS
ID_WIDE_LR_SCALE = 1.20
ID_WIDE_ANVIL_SCALE = 1.20
VE_COMMON_GAIN = 4.0
VO_GAUGE = math.sqrt(0.5)


def value_dc_axis(table):
    unit = F.normalize(table.float().mean(0).view(H, HD), dim=1)
    target = torch.where(unit >= 0, -1., 1.) / math.sqrt(HD)
    return F.normalize(unit - target, dim=1)


def reflect_head_basis(matrix, axis):
    """Change to an orthonormal frame aligned with the headwise value mean."""
    rows = matrix.float().reshape(-1, H, HD)
    parallel = (rows * axis).sum(-1, keepdim=True) * axis
    return (rows - 2.0 * parallel).reshape_as(matrix)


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



def condition_reader_tangents(retained, weak, tangent):
    basis = F.normalize(retained.float(), dim=0)
    gram = basis.T @ basis
    eye = torch.eye(gram.shape[0], device=gram.device, dtype=gram.dtype)
    ridge = gram.diagonal().mean() * 0.125
    matrix = gram + ridge * eye
    scale = matrix.abs().sum(1).amax().clamp_min(1.e-12)
    residual = eye - matrix / scale
    inverse = eye.clone()
    for it in range(9):
        inverse = torch.addmm(inverse, inverse, residual)
        if it < 8:
            residual = torch.mm(residual, residual)
    shared = basis @ ((inverse / scale) @ (basis.T @ tangent))
    selected = tangent - shared
    return selected - weak * (weak * selected).sum(0, keepdim=True)


def concentrate_lag_filters(q, k):
    """RoPE phase synchronization, preserving each rotation pair's power."""
    q0, q1 = q.chunk(2, dim=-1)
    k0, k1 = k.chunk(2, dim=-1)
    real = q0 * k0 + q1 * k1
    imag = q1 * k0 - q0 * k1
    freq = 10000.0 ** (-torch.arange(0, HD, 2, device=q.device, dtype=q.dtype) / HD)
    angles = torch.outer(torch.arange(1025, device=q.device, dtype=q.dtype), freq)
    scores = real @ angles.cos().T + imag @ angles.sin().T
    lag = scores.argmax(1, keepdim=True)
    peak = lag * freq
    err = torch.atan2(imag * peak.cos() - real * peak.sin(), real * peak.cos() + imag * peak.sin())
    turn = err * 0.25
    c, s = turn.cos(), turn.sin()
    qp = torch.cat((q0 * c + q1 * s, q1 * c - q0 * s), dim=-1)
    kp = torch.cat((k0 * c - k1 * s, k1 * c + k0 * s), dim=-1)
    factor = (1.0 + 2.0 * (1.0 - freq.cos())).sqrt().repeat(2)
    qp, kp = F.normalize(qp * factor, dim=1), F.normalize(kp * factor, dim=1)
    flat = qp.flatten()
    sign = flat.gather(0, flat.abs().argmax().view(1)).sign()
    return qp * sign, kp * sign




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
        # Coupled ReLU^2 parameter rescaling preserves the initial function.
        gauge = (1.5 * math.sqrt(2)) ** (1/3)
        self.wide[0::2].mul_(gauge)
        self.wide[1::2].div_(gauge ** 2)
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
        self.anvil = {name: dict(fast=torch.zeros_like(w, dtype=torch.float16), slow=torch.zeros_like(w, dtype=torch.float16),
        energy=torch.zeros(*w.shape[:-2], 1, w.shape[-1], device=device))
        for name, w in (('square', self.square), ('wide', self.wide))}
        self.rows = torch.randint(0, VOCAB, (NARROW_UPDATES, BATCH, SEQ + 1), device=device)
        self.rows_local = self.rows[:, rank].contiguous()
        self.used_tail_batches = 2 * TOTAL_WIDE_STEPS
        self.tail_rows = torch.randint(0, VOCAB, (IDENTITY_UPDATES - NARROW_UPDATES, BATCH, SEQ + 1), device=device)
        self.wide_rows = torch.randint(0, VOCAB, (ALLOC_WIDE_STEPS, 2 * BATCH, SEQ + 1), device=device)
        self.wide_rows_local = self.wide_rows[:, 2 * rank:2 * rank + 2].contiguous()
        self.loss = torch.zeros(1, device=device)
        self.one_gain = torch.ones((1,), device=device, dtype=F32)
        self.step_t = torch.zeros((), device=device)
        self.narrow_step_t = torch.zeros((), device=device)
        self.wide_step_t = torch.zeros((), device=device)
        self.rates = dict(square=torch.ones(L, 4, device=device),
        wide=torch.tensor([2.0, 1.0] * L, device=device))
        self.sq_q_w = torch.zeros((3, D, D), device=device, dtype=F32)
        self.sq_q_fast = torch.zeros((3, D, D), device=device, dtype=torch.float16)
        self.sq_q_slow = torch.zeros((3, D, D), device=device, dtype=torch.float16)
        self.sq_q_energy = torch.zeros((3, 1, D), device=device, dtype=F32)
        self.sq_q_rates = torch.ones((3,), device=device, dtype=F32)
        self._scaled_cproj_buf = torch.empty((L, D, D), device=device, dtype=BF16)
        self.sq_k_w = torch.zeros((2, D, D), device=device, dtype=F32)
        self.sq_k_fast = torch.zeros((2, D, D), device=device, dtype=torch.float16)
        self.sq_k_slow = torch.zeros((2, D, D), device=device, dtype=torch.float16)
        self.sq_k_energy = torch.zeros((2, 1, D), device=device, dtype=F32)
        self.sq_k_rates = torch.ones((2,), device=device, dtype=F32)
        self.square_bf, self.wide_bf = self.square.to(BF16), self.wide.to(BF16)
        self.square_bf_plain = self.square[:, 1:4].to(BF16).contiguous()
        # each mlp.c_proj transposed in E4M3 with its scale (cut_mlp.hidden_credits), remade with wide_bf
        self.id_cproj_f8 = torch.empty((L, 4 * D, D), device=device, dtype=torch.float8_e4m3fn)
        self.id_cproj_sc = torch.empty((L,), device=device, dtype=F32)
        self.id_cproj_maxbits = torch.empty((L,), device=device, dtype=torch.int32)
        cut_mlp.prepare_cproj_fp8_into(self.wide_bf[1::2], self.id_cproj_maxbits, self.id_cproj_f8, self.id_cproj_sc)
        self.shard = dict(wide=slice(rank * (self.wide.shape[0] // world), (rank + 1) * (self.wide.shape[0] // world)))
        self.lm_head_bf = self.lm_head.to(BF16)
        self.lm_head_t_bf = self.lm_head.T.to(BF16).contiguous()
        r0, r1 = rank * 512, (rank + 1) * 512
        self.lm_t_shard = self.lm_head.T[r0:r1].contiguous()
        self.v1_t_shard = self.v[1].T[r0:r1].contiguous()
        self.lm_head_t_f32 = self.lm_head.T.contiguous()
        self.lm_msq = self.lm_head_t_bf.float().square().mean(1).contiguous()
        self.v1_mean = torch.zeros(VOCAB, device=device, dtype=F32)
        self.gates_bf = {i: g.to(BF16) for i, g in self.gates.items()}
        self.sq_group = dist.new_group(pg_options=nccl_options())
        self.side_stream = torch.cuda.Stream()
        self.wide_stream = torch.cuda.Stream()
        self.head_stream = torch.cuda.Stream()
        self.pair_axis_cur = torch.empty((4, D, D), device=device, dtype=F32)
        dist.broadcast(torch.zeros((3, 4, D, D), device=device, dtype=F32), src=2, group=self.sq_group)
        dist.broadcast(torch.zeros(H, device=device, dtype=torch.long), src=3, group=self.sq_group)
        self.b7_hperm = torch.arange(H, device=device, dtype=torch.long)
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
        cut_mlp.prepare_cproj_fp8_into(self.wide_bf[1::2], self.id_cproj_maxbits, self.id_cproj_f8, self.id_cproj_sc)
        self.lm_head_bf.copy_(self.lm_head)
        self.lm_head_t_bf.copy_(self.lm_head.T)
        self.lm_head_t_f32.copy_(self.lm_head.T)
        self.lm_msq.copy_(self.lm_head_t_bf.float().square().mean(1))
        self.v1_mean.copy_(self.v[1].mean(0))
        for i, g in self.gates.items():
            self.gates_bf[i].copy_(g)
    def input_units(self):
        """Select block 0’s strongest units and rescale their mean-centered writes from squared reader norms."""
        reader, writer = self.wide[:2].unbind()
        power = reader.square().sum(0)
        pre_reader, pre_writer = self.wide_bf[:2].float().unbind()
        full_mean = pre_writer @ pre_reader.square().sum(0)
        pair_axis = F.normalize(full_mean.view(D // 2, 2, 1), dim=1, eps=1.e-12)
        projected = (writer.view(D // 2, 2, -1) * pair_axis).sum(1)
        order = (power * projected.norm(dim=0)).argsort(descending=True)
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
            self.wide[target].index_copy_(2, slots, src.index_select(2, best).float())
            for state in self.anvil['wide'].values():
                state[target].index_fill_(2, slots, 0.0)
            ob = self.owner_stats_p2p.w_s[-1]
            ob.copy_(self.wide[target])
            id_p2p_gather._mm_bf16_k[(32,)](ob, self.owner_stats_p2p.wbf_mc, r * 262144, 262144, 32, 256, 1, num_warps=8)
        if donor == 3:
            if r == 3:
                self.square[3, 3].zero_()
            self.square_bf[3, 3].zero_()
            self.square_bf_plain[3, 2].zero_()
            self.owner_stats_p2p.delta[1].zero_()
            self.owner_stats_p2p.sent[1::2].zero_()
        if donor == 3:
            if r == 0: self.square[0, 3].zero_()
            self.square_bf[0, 3].zero_(); self.square_bf_plain[0, 2].zero_()
            self.square_bf[6].zero_(); self.square_bf_plain[6].zero_()
            if r == 6:
                self.square[6].zero_()
                for _stb in self.anvil['square'].values():
                    _stb[6].zero_()
        if r == donor:
            for tensor in (self.wide, *self.anvil['wide'].values()):
                tensor[2 * r:2 * r + 2].zero_()
        self.wide_bf[2 * donor:2 * donor + 2].zero_()
        if donor == 2:
            id_p2p_gather.return_sq_q_from_idle(self)
            self.consolidate_attention()
        if donor in (2, 3):
            id_p2p_gather.migrate_sq_q_to_idle_stage1(self, no_two=(donor == 2))
        self.owner_stats_p2p.mm_pool.barrier(channel=5)
        if donor in (2, 3):
            id_p2p_gather.migrate_sq_q_to_idle_stage2(self, no_two=(donor == 2))
        cut_mlp.prepare_cproj_fp8_into(self.wide_bf[1::2], self.id_cproj_maxbits,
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
    def transport_reader_frame(self, original, live):
        """Move the live readers into a frame carrying the original degree-one band.

        A unit RMS neuron has linear-band energy 2/pi; rotating the unit vector
        by a small angle theta costs 2 theta^2 in all bands together. Thus the
        non-linear bands give a relative damping of pi - 1 for frame motion.
        """
        axis = self.wide_bf[1].float() @ self.wide_bf[0].float().square().sum(0)
        axis = F.normalize(axis.view(D // 2, 2, 1), dim=1)

        def frames(pair):
            reader, writer = pair
            mass = writer * reader.square().sum(0)
            projected = (mass.view(D // 2, 2, -1) * axis).sum(1)
            return F.normalize(reader, dim=0), projected

        old, full = frames(original)
        new, pruned = frames(live)
        rho = pruned.norm(dim=0).clamp_min(1.e-12)
        basis = pruned / rho
        eye = torch.eye(D // 2, device=pruned.device, dtype=F32)
        matrix = basis @ basis.T + (math.pi - 1) * eye
        scale = matrix.abs().sum(1).amax().clamp_min(1.e-12)
        residual = eye - matrix / scale
        inverse = eye.clone()
        for it in range(8):
            inverse = torch.addmm(inverse, inverse, residual)
            if it < 7:
                residual = torch.mm(residual, residual)
        linear = torch.mm(old.bfloat16(), full.T.bfloat16(), out_dtype=F32)
        linear_live = torch.mm(new.bfloat16(), pruned.T.bfloat16(), out_dtype=F32)
        offset = ((linear - linear_live) @ (inverse / scale)) @ basis / rho
        tangent = offset - new * (new * offset).sum(0, keepdim=True)
        rotated = F.normalize(new + tangent, dim=0)
        live[0].copy_(rotated * live[0].norm(dim=0))

    @torch.no_grad()
    def xfer_b0_phase(self):
        keep, writer = self.input_units()
        original = self.wide[:2].clone()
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
        words = F.normalize(self.wte.float(), dim=1).to(BF16)
        similarity = torch.mm(_ru_lex.to(BF16).T, words.T, out_dtype=F32)
        beta = math.sqrt(D * math.log(VOCAB))
        affinities = torch.exp((similarity - similarity.amax(1, keepdim=True)) * beta)
        centered = words.float() - words.float().mean(0, keepdim=True)
        prototype = torch.mm(F.normalize(affinities, p=1, dim=1).to(BF16), centered.to(BF16), out_dtype=F32)
        _lex_dir = F.normalize(prototype, dim=1).T
        _tang_lex = _lex_dir - (_ru_lex * _lex_dir).sum(0, keepdim=True) * _ru_lex
        _tang_lex = condition_reader_tangents(self.wide[0, :, :cut_mlp.INPUT_UNITS - _m_lex], _ru_lex, _tang_lex)
        _read_lex.copy_((math.sqrt(1.0 - 0.2 ** 2) * _ru_lex + 0.2 * F.normalize(_tang_lex, dim=0)) * _rn_lex)
        for _st_lex in self.anvil['wide'].values():
            _st_lex[0, :, _l_lex].zero_()
        self.transport_reader_frame(original, self.wide[:2, :, :cut_mlp.INPUT_UNITS])

    @torch.no_grad()
    def transport_head_writers(self, weight, order, keep):
        """Damped factored projection onto the retained routing kernels."""
        q, k, v, writer = weight.unbind()
        gram = ((q.T @ q) * (k.T @ k)).view(H, HD, H, HD).sum((1, 3))
        scale = gram.diagonal().clamp_min(1.e-12).rsqrt()
        heads = order[::HD] // HD
        similarity = (gram * scale[:, None] * scale[None, :] - 1.).exp()
        routing = similarity.index_select(0, heads[:keep]).index_select(1, heads)
        n = keep * HD
        eye = torch.eye(n, dtype=F32, device=weight.device)
        value0 = v.index_select(1, order).T
        writer0 = writer.index_select(0, order)

        def routed_gram(left, right):
            count = right.size(0) // HD
            block = (left @ right.T).reshape(keep, HD, count, HD)
            return (block * routing[:, None, :count, None]).reshape(n, count * HD)

        def recover(basis, retained, target_basis, target_other):
            gram = routed_gram(basis, basis)
            rhs = routed_gram(basis, target_basis) @ target_other - gram @ retained
            gram = gram + (0.125 * gram.diagonal().mean()) * eye
            bound = gram.abs().sum(1).amax().clamp_min(1.e-8)
            residual = eye - gram / bound
            inverse = eye
            for _ in range(10):
                inverse = inverse @ (eye + residual)
                residual = residual @ residual
            return retained + 0.5 * ((inverse / bound) @ rhs)

        value = value0[:n]
        output = writer0[:n]
        for _ in range(1):
            output = recover(value, output, value0, writer0)
            value = recover(output, value, writer0, value0)
        writer.index_copy_(0, order[:n], output)
        v.index_copy_(1, order[:n], value.T)

    @torch.no_grad()
    def consolidate_attention(self):
        r = self.rank
        p2p = self.owner_stats_p2p
        banks = (self.square, self.anvil['square']['slow'], self.anvil['square']['fast'])
        def energy_of(mat):
            reader = mat[2].view(D, H, HD).transpose(0, 1)
            writer = mat[3].view(H, HD, D)
            gram = reader.mT @ reader
            return (gram * (writer @ writer.mT)).sum((1, 2))
        def lanes(heads):
            return (heads[:, None] * HD + torch.arange(HD, device=self.device)).flatten()
        if r == 2:
            for k, bank in enumerate(banks):
                p2p.local_b2_f32[k].copy_(bank[2])
            p2p.local_b2_lane.copy_(self.anvil['square']['energy'][2])
            for bank in banks:
                bank[2].zero_()
            self.anvil['square']['energy'][2].zero_()
        p2p.mm_pool.barrier(channel=0)
        if r == 4:
            b2_buf = p2p.rank2_b2_f32
            ed, ei = energy_of(b2_buf[0]), energy_of(self.square[4])
            gain = (self.lam_r[3] * self.lam_r[4]).clamp(0.4, 2.0)
            # Stratify by depth: keep half the heads from each block,
            # ranked by the induced energy of its linear value-output map.
            dh = ed.argsort(descending=True)[:H // 2]
            ih = ei.argsort()[:H // 2]
            donor, target = lanes(dh), lanes(ih)
            for k, bank in enumerate(banks):
                src = b2_buf[k, :3].index_select(2, donor)
                bank[4, :3].index_copy_(2, target, src.to(bank.dtype))
                src_w = b2_buf[k, 3].index_select(0, donor)
                if k == 0:
                    src_w = src_w * gain
                bank[4, 3].index_copy_(0, target, src_w.to(bank.dtype))
            retained = self.anvil['square']['energy'][4, :3]
            moved = p2p.rank2_b2_lane[:3].index_select(2, donor)
            retained.index_copy_(2, target, moved)
            publication = self.square[4].to(BF16)
            id_p2p_gather._mm_bf16_k[(32,)](publication, p2p.sqbf_mc, 4 * 131072, 131072, 32, 256, 1, num_warps=8)
        self.square_bf[2].zero_()
        self.square_bf_plain[2].zero_()
        p2p.mm_pool.barrier(channel=1)

    @torch.no_grad()
    def xfer_attn_phase(self, cut_model, optimizer):
        anvil = optimizer.optimizers[0]
        r = self.rank
        banks = (self.square, self.anvil['square']['slow'], self.anvil['square']['fast'])
        def energy_of(mat):
            reader = mat[2].view(D, H, HD).transpose(0, 1)
            writer = mat[3].view(H, HD, D)
            gram = reader.mT @ reader
            return (gram * (writer @ writer.mT)).sum((1, 2))
        def lanes(heads):
            return (heads[:, None] * HD + torch.arange(HD, device=self.device)).flatten()
        self.gates[3].zero_()
        self.ve[3].zero_()
        if r == 3:
            for bank in banks:
                bank[r].zero_()
        if r == 6 and B6_KEEP == 0:
            for bank in banks:
                bank[6].zero_()
        elif r == 6 and B6_KEEP < 8:
            ed6 = energy_of(self.square[6])
            values = self.square[6, 2].reshape(D, H, HD)
            writers = self.square[6, 3].reshape(H, HD, D)
            pv = values.square().sum((0, 2))
            pw = writers.square().sum((1, 2))
            # Score the shared concentration of each pair of value and writer maps.
            coupling = ed6 / (pv * pw).clamp_min(1.e-20)
            salience = ed6 * coupling
            ord6 = salience.argsort(descending=True)
            perm6 = lanes(ord6)
            self.transport_head_writers(self.square[6], perm6, B6_KEEP)
            for bank in banks:
                bank[6, :3].copy_(bank[6, :3].index_select(2, perm6))
                bank[6, 3].copy_(bank[6, 3].index_select(0, perm6))
                bank[6, :3, :, B6_KEEP * 64:].zero_()
                bank[6, 3, B6_KEEP * 64:, :].zero_()
        if B7_GROUPS == 2 and B7_SYM44:
            _hperm = self.b7_hperm
            _cperm = (_hperm[:, None] * HD + torch.arange(HD, device=self.device)).flatten()
            self.ve[7].copy_(self.ve[7].index_select(1, _cperm))
            self.gates[7].copy_(self.gates[7].index_select(1, _hperm))
            if r == 7:
                for bank in banks:
                    bank[7, :3].copy_(bank[7, :3].index_select(2, _cperm))
                    bank[7, 3].copy_(bank[7, 3].index_select(0, _cperm))
        elif B7_GROUPS == 2:
            _v7 = self.square_bf_plain[7, 1].float().T.reshape(H, HD, D)
            _w7 = self.square_bf_plain[7, 2].float().reshape(H, HD, D)
            _p7 = _v7 @ _v7.mT
            _u7 = self.ve[7].float().reshape(-1, H, HD).transpose(0, 1)
            _p7 = _p7 + (_u7.mT @ _u7) * (512.0 / _u7.shape[1])
            _E7 = (_p7 * (_w7 @ _w7.mT)).sum((1, 2))
            _drop_gp0 = (_E7[0] + _E7[1]) < (_E7[2] + _E7[3])
            _pid = torch.arange(H, device=self.device)
            _pa = (_pid + 2) & 7
            _pb = torch.where(_pid < 2, _pid, torch.where(_pid < 6, _pid + 2, _pid - 4))
            _hperm = torch.where(_drop_gp0, _pa, _pb)
            _cperm = (_hperm[:, None] * HD + torch.arange(HD, device=self.device)).flatten()
            self.ve[7].copy_(self.ve[7].index_select(1, _cperm))
            self.ve[7][:, 384:512].zero_()
            self.gates[7].copy_(self.gates[7].index_select(1, _hperm))
            self.gates[7][:, 6:8].zero_()
            if r == 7:
                for bank in banks:
                    bank[7, :3].copy_(bank[7, :3].index_select(2, _cperm))
                    bank[7, 3].copy_(bank[7, 3].index_select(0, _cperm))
                    bank[7, :3, :, 384:512].zero_()
                    bank[7, 3, 384:512, :].zero_()
        block_r = cut_model.transformer.h[r]
        for kind in SQUARE:
            weight = block_r.get_submodule(kind).weight
            if (r == 0 and kind in ('attn.c_q', 'attn.c_proj')) or (r == 2 and kind in ('attn.c_v', 'attn.c_proj')) or (r == 6 and B6_KEEP == 0):
                weight.zero_()
            elif r == 0 and kind == 'attn.c_v':
                weight.zero_().fill_diagonal_(1.0)
            else:
                weight.copy_(self.w(r, kind).T)
        if r == 1:
            axis = self.wide_bf[1].float() @ self.wide_bf[0].float().square().sum(0)
            axis = axis / axis.norm().clamp_min(1e-12)
            weight = block_r.attn.c_q.weight
            key = block_r.attn.c_k.weight
            q = F.normalize((weight @ axis).view(H, HD), dim=-1)
            k = F.normalize((key @ axis).view(H, HD), dim=-1)
            q, k = concentrate_lag_filters(q, k)
            gate_qe = q * 64.0
            weight.copy_(gate_qe.view(H * HD, 1) * axis.view(1, -1))
            anvil.qk_step_ratio[0].zero_()
            response = k.view(H, 2, 8, 4)
            length = response.square().sum((1, 3), keepdim=True).sqrt().clamp_min(1e-12)
            b = (response / length).permute(0, 2, 1, 3).reshape(64, 8, 1)
            e = F.normalize(response.reshape(H, HD), dim=1).view(H, HD, 1)
            u = (axis * 64.0).view(1, 1, D).expand(H, 1, D)
            new_k = e @ u
            key.copy_(new_k.reshape(D, D))
            anvil.key_band_basis.copy_(b.reshape(H, 8, 2, 4).permute(0, 2, 1, 3).flatten())
            anvil.key_band_inputs.copy_(F.normalize(u, dim=-1).expand(-1, 8, -1).reshape(64, D))
            anvil.attn_send_views[0, 1].copy_(key)
            anvil.attn_self_recv_views[0, 1].copy_(key)
        if r in (1, 4, 5, 7) or (r == 6 and B6_KEEP > 0):
            block_r.attn.c_v.weight.mul_(VO_GAUGE)
            block_r.attn.c_proj.weight.div_(VO_GAUGE)
            for moments in banks[1:]:
                moments[r, 2].div_(VO_GAUGE)
                moments[r, 3].mul_(VO_GAUGE)
        if r in (1, 5, 7):
            axis = value_dc_axis(self.ve[r])
            v = block_r.attn.c_v.weight
            o = block_r.attn.c_proj.weight
            v.copy_(reflect_head_basis(v.T, axis).T)
            o.copy_(reflect_head_basis(o, axis))
            for moments in banks[1:]:
                vm, om = moments[r, 2], moments[r, 3]
                vm.copy_(reflect_head_basis(vm, axis))
                om.copy_(reflect_head_basis(om.T, axis).T)
        anvil.initialize_attn_publication(async_op=True)

    @torch.no_grad()
    def xfer_mlp_phase(self, cut_model, optimizer):
        anvil = optimizer.optimizers[0]
        r = self.rank
        block_r = cut_model.transformer.h[r]
        for kind in ('mlp.c_fc', 'mlp.c_proj'):
            block_r.get_submodule(kind).weight.copy_(self.w(r, kind).T)
        if r == 0:
            mean = self.wide_bf[1].float() @ self.wide_bf[0].float().square().sum(0)
            groups = mean.reshape(256, 2, 1)
            direction = groups / groups.norm(dim=1, keepdim=True).clamp_min(1e-12)
            anvil.writer_axis.copy_(direction)
            writer = block_r.mlp.c_proj.weight.view(256, 2, 2048)
            writer.copy_((writer * direction).sum(1, keepdim=True) * direction)
        anvil.mlp_publication.initialize(async_op=True)
        id_kernels.compose_lambdas_fast(self.lam_r, self.lam_0, cut_model.resid_lambdas, cut_model.x0_lambdas)
        for i in VE_BLOCKS:
            cut_model.transformer.h[i].attn.ve_gate.weight.copy_(self.gates[i].T)
        cut_model.value_embeds['3'].weight.copy_(self.ve[3] * VO_GAUGE)
        id_kernels.ve157_reflect_scale_fast(
            self.ve[1], self.ve[5], self.ve[7],
            cut_model.value_embeds['1'].weight, cut_model.value_embeds['5'].weight, cut_model.value_embeds['7'].weight,
            VO_GAUGE,
        )

    @torch.no_grad()
    def xfer_finish_phase(self, cut_model, optimizer):
        optimizer.refresh_adam_bf16()
        gg, vv = id_kernels.recenter_gate_logits(cut_model, optimizer, cut_mlp.INPUT_UNITS)
        cut_model.transformer.h[1].attn.ve_gate.weight.copy_(gg)
        optimizer._adam_bf16['transformer.h.1.attn.ve_gate'].copy_(gg)
        cut_model.value_embeds['1'].weight.copy_(vv)

    @torch.no_grad()
    def xfer_tail_phase(self, cut_model, optimizer, updater, prior_mass):
        anvil = optimizer.optimizers[0]
        r = self.rank
        cs = anvil.cut_symm
        name_of = {id(p): n for n, p in cut_model.named_parameters()}
        for params, state, _ in anvil.batches:
            per = len(params) // self.world
            for idx in range(r * per, (r + 1) * per):
                parts = name_of[id(params[idx])].split('.')
                kind = f'{parts[3]}.{parts[4]}'
                if (r in (0, 2, 3) and kind.startswith('attn.')) or (r == 6 and B6_KEEP == 0 and kind.startswith('attn.')) or (r == 1 and kind == 'attn.c_q'):
                    continue
                for key in ('slow', 'fast') if kind in SQUARE else ('fast', 'slow', 'energy'):
                    if (kind, key) != ('attn.c_q', 'fast'):
                        history = self.w(r, kind, (self.anvil['square'][key], self.anvil['wide'][key])).T
                        if key in ('fast', 'slow'):
                            history = history.float() * (1.0 / 256.0)
                        state[key][idx].copy_(history)
        k0, k1 = anvil.rank_groups[0]
        st0, st1 = anvil.batches[k0][1], anvil.batches[k1][1]
        sl_r = slice(r * 2, (r + 1) * 2)
        rs0 = anvil.rank_stores[0].view(self.world, 4, 512, 512)
        cs.handoff_f32[0:4].copy_(rs0[r])
        cs.handoff_f32[4:6].copy_(st0['fast'][sl_r])
        cs.handoff_f32[6:8].copy_(st0['slow'][sl_r])
        cs.handoff_f32[8:10].copy_(st1['fast'][sl_r])
        cs.handoff_f32[10:12].copy_(st1['slow'][sl_r])
        cs.pool.barrier(channel=0)
        for b_i in range(self.world):
            if b_i != r:
                rs0[b_i].copy_(cs.handoff_peers[b_i][0:4])
        if anvil.vo_blk is not None:
            bv = anvil.vo_blk
            if bv != r:
                sl_v = slice(bv * 2, (bv + 1) * 2)
                st1['fast'][sl_v].copy_(cs.handoff_peers[bv][8:10])
                st1['slow'][sl_v].copy_(cs.handoff_peers[bv][10:12])
        for bq in anvil.qk_blks:
            if bq != r:
                sl_q = slice(bq * 2, (bq + 1) * 2)
                st0['fast'][sl_q].copy_(cs.handoff_peers[bq][4:6])
                st0['slow'][sl_q].copy_(cs.handoff_peers[bq][6:8])
        cs.pool.barrier(channel=1)
        if anvil.vo_blk is not None:
            bv = anvil.vo_blk
            w1_vo = anvil.shard_view(anvil._vo_k, blk=bv)
            w0_fc = anvil.mlp_publication.received[bv][:2048 * 512].view(2048, 512)
            polar_kernels.refresh_vo_pullback_cheb6(w1_vo, w0_fc, anvil._vo_precond[1:], block_three=False, live_dim=(B6_KEEP * 64 if bv == 6 else (B7_KEEP * 64 if bv == 7 else 512)))
        if anvil._lag_refresh_graph is not None:
            _lg_g, _lg_s = (B7_GROUPS, 4 if B7_SYM44 else 2) if anvil._lag_blk == 7 else (8, 1)
            anvil._lag_factor.copy_(polar_kernels.qk_lag_factor(
                anvil.shard_view(anvil.rank_groups[0][0], blk=anvil._lag_blk), _lg_g, _lg_s))
        head_var = self.v1_t_shard
        updater._lm[2].copy_(head_var * prior_mass)

    def tensors(self):
        out = [self.square, self.wide, self.sq_q_w, self.sq_q_fast, self.sq_q_slow, self.sq_q_energy, self.sq_k_w, self.sq_k_fast, self.sq_k_slow, self.sq_k_energy, self.wte, self.lm_head, self.lm_t_shard, self.v1_t_shard, self.lam_r, self.lam_0, self.b7_hperm, *self.gates.values(),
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
    skip3 = 3 in retired
    n2_stack = torch.empty((L, m, D), device=dev, dtype=BF16)
    ve4, x0, mixed0, n1_0 = id_kernels.gather_id_embeddings(
        model.wte, model.owner_bank, idx, model.lam_r, model.lam_0,
        skip3=skip3, n1_0_out=(n2_stack[0] if skip3 else None))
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
        if i == 2 and 2 in retired:
            n1s.append(None)
            n2s.append(None)
            acts.append(None)
            continue
        if i == 3 and skip3:
            n1s.append(n1s[0])
            ve_gates.append(ve_gates[0])
            n2s.append(None)
            acts.append(None)
            continue
        if i == 0:
            mixed, n1 = mixed0, n1_0
        elif i == 4 and 2 in retired:
            streams[1], streams[2], streams[3], mixed, n1 = forward_kernels.id_b23_skip_mix_and_norm(
                x, pending, x0, model.lam_r, model.lam_0)
        elif i == 4 and skip3:
            s2, s3, mixed, n1 = forward_kernels.id_b3_skip_mix_and_norm(x, pending, x0, model.lam_r, model.lam_0)
            streams[2] = s2
            streams[3] = s3
        else:
            prev_s = torch.empty((m, D), device=dev, dtype=BF16)
            mixed, n1 = forward_kernels.id_mix_and_norm(
                x, pending, x0, model.lam_r, model.lam_0, i, prev_s,
                norm_out=(n2_stack[6] if (i == 6 and B6_ATTN_OFF) else None))
            streams[i - 1] = prev_s
        n1s.append(n1)
        if i == 0 and skip3:
            mids[0] = x = mixed; n2s.append(n2_stack[0]); act = acts_stack[0]; forward_kernels.id_mlp_fc_act(n1, model.wide_bf[0], hiddens_stack[0], act); acts.append(act); pending = torch.mm(act, model.wide_bf[1].T); continue
        if i == 6 and B6_ATTN_OFF:
            mids[6] = x = mixed; n2s.append(n2_stack[6]); act = acts_stack[6]; forward_kernels.id_mlp_fc_act(n1, model.wide_bf[12], hiddens_stack[6], act); acts.append(act); pending = torch.mm(act, model.wide_bf[13].T); continue
        wk_i, wv_i, c_proj_w = model.square_bf[i, 1:] if shaping else model.square_bf_plain[i]
        ve, w_gate = (ve4[i // 2], model.gates_bf[i]) if i in VE_BLOCKS else (None, None)
        z = forward_kernels.id_qkv_proj_prep_slot(
            n1, model.square_bf[i, 0], wk_i, wv_i, ve, w_gate, cos, sin,
            q_all, k_all, v_all, query_inv_scale, key_inv_scale,
            i, b, t, shaping and not WIDE_ON)
        if i in VE_BLOCKS:
            ve_gates.append(z)
        window = t if (t <= SEQ // 2 or i % 4 == 3) else SEQ // 2
        if i == 7 and WIDE_ON and not B7_SYM44:
            fixed_attention.run_fa_paired(q_all, k_all, v_all, lse_all,
                i, window, out=o_all[i], bs=64, groups=3)
        else:
            fixed_attention.attention_lse_slot(q_all, k_all, v_all, lse_all, i, window, out=o_all[i])
        attn_out = torch.mm(o_all[i].view(m, D), c_proj_w)
        if i in retired:
            x, pending = mixed, attn_out
            n2s.append(None)
            acts.append(None)
            continue
        x, n2 = forward_kernels.id_add_and_norm(mixed, attn_out, norm_out=n2_stack[i])
        mids[i] = x
        n2s.append(n2)
        act = acts_stack[i]
        forward_kernels.id_mlp_fc_act(n2, model.wide_bf[2 * i], hiddens_stack[i], act)
        acts.append(act)
        pending = torch.mm(act, model.wide_bf[2 * i + 1].T)
    streams[L - 1], final_bf, ro_stats = forward_kernels.id_add_and_norm_ro(x, pending, EPS)
    raw_f32 = F.linear(final_bf, model.lm_head_t_bf)
    return (x0, streams, n1s, n2s, n2_stack, acts, hiddens_stack, ve_gates, ve4, final_bf, raw_f32,
            q_all, k_all, v_all, query_inv_scale, key_inv_scale, lse_all, o_all, mids, ro_stats)


def early_wide_chain(model, n, hiddens, ct_e4, ct_sc, s8, n2s, credb, acts, retired, lr_scale=1.0, wide=False, n2_f8_t=None, shared_ct=None):
    side = model.wide_stream
    side.wait_stream(torch.cuda.current_stream())
    for z in (hiddens, ct_e4, ct_sc, s8, model.id_cproj_f8, model.id_cproj_sc, credb, shared_ct, n2_f8_t,
              *(x for x in acts if x is not None)):
        if z is not None:
            z.record_stream(side)
    with torch.cuda.stream(side):
        id_p2p_gather.mm_wide_step(model, n, hiddens, ct_e4, ct_sc, s8, n2s, credb, acts, retired,
                                   sys.modules[__name__], lr_scale=lr_scale, wide=wide, n2_f8_t=n2_f8_t, shared_ct=shared_ct)
    return None


def identity_grad(model, idx, targets, rows_total, at, at_wide=None, run_id_frame=False):
    """Measure Identity credits on this rank’s rows and launch their gradient collectives.
    Return the clean losses and global token count."""
    t = idx.shape[1]
    n, m = rows_total * t, idx.numel()
    rope32 = model.rope[t]
    retired = model.retired
    anvil_scale = ID_WIDE_ANVIL_SCALE if WIDE_ON else 1.0
    lr_s = ID_WIDE_LR_SCALE if WIDE_ON else 1.0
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
    if not hasattr(model, 'wide_stream'):
        model.wide_stream = torch.cuda.Stream()
    ws = model.wide_stream
    ws.wait_stream(main)
    with torch.cuda.stream(ws):
        cut_mlp.prepare_cproj_fp8_into(
            model.wide_bf[1::2], model.id_cproj_maxbits, model.id_cproj_f8, model.id_cproj_sc, retired=retired
        )
        if REPLAY_ON:
            pre_static = id_mlp_replay.prepare_r76_static(model.wide_bf, model.lm_head_t_f32.T, model.step_t)
    (x0, streams, n1s, n2s, n2_stack, acts, hiddens, ve_gates, ve4, final_bf, raw_f32,
     q_all, k_all, v_all, query_inv_scale, key_inv_scale, lse_all, o_all, mids, ro_stats) = forward_impl(
        model, idx, *rope32, SHAPING_ON, retired)
    y = targets.reshape(-1)
    signs, classes = identity_batches.draws(model.step_t, model.rank, rows=2 if WIDE_ON else 1)
    hs = model.head_stream
    def _id_on_head_ready(h):
        hs.wait_stream(main)
        final_bf.record_stream(hs)
        h.record_stream(hs)
        with torch.cuda.stream(hs):
            id_kernels.staged_head_product_t(
                final_bf, h, model.owner_early_wire[model.wte.numel():].view(VOCAB, D))
    if REPLAY_ON:
        main.wait_stream(model.wide_stream)
        for z in pre_static:
            z.record_stream(main)
        ws = model.wide_stream
        ws.wait_stream(main)
        hiddens.record_stream(ws)
        for _a in (acts[6], acts[7]):
            if _a is not None: _a.record_stream(ws)
        n2_stack.record_stream(ws)
        with torch.cuda.stream(ws):
            pre_routes = id_mlp_replay.prepare_r76_routes(hiddens, acts)
            n2_f8_t = id_kernels.prepare_id_n2_e4m3_t(n2_stack, retired=retired)
        token_losses, head_data, credit_top, id_moments, target_z = clean_anchor.readout(
            streams[L - 1], y, model.lm_head_t_bf, signs, classes, None, EPS, raw_f32, precomputed=ro_stats, id_w_msq=pre_static[0], bf16_credit=True, on_head_ready=_id_on_head_ready)
        main.wait_stream(ws)
        for z in pre_routes:
            z.record_stream(main)
        credb, credb_mlp, a_e4, a_scales, emb_credit = id_mlp_replay.compute_telescopic_credits(
            mids, hiddens, model.wide_bf, streams, x0, final_bf, model.lm_head_t_f32.T, y, target_z, id_moments,
            model.lam_r, model.lam_0, credit_top, model.step_t, model.grad['lam_r'], model.grad['lam_0'],
            delta_scale=(1.0 if WIDE_ON else 3.0), pre_static=pre_static, pre_routes=pre_routes, skip3=(3 in retired))
        early_wide_chain(model, n, hiddens, a_e4, a_scales, model.lam_r, n2s, credb_mlp, acts, retired,
                         lr_scale=anvil_scale, wide=WIDE_ON, n2_f8_t=n2_f8_t)
        wte_credit, wte_gain = emb_credit, model.one_gain
    else:
        ws = model.wide_stream
        ws.wait_stream(main)
        n2_stack.record_stream(ws)
        with torch.cuda.stream(ws):
            n2_f8_t = id_kernels.prepare_id_n2_e4m3_t(n2_stack, retired=retired)
        token_losses, head_data, credit_top, _, _ = clean_anchor.readout(
            streams[L - 1], y, model.lm_head_t_bf, signs, classes, None, EPS, raw_f32,
            precomputed=ro_stats, id_w_msq=model.lm_msq, need_moments=False, bf16_credit=True, on_head_ready=_id_on_head_ready)
        c_x0_gain, ct_e4, ct_sc, s8 = id_kernels.block_and_scalar_credits_nocred(
            credit_top, x0, *streams[:L - 1], model.lam_r, model.lam_0, model.grad['lam_r'], model.grad['lam_0'])
        credb = None
        early_wide_chain(model, n, hiddens, ct_e4, ct_sc, s8, n2s, None, acts, retired,
                         lr_scale=anvil_scale, wide=WIDE_ON, n2_f8_t=n2_f8_t, shared_ct=credit_top)
        wte_credit, wte_gain = credit_top, c_x0_gain
    wide_ck_frz = (not SHAPING_ON)
    train_q = SHAPING_ON and not WIDE_ON
    first = 0 if train_q else (2 if wide_ck_frz else 1)  # of a block's [c_q, c_k, c_v, c_proj], the first this update trains
    c_proj_bf = model.square_bf[:, 3] if SHAPING_ON else model.square_bf_plain[:, 2]
    skip2 = (2 in retired)
    skip6 = B6_ATTN_OFF
    if REPLAY_ON:
        targets_o = id_kernels.targets_o_layers(credb, c_proj_bf, skip0=(3 in retired), skip3=(3 in retired), skip6=skip6, skip2=skip2)
    else:
        targets_o = id_kernels.targets_o_layers_shared(credit_top, c_proj_bf, s8, model._scaled_cproj_buf, skip0=(3 in retired), skip3=(3 in retired), skip6=skip6, skip2=skip2)
    lexical, boundaries, wte_pos = identity_batches.prepare(model, ve_gates, at_wide if WIDE_ON else at, wide=WIDE_ON)
    hs.wait_stream(main)
    if run_id_frame:
        hs.wait_stream(model.prep_stream)
    for _z in (wte_credit, wte_gain, wte_pos, boundaries):
        _z.record_stream(hs)
    with torch.cuda.stream(hs):
        id_kernels.wte_csr_to_bf16(wte_credit, wte_gain, wte_pos, boundaries, model.owner_early_wire[:model.wte.numel()])
        id_fast_kernels.id_adam_early_sharded_mm(
            model, n, SHAPING_ON, lr_s, WIDE_ON, has_proj=bool(retired), write_f32=(not SHAPING_ON))
    got2 = torch.empty(3, L, m, H, HD, device=idx.device, dtype=BF16)
    skip_gate_sync = 3 in retired
    skip3 = 3 in retired
    # Keep full KVO but omit Q in upper blocks. Use the fixed-attention
    # linear value scan from the tail for all locked lower blocks.
    locked = WIDE_KEY_LOCK_COUNT if WIDE_ON and SHAPING_ON else 0
    if train_q:
        hub_out, query_positions, query_ht = identity_batches.query_survey(
            targets_o, o_all, model.step_t, model.rank, group=(4 if WIDE_ON else 2), skip0=skip_gate_sync, skip3=skip3, skip6=skip6, skip2=skip2)
        assert t <= SEQ // 2  # Identity's query scan covers the context with a causal mask.
        moment_kernels._moment_query_scores(
            q_all, k_all, v_all, targets_o, query_inv_scale, *rope32,
            lse_all, hub_out, got2[0], model.step_t, skip0=skip_gate_sync, skip3=skip3, skip6=skip6, skip2=skip2,
            query_positions=query_positions, query_ht=query_ht, quarter=WIDE_ON)
        moment_kernels.moment_key_scores(
            q_all, k_all, v_all, targets_o, key_inv_scale, *rope32,
            lse_all, hub_out, got2[1], got2[2], short_window=SEQ // 2, lexical=lexical, step_t=model.step_t, skip0=skip_gate_sync, skip3=skip3, skip6=skip6, skip2=skip2)
    elif wide_ck_frz:
        moment_kernels.moment_key_l1_only(
            q_all, k_all, targets_o, lse_all, got2[2],
            short_window=SEQ // 2, lexical=lexical, step_t=model.step_t,
            id_start_blk=int(skip_gate_sync), num_blks=L - int(skip_gate_sync) - int(skip3) - int(skip6), skip3=skip3, skip6=skip6, skip2=skip2)
    else:
        k_start = 1 + locked
        hub_out = identity_batches.hub_dot(targets_o, o_all, skip0=k_start, skip3=skip3, skip6=skip6)
        moment_kernels.moment_key_scores(
            q_all[:7], k_all[:7], v_all[:7], targets_o[:7], key_inv_scale[:7], *rope32,
            lse_all[:7], hub_out[:7], got2[1], got2[2], short_window=SEQ // 2, lexical=lexical, step_t=model.step_t, skip0=k_start, skip3=skip3, skip6=skip6)
        moment_kernels.moment_key_l1_only(
            q_all, k_all, targets_o, lse_all, got2[2],
            short_window=SEQ // 2, lexical=lexical, step_t=model.step_t,
            id_start_blk=7, num_blks=1)
        if locked:
            moment_kernels.moment_key_l1_only(
                q_all, k_all, targets_o, lse_all, got2[2],
                short_window=SEQ // 2, lexical=lexical, step_t=model.step_t,
                id_start_blk=1, num_blks=locked, skip3=skip3, skip2=skip2)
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
    sq_b = [x for i in range(L) for x in (*(got2[j, i].view(m, D) for j in range(first, 3)), (credb[i] if REPLAY_ON else credit_top))]
    live = [j for j in range((4 - first) * int(skip_gate_sync), L * (4 - first))
            if (not skip3 or j // (4 - first) != 3) and (not skip6 or j // (4 - first) != 6) and (not skip2 or j // (4 - first) != 2)]
    lock_end = locked + int(locked > 2)
    if locked:
        live = [j for j in live if lock_end < j // 3 < 7 or j % 3 >= 1]
    id_kernels.at_b_layers([sq_a[j] for j in live], [sq_b[j] for j in live], [sq_grad[j] for j in live])
    ss = model.side_stream
    ss.wait_stream(main)
    if frame_mat_done is not None:
        ss.wait_event(frame_mat_done)
    if not REPLAY_ON:
        s8.record_stream(ss)
    with torch.cuda.stream(ss):
        p2p.mm_pool.barrier(channel=2)
        if (SHAPING_ON or (not skip3) or (model.rank != 3)):
            id_p2p_gather.mm_sq_step(model, n, SHAPING_ON, anvil_scale, WIDE_ON, wide_ck_freeze=wide_ck_frz,
                                     train_q=train_q, lock_k=locked and (model.rank <= lock_end or model.rank == 7),
                                     s8_o=(None if REPLAY_ON else s8), skip6=skip6)
    id_kernels.value_gate_credits_into(ve_gates, ve4, [got2[2, i] for i in VE_BLOCKS], [n1s[i] for i in VE_BLOCKS],
                                       [model.grad[f'gate{i}'] for i in VE_BLOCKS], skip3=skip3)
    e0, e1 = model.owner_early_end, model.owner_ve_start
    p2p.small_sym[:1040].copy_(model.flat_grad[e0:e1])
    return token_losses, n


ID_DECAY = 90  # the identity phase's last ID_DECAY updates (166-255): its Adam and ANVIL rates fall linearly towards ID_DECAY_FINAL
ID_DECAY_FINAL = 0.85


def id_rate_scale(step_t):
    left = (IDENTITY_UPDATES - step_t) / ID_DECAY
    return ID_DECAY_FINAL + (1 - ID_DECAY_FINAL) * torch.clamp(left, max=1.0)


@torch.no_grad()
def word_radius_into(model, out_wte):
    w = model.wte.float()
    vh = model.v1_mean.clamp_min(1.e-30)
    s = vh.log2()
    sv = torch.sort(s).values
    q25 = 0.25 * sv[1023] + 0.75 * sv[1024]
    q50 = 0.50 * sv[2047] + 0.50 * sv[2048]
    q75 = 0.75 * sv[3071] + 0.25 * sv[3072]
    z = ((s - q50) / (q75 - q25).clamp_min(1.e-6)).clamp(-2.5, 2.5)
    scale = (0.6 * z).clamp(-1.5, 1.5).exp2()
    out_wte.copy_((scale[:, None] * w).to(out_wte.dtype))
    return z[:, None]


def update_id_frame(model):
    def center(z):
        z = z.float()
        return F.normalize(z - z.mean(0), dim=1).to(BF16)
    x = center(model.lm_head_t_bf)
    y = center(model.wte)
    xy = torch.mm(x.mT, y, out_dtype=F32)
    M = torch.stack((torch.mm(x.mT, x, out_dtype=F32), torch.mm(y.mT, y, out_dtype=F32)))
    Ib = torch.eye(D, device=M.device, dtype=F32).unsqueeze(0).expand(2, D, D)
    M = M + (0.2 * M.diagonal(dim1=1, dim2=2).mean(1, keepdim=True).clamp_min(1.e-20).unsqueeze(-1)) * Ib
    scale = M.abs().sum(1).amax(1, keepdim=True).clamp_min(1.e-20).unsqueeze(-1)
    Y, Z, I15 = M / scale, Ib.clone(), 1.5 * Ib
    C = torch.empty_like(Y); Y2 = torch.empty_like(Y); Z2 = torch.empty_like(Z)
    for _ in range(9):
        torch.baddbmm(I15, Z, Y, beta=1.0, alpha=-0.5, out=C)
        torch.bmm(Y, C, out=Y2); torch.bmm(C, Z, out=Z2)
        Y, Y2 = Y2, Y; Z, Z2 = Z2, Z
    inv = (0.5 * Z + 0.5 * Z.transpose(1, 2)) * scale.rsqrt(); T = (inv[0] @ xy) @ inv[1]
    model.observed_frame.copy_(T * ((D / (T * T).sum().clamp_min(1e-24)).sqrt()))


def train_step(model, run_id_frame=False):
    if run_id_frame:
        ps = model.prep_stream; ps.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(ps): update_id_frame(model)
    at = model.narrow_step_t.long().view(1)
    length = 1024 if SHAPING_ON else ID_SEQ_LEN
    if WIDE_ON:
        at_wide = model.wide_step_t.long().view(1)
        mine = model.wide_rows_local.index_select(0, at_wide)[0]
        idx, tgt = mine[:, :-1].contiguous().view(-1, length), mine[:, 1:].contiguous().view(-1, length)
        token_losses, n = identity_grad(model, idx, tgt, BATCH * idx.shape[0], at, at_wide=at_wide, run_id_frame=run_id_frame)
        lr_s, wi_f = ID_WIDE_LR_SCALE, True
    else:
        row_mine = model.rows_local.index_select(0, at)[0]
        idx, tgt = row_mine[:-1].view(-1, length), row_mine[1:].view(-1, length)
        token_losses, n = identity_grad(model, idx, tgt, BATCH * idx.shape[0], at, run_id_frame=run_id_frame)
        lr_s, wi_f = 1.0, False
    p2p = model.owner_stats_p2p
    main = torch.cuda.current_stream()
    p2p.mm_pool.barrier(channel=4)
    e0, e1 = model.owner_early_end, model.owner_ve_start
    id_p2p_gather._mm_f32_1040_k[(1,)](p2p.sm_mc, model.flat_grad[e0:e1], num_warps=4)
    ps, gs, _ = zip(*model.adam[2:8])
    id_fast_kernels.id_adam_small(list(ps), list(gs), [model.gates_bf[i] for i in VE_BLOCKS], n,
                                  model.m[2:8], model.v[2:8], model.step_t, lr_s, wi_f, skip3=(3 in model.retired))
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
    source = tail_rows.view(-1, identity_batches.WINDOW, *tail_rows.shape[1:])
    counts = identity_batches.edge_counts(source)
    order = identity_batches.choose(counts, *tables)
    offsets = torch.arange(len(source), device=tail_rows.device)[:, None] * identity_batches.WINDOW
    physical = (order + offsets).flatten()
    tail_rows.copy_(tail_rows.index_select(0, physical))
    wide_rows.copy_(torch.stack((tail_rows[0::2], tail_rows[1::2]), dim=2).reshape_as(wide_rows))


class IdentityPhase:
    """Capture the Identity graphs on random rows and restore the training state.
    Each donor retires at its scheduled update, and wide steps pack 16 rows (2 per GPU)."""
    def __init__(self, device, rank, world):
        self.order = np.random.default_rng((SEED + 1, 0)).permutation(TRAIN_ROWS)
        count = IDENTITY_UPDATES * BATCH
        self.order[:count] = identity_batches.arrange(self.order[:count], BATCH, SEED)
        model = self.model = Model(device, rank, world)
        snapshot = [x.clone() for x in model.tensors()]
        global SHAPING_ON, WIDE_ON, REPLAY_ON, B6_ATTN_OFF
        narrow_steps = torch.arange(0, NARROW_UPDATES, device=device, dtype=F32)
        wide_steps = torch.arange(NARROW_UPDATES, IDENTITY_UPDATES, 2, device=device, dtype=F32)
        schedule = (
            (0, (), False, True),
            (32, (3,), False, True),
            (B2_RETIRE_STEP, (2, 3), False, True),
            (NARROW_UPDATES, (2, 3), True, True),
            (SHAPING_END_STEP, (2, 3), True, False),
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
        identity_batches.allocate(model)
        self.spacing_tables = identity_batches.tables(device)
        self.prep_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.prep_stream):
            arrange_tail_and_pack(model.tail_rows.clone(), model.wide_rows.clone(), self.spacing_tables)
        torch.cuda.current_stream().wait_stream(self.prep_stream)
        model.lexical_peers = id_p2p_gather.LexicalExchange(model, p2p_group)
        side = torch.cuda.Stream()
        self.graphs = {}
        self.replay_graphs = {}
        self._cons_graphs = {}
        self._frame_graphs = {}
        pool = None
        try:
            for start, retired, wide, shaping in schedule:
                SHAPING_ON = shaping
                WIDE_ON = wide
                B6_ATTN_OFF = (start >= ID_B6_RETIRE_STEP)
                model.retired = retired
                if start in (32, B2_RETIRE_STEP):
                    _cd, _cr, _cret = (3, 4, (3,)) if start == 32 else (2, 1, (2, 3))
                    side.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(side):
                        for _ in range(2):
                            model.consolidate_units(_cd, _cr, retired=_cret)
                    torch.cuda.current_stream().wait_stream(side)
                    torch.cuda.synchronize()
                    _cg = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(_cg):
                        model.consolidate_units(_cd, _cr, retired=_cret)
                    self._cons_graphs[start] = _cg
                    torch.cuda.synchronize()
                if start == NARROW_UPDATES:
                    side.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(side):
                        tie_last_routes(model)
                    torch.cuda.synchronize()
                    _e7_g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(_e7_g):
                        tie_last_routes(model)
                    self._cons_graphs[start] = _e7_g
                    torch.cuda.synchronize()
                model.square_bf_plain.copy_(model.square_bf[:, 1:4])
                for replay_flag, target in ((False, self.graphs), (True, self.replay_graphs)):
                    if replay_flag and start < SHAPING_END_STEP:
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
                    if start in (32, B2_RETIRE_STEP) and not replay_flag:
                        side.wait_stream(torch.cuda.current_stream())
                        with torch.cuda.stream(side):
                            for _ in range(2): train_step(model, run_id_frame=True)
                        torch.cuda.current_stream().wait_stream(side); torch.cuda.synchronize(); torch._C._cuda_clearCublasWorkspaces()
                        frame = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(frame, pool=pool):
                            train_step(model, run_id_frame=True)
                        attention_wire.flush_pending_tables()
                        pool = frame.pool()
                        self._frame_graphs[32 if start == 32 else 96] = frame
        finally:
            SHAPING_ON = True
            WIDE_ON = False
            REPLAY_ON = False
            B6_ATTN_OFF = False
        update_id_frame(model)
        word_radius_into(model, model.wte)
        model.observed_frame.zero_()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(2):
                id_p2p_gather.return_sq_q_from_idle(model, no_two=True)
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        self._sq_return_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._sq_return_graph):
            id_p2p_gather.return_sq_q_from_idle(model, no_two=True)
        with torch.cuda.stream(side):
            for _ in range(2):
                id_p2p_gather.migrate_sq_k46_to_idle(model)
                id_p2p_gather.return_sq_k46_from_idle(model)
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        self._sq_k46_mig_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._sq_k46_mig_graph):
            id_p2p_gather.migrate_sq_k46_to_idle(model)
        self._sq_k46_ret_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._sq_k46_ret_graph):
            id_p2p_gather.return_sq_k46_from_idle(model)
        torch.cuda.synchronize()
        # Restore the fresh state: weights, optimizer state, bf16 copies and the update counters.
        with torch.no_grad():
            for x, saved in zip(model.tensors(), snapshot):
                x.copy_(saved)
            model.cast_all()
            model.step_t.zero_()
            model.narrow_step_t.zero_()
            model.wide_step_t.zero_()
            model.pair_axis.copy_(model.pair_axis_seed)
            model.owner_stats_p2p.dc_previous.zero_()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(2):
                id_fast_kernels.publish_lm_f32_and_v1m(model)
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        self._pub_lm_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._pub_lm_graph):
            id_fast_kernels.publish_lm_f32_and_v1m(model)
        torch.cuda.synchronize()
        (self._pa_graph, self._init_prefix_graph, self._tail_prep_early_graph,
         self._tail_finish_early_graph, self._tail_prep_late_graph,
         self._tail_finish_late_graph) = id_p2p_gather.capture_init_graphs(model, side, identity_batches, self.prep_stream)
        if rank == 0:
            model.input_units()
        if rank == 3:
            model.block_head_order()
        torch.cuda.synchronize()
        dist.barrier()
    def bind_rows(self, rows):
        batches = rows[np.sort(self.order[:IDENTITY_UPDATES * BATCH].reshape(IDENTITY_UPDATES, BATCH), axis=1)]
        with torch.no_grad():
            self.model.rows.copy_(torch.from_numpy(batches[:NARROW_UPDATES]))
            self.model.rows_local.copy_(self.model.rows[:, self.model.rank])
            self.model.tail_rows.zero_()
            self.model.tail_rows[:2 * TOTAL_WIDE_STEPS].copy_(torch.from_numpy(batches[NARROW_UPDATES:NARROW_UPDATES + 2 * TOTAL_WIDE_STEPS]))
    def run(self, on_started=None):
        self._init_prefix_graph.replay()
        self.prep_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.prep_stream):
            self._tail_prep_early_graph.replay()
        graph = self.graphs[0]
        rgraph = None
        pa3_step = NARROW_UPDATES + WIDE_SHAPING_STEPS // 2
        for i in range(ACTUAL_IDENTITY_STEPS):
            if i == 1 and on_started is not None:
                on_started()
            if i == 4:
                torch.cuda.current_stream().wait_stream(self.prep_stream)
                self._tail_finish_early_graph.replay()
                self.prep_stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(self.prep_stream):
                    self._tail_prep_late_graph.replay()
            if i == 32:
                torch.cuda.current_stream().wait_stream(self.prep_stream)
                self._tail_finish_late_graph.replay()
            if i == 36:
                self.prep_stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(self.prep_stream):
                    arrange_tail_and_pack(self.model.tail_rows, self.model.wide_rows, self.spacing_tables)
                    self.model.wide_rows_local.copy_(self.model.wide_rows[:, 2 * self.model.rank:2 * self.model.rank + 2])
                    identity_batches.bind_training_plan_wide(self.model)
                    self.model.lexical_peers.prep_wide_local(self.model.wide_lexical_plan[1])
            if i == 95:
                torch.cuda.current_stream().wait_stream(self.prep_stream)
            if i in (32, 96, pa3_step):
                self.model.pair_axis_cur.copy_(self.model.square_bf[1::2, 3])
                self.model.owner_stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(self.model.owner_stream):
                    self._pa_graph.replay()
            if i == NARROW_UPDATES:
                self._sq_return_graph.replay()
            if i in self._cons_graphs:
                self._cons_graphs[i].replay()
            if i == NARROW_UPDATES:
                self._sq_k46_mig_graph.replay()
                self.model.lexical_peers.finish_wide_masks()
            if i == SHAPING_END_STEP:
                self._sq_k46_ret_graph.replay()
                self.model.square_bf_plain.copy_(self.model.square_bf[:, 1:4])
                self._pub_lm_graph.replay()
                rgraph = None
            graph = self.graphs.get(i, graph)
            if i in self.replay_graphs:
                rgraph = self.replay_graphs[i]
            if i in self._frame_graphs: self._frame_graphs[i].replay()
            elif rgraph is not None and i >= SHAPING_END_STEP:
                rgraph.replay()
            else:
                graph.replay()
    def close(self):
        """Drops the graphs and the model (called after the timer, before validation)."""
        self.graphs.clear()
        self.replay_graphs.clear()
        self._cons_graphs.clear()
        self._frame_graphs.clear()
        self._pub_lm_graph = self._pa_graph = self._init_prefix_graph = self._tail_prep_early_graph = self._tail_finish_early_graph = self._tail_prep_late_graph = self._tail_finish_late_graph = None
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
    bho_wins = [(begin, min(begin + 32, hi)) for lo, hi in spans for begin in range(lo, hi, 32)]
    bho_perms = plan_host.ema_order_batch(hist, inverse_scale, bho_wins, rho=0.75, sign=settings.batch_history_sign)
    for (begin, end), p in zip(bho_wins, bho_perms):
        permutation[begin:end] = begin + p
    if not np.array_equal(np.sort(permutation), np.arange(len(batches))):
        raise RuntimeError('Cut optimizer batch permutation is incomplete')
    return batches[permutation].reshape(-1)


def _stage_herd_windows(used_len, settings, frz0_steps=36):
    es_n = ES_PLAN_STEPS
    ws_n = WIDE_SHORT_UPDATES
    b16 = settings.wide_rows
    b32 = 2 * settings.wide_rows
    es_end = es_n * b16
    ws_end = es_end + ws_n * b32
    lg_n = (used_len - ws_end) // b32
    f0 = min(frz0_steps, lg_n)
    f1 = lg_n - f0
    es_wins = [(lo * b16, min(16, es_n - lo), b16) for lo in range(0, es_n, 16)]
    ws_ramp = min(96, ws_n)
    ws_wins = [(es_end + lo * b32, min(16, ws_ramp - lo), b32) for lo in range(0, ws_ramp, 16)]
    ws_flat = ws_n - ws_ramp
    if ws_flat > 0:
        half_w = ws_flat // 2
        if half_w >= 16:
            ws_wins.append((es_end + ws_ramp * b32, half_w, b32))
            ws_wins.append((es_end + (ws_ramp + half_w) * b32, ws_flat - half_w, b32))
        else:
            ws_wins.append((es_end + ws_ramp * b32, ws_flat, b32))
    lg_wins = []
    if f0 > 0:
        lg_wins.append((ws_end, f0, b32))
    if f1 > 0:
        off_f1 = ws_end + f0 * b32
        n_split = 3 if f1 >= 60 else (2 if f1 >= 36 else 1)
        cur = 0
        for s_i in range(n_split):
            nxt = (f1 * (s_i + 1)) // n_split
            lg_wins.append((off_f1 + cur * b32, nxt - cur, b32))
            cur = nxt
    return es_n, ws_n, lg_n, f0, es_end, ws_end, ws_ramp, es_wins, ws_wins, lg_wins


HERD_KWARGS = dict(rho=0.75, use_min_k=1, swap_frac_pct=50, gamma=0.5, near_pen=250.0)


def _herd_stage_es(all_tokens, used_np, difficulty, es_wins, es_n, b16, inv16, n_vocab,
                   rho=0.75, use_min_k=1, swap_frac_pct=50, gamma=0.5, near_pen=250.0):
    rel_wins = [(o0, W, B) for o0, W, B in es_wins]
    herded, es_h = plan_host.herd_windows_v2(
        all_tokens, used_np[:es_n * b16], difficulty, rel_wins, n_vocab,
        n_strata=8, use_min_k=use_min_k, swap_frac_pct=swap_frac_pct, gamma=gamma, near_pen=near_pen)
    es_b = herded.reshape(es_n, b16)
    e_wins = [(lo, min(lo + 16, es_n)) for lo in range(0, es_n, 16)]
    e_perms = plan_host.ema_order_batch(es_h, inv16, e_wins, rho=rho, sign=-1)
    es_out = np.empty_like(es_b)
    for (lo, hi), p in zip(e_wins, e_perms):
        es_out[lo:hi] = es_b[lo:hi][p]
    early = torch.from_numpy(es_out)
    offset = ES_PLAN_STEPS // 2
    shift = offset + (2 * torch.arange(ES_EXCHANGE) + 1) * (ES_PLAN_STEPS - offset) // (2 * ES_EXCHANGE)
    keep = torch.ones(ES_PLAN_STEPS, dtype=torch.bool)
    keep[shift] = False
    n = ES_EXCHANGE // 2
    pairs = torch.cat((early[shift[:n]], early[shift[n:].flip(0)]), dim=1)
    return early[keep].reshape(-1).contiguous(), pairs.contiguous()


def _herd_stage_ws(all_tokens, used_np, difficulty, ws_wins, es_end, ws_end, ws_n, ws_ramp, b32, inv32, n_vocab,
                   rho=0.75, use_min_k=1, swap_frac_pct=50, gamma=0.5, near_pen=250.0):
    rel_wins = [(o0 - es_end, W, B) for o0, W, B in ws_wins]
    herded, ws_h = plan_host.herd_windows_v2(
        all_tokens, used_np[es_end:ws_end], difficulty, rel_wins, n_vocab,
        n_strata=8, use_min_k=use_min_k, swap_frac_pct=swap_frac_pct, gamma=gamma, near_pen=near_pen)
    ws_b = herded.reshape(ws_n, b32)
    w_wins = [(lo, min(lo + 16, ws_ramp)) for lo in range(0, ws_ramp, 16)]
    if ws_n > ws_ramp:
        w_wins.append((ws_ramp, ws_n))
    w_perms = plan_host.ema_order_batch(ws_h, inv32, w_wins, rho=rho, sign=-1)
    ws_out = np.empty_like(ws_b)
    for (lo, hi), p in zip(w_wins, w_perms):
        ws_out[lo:hi] = ws_b[lo:hi][p]
    return torch.from_numpy(ws_out.reshape(-1)).contiguous()


def _herd_stage_long(all_tokens, used_np, difficulty, lg_wins, ws_end, lg_n, f0, b32, inv32, es_pairs, n_vocab,
                     rho=0.75, use_min_k=1, swap_frac_pct=50, gamma=0.5, near_pen=250.0):
    rel_wins = [(o0 - ws_end, W, B) for o0, W, B in lg_wins]
    herded, lg_h = plan_host.herd_windows_v2(
        all_tokens, used_np[ws_end:], difficulty, rel_wins, n_vocab,
        n_strata=8, use_min_k=use_min_k, swap_frac_pct=swap_frac_pct, gamma=gamma, near_pen=near_pen)
    lg_b = herded.reshape(lg_n, b32)
    l_wins = []
    if f0 > 0:
        l_wins.append((0, f0))
    if lg_n > f0:
        l_wins.append((f0, lg_n))
    l_perms = plan_host.ema_order_batch(lg_h, inv32, l_wins, rho=rho, sign=-1)
    lg_out = np.empty_like(lg_b)
    for (lo, hi), p in zip(l_wins, l_perms):
        lg_out[lo:hi] = lg_b[lo:hi][p]
    lg_t = torch.from_numpy(lg_out)
    frz0_t = lg_t[:f0]
    late = lg_t[f0:]
    n = len(es_pairs)
    merged = late.new_empty((len(late) + n, b32))
    slots = torch.zeros(len(merged), dtype=torch.bool)
    slots[(2 * torch.arange(n) + 1) * len(merged) // (2 * n)] = True
    merged[slots] = es_pairs
    merged[~slots] = late
    return torch.cat((frz0_t.reshape(-1), merged.reshape(-1))).contiguous()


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
    rows, length = USED_ID_ROWS, settings.model.sequence_len
    records = [dict(step=ACTUAL_IDENTITY_STEPS, phase='identity', phase_step=ACTUAL_IDENTITY_STEPS, seqs=rows,
                    tokens=rows * length, train_loss=identity_loss, train_seconds=round(identity_seconds, 2))]
    for step, (group, loss, peak) in enumerate(zip(updates, cut_losses, cut_peaks, strict=True), 1):
        seqs = rows + group[-1] * settings.cut_batch
        records.append(dict(step=step + ACTUAL_IDENTITY_STEPS, phase='cut', phase_step=step, seqs=seqs, tokens=seqs * length,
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
    horizon = (len(indices) - CUT_OMIT_BATCHES * settings.wide_rows) // settings.cut_batch
    nw = settings.short_cut_updates
    frk = FRZ1_ROWS_PER_RANK
    updates = []
    pos = 1
    for n_st, w_st in ((nw, 2), (WIDE_SHORT_UPDATES, 4), (FRZ0_STEPS, 4), (FRZ1_STEPS, frk)):
        for _ in range(n_st):
            updates.append(tuple(range(pos, pos + w_st)))
            pos += w_st
    assert pos == horizon + 1
    train_count = horizon * settings.cut_batch
    plan_updates = updates
    plan_horizon = horizon
    plan_count = train_count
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
                    train_rows=train_count + USED_ID_ROWS,
                    upstream='qlabs-eng/noise@b8d0f86d12ca654a7d40a3aadd8dd2a7d2bfc1d4',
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
    if B6_KEEP == 0:
        for _k6 in ('c_q', 'c_k', 'c_v', 'c_proj'):
            model.transformer.h[6].attn.get_submodule(_k6).weight.zero_()
    for i in (2, 3):
        model.transformer.h[i].mlp.c_fc.weight.zero_()
        model.transformer.h[i].mlp.c_proj.weight.zero_()
    optimizer = make_optimizer(model, settings, plan_horizon)
    publication = optimizer.optimizers[0].mlp_publication

    route_sens = route_prepare.RouteSensitivityTracker(device)
    b1_tbl = b1_toeplitz.prepare_b1_tables(
        model.transformer.h[1].attn.c_q.weight, model.transformer.h[1].attn.c_k.weight,
        model.cos[0, :2048, 0], model.sin[0, :2048, 0], window=1024, max_t=2048)
    estimator = Cut(model, settings, SEED, rank, world, publication, route_sens=route_sens)
    estimator.capture.b1_tbl = b1_tbl
    estimator.query_tiles = (88, 56, 52)
    widen_anvil_schedule(optimizer, plan_updates, settings)
    estimator.bind_flat_layout(optimizer)  # (the graph packs the gradients in the update's layout)
    pair_rows = noise[:2].to(device)
    x, y = pair_rows[:, :-1].contiguous(), pair_rows[:, 1:].contiguous()
    split_end = settings.short_cut_updates + WIDE_SHORT_UPDATES
    split_wide = Cut(model, settings, SEED, rank, world, publication, route_sens=route_sens)
    split_wide.capture.b1_tbl = b1_tbl
    split_wide.context_length = 1024
    split_wide.query_tiles = (72, 48, 44)
    split_wide.bind_flat_layout(optimizer)
    ws_modes = {(kv_active_for_step(_st), 1 if _st > B0_FREEZE_STEP else 0)
                for _st in range(settings.short_cut_updates + 1, split_end + 1)}
    split_wide.capture_pair_graph(
        noise[:4, :-1].to(device).contiguous(), noise[:4, 1:].to(device).contiguous(),
        stage_modes=tuple(sorted(ws_modes)))
    frz0_modes = tuple(sorted({(kv_active_for_step(_st), 4) for _st in range(split_end + 1, FREEZE_STEP1 + 1)}))
    estimator.capture_pair_graph(
        noise[:4, :-1].to(device).contiguous(), noise[:4, 1:].to(device).contiguous(),
        stage_modes=frz0_modes)
    frz1_wide = Cut(model, settings, SEED, rank, world, publication, route_sens=route_sens)
    frz1_wide.capture.b1_tbl = b1_tbl
    frz1_wide.query_tiles = (88, 56, 52)
    frz1_wide.bind_flat_layout(optimizer)
    frz1_wide.capture_pair_graph(
        noise[:frk, :-1].to(device).contiguous(), noise[:frk, 1:].to(device).contiguous(),
        stage_modes=((False, 5),))
    early_short = Cut(model, settings, SEED, rank, world, publication, route_sens=route_sens)
    early_short.capture.b1_tbl = b1_tbl
    early_short.context_length = 1024
    early_short.query_tiles = (88, 56, 52)
    early_short.bind_flat_layout(optimizer)
    early_short.capture.compact_projection = True
    es_modes = tuple(sorted({(kv_active_for_step(_st), 1 if _st > B0_FREEZE_STEP else 0) for _st in range(1, settings.early_short_cut_updates + 1)}))
    early_short.capture_pair_graph(
        x, y, warmup_stream=estimator._side_stream,
        stage_modes=es_modes)
    del pair_rows
    random_pairs = noise[:4].to(device).view(2, 2, -1)
    warm_meta = torch.empty((2, 4, 4096), dtype=torch.int16, device=device)
    forward_kernels.plans(random_pairs[:, :, :-1], warm_meta)
    quad = noise[:8].to(device).view(2, 4, -1)
    qmeta = torch.empty((2, 4, 8192), dtype=torch.int16, device=device)
    forward_kernels.plans(quad[:, :, :-1], qmeta)
    document_selector.panel(quad, torch.arange(8, device=device)[None, :, None].expand(2, 8, 1024))
    frz1_random = noise[:frk].to(device).view(1, frk, -1)
    frz1_warm_meta = torch.empty((1, 4, frk * 2048), dtype=torch.int16, device=device)
    forward_kernels.plans(frz1_random[:, :, :-1], frz1_warm_meta)
    del frz1_random, frz1_warm_meta, quad, qmeta, random_pairs, warm_meta
    optimizer.optimizers[0].capture_shard_graphs()
    updater = cut_update_graph.AdamGraphs(
        estimator, optimizer, plan_updates, settings, plan_horizon, lm_head_msq=optimizer._lm_head_msq,
        bf16_mirrors={id(model.get_submodule(name).weight): buf for name, buf in optimizer._adam_bf16.items()},
        freeze_step0=FREEZE_STEP0, freeze_max_blk0=FREEZE_MAX_BLOCK0,
        freeze_step1=FREEZE_STEP1, freeze_max_blk1=FREEZE_MAX_BLOCK1)
    optimizer.optimizers[0].capture_unified_update_graph(updater)
    del noise
    # Untimed, as in #44 (qlabs-eng/noise@3343973b, train_stages): read train.pt, split it by the seeded permutations
    # above and put the identity phase's batches on the GPU. No split or order here depends on the rows' contents;
    # load_rows only verifies their pinned hash.
    if rank == 0:
        plan_host.compile_host()
    all_rows = load_rows(args.data_dir / 'train.pt', TRAIN_ROWS)
    cut_rows = all_rows.index_select(0, pool_indices) if rank == 0 else None
    identity.bind_rows(all_rows.numpy())
    if rank == 0:
        _w_dummy = np.zeros((32, 2049), dtype=np.int64)
        _w_idx = np.arange(32, dtype=np.int64)
        plan_host.doc_starts(_w_dummy)
        plan_host.score_rows(_w_dummy[:, 1:], settings.model.vocab_size)
        plan_host.total_counts_indexed(_w_dummy[:, 1:], _w_idx, settings.model.vocab_size)
        del _w_dummy, _w_idx
    plan_group = dist.new_group(backend='gloo')
    dist.broadcast(torch.zeros(1, dtype=torch.int64), src=0, group=plan_group)
    staged_rows = torch.empty((train_count // world, all_rows.shape[1]), dtype=all_rows.dtype, pin_memory=True)
    device_rows = torch.empty(staged_rows.shape, dtype=staged_rows.dtype, device=device)
    copy_stream = torch.cuda.Stream()
    end_ws = 2 * nw + 4 * WIDE_SHORT_UPDATES
    end_f0 = end_ws + 4 * FRZ0_STEPS
    wrows = device_rows[:2*nw].view(nw, 2, -1)
    split_rows = device_rows[2*nw:end_ws].view(WIDE_SHORT_UPDATES, 4, -1)
    f0rows = device_rows[end_ws:end_f0].view(FRZ0_STEPS, 4, -1)
    f1rows = device_rows[end_f0:].view(FRZ1_STEPS, frk, -1)
    # WideShort already computes independent 1024-token attention contexts.
    # Permute the eight full contexts, never their tokens. Interleaving one half
    # of each physical row into the first four slots stratifies B5 replay by row.
    ws_count = WIDE_SHORT_UPDATES
    rng_panels = np.random.default_rng((SEED, rank, 421))
    row_order = np.broadcast_to(np.arange(4), (ws_count, 4))
    first_half = rng_panels.integers(0,2,size=(ws_count,4))
    halves = np.concatenate((2*row_order+first_half, 2*row_order+1-first_half), axis=1)
    assert (np.sort(halves,axis=1)==np.arange(8)).all()
    orders = torch.from_numpy(halves).to(device=device)[:, :, None].expand(-1,-1,1024)
    ws_input = device_rows.new_empty((ws_count,8,1024))
    ws_target = torch.empty_like(ws_input)
    wsmeta = torch.empty((ws_count, 4, 8192), dtype=torch.int16, device=device)
    f0meta = torch.empty((FRZ0_STEPS, 4, 8192), dtype=torch.int16, device=device)
    f1meta = torch.empty((FRZ1_STEPS, 4, frk * 2048), dtype=torch.int16, device=device)
    wmeta = torch.empty((nw, 4, 4096), dtype=torch.int16, device=device)
    torch.empty(4 * 2 ** 30, dtype=torch.uint8, device=device)  # Prime the allocator for timed temporary buffers.
    # Pre-warm SnapshotMerger all_gather communicators + head_metric all_reduce before timer (zero NCCL during normal Cut steps!)
    anvil = optimizer.optimizers[0]
    for _g, (_store, _chunk) in enumerate(zip(anvil.rank_stores, anvil.rank_chunks)):
        dist.all_gather_into_tensor(torch.zeros_like(_store), torch.zeros_like(_store[:_chunk]), group=cut_group(_g))
    anvil._hm_pending = False
    anvil._kv_commit_pending = False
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
    _owned_attn_slices = []
    if anvil.vo_blk is not None:
        _bv = anvil.vo_blk
        _owned_attn_slices.append((_bv, True, anvil.shard_view(anvil.rank_groups[0][1], blk=_bv).view(-1), float(1.0 - snapshot_merge.DEPTH_SLOPE * _bv / last_block)))
    for _bq in anvil.qk_blks:
        _owned_attn_slices.append((_bq, False, anvil.shard_view(anvil.rank_groups[0][0], blk=_bq).view(-1), float(1.0 - snapshot_merge.DEPTH_SLOPE * _bq / last_block)))
    merger = snapshot_merge.SnapshotMerger(
        replicated_params, owned_masters, mlp_writer, average_steps, rank, last_block, MLP_WRITER_BLEND, device,
        cut_symm=anvil.cut_symm, owned_attn_slices=_owned_attn_slices)
    _frz_attn_avgs = {(_blk, _is_vo): torch.zeros_like(_msl) for _blk, _is_vo, _msl, _, _ in merger.owned_attn_slices if _blk in (1, 4)}
    if rank in (7,):
        test=[torch.eye(512,device=device),torch.eye(512,device=device)];_choose_links(test,test,None,[]);del test
    merger.warmup()
    long_copy = snapshot_merge.LongCopyInitializer(device)
    long_copy.warmup_and_capture(model, early_short._bf16_weights)
    means_stream = torch.cuda.Stream()
    qm_here = rank not in (2, 3)
    _rep_avg_by_name = {name: merger.averages[idx] for idx, (name, _) in enumerate(replicated_params)}
    _avg_lam_r = _rep_avg_by_name['resid_lambdas']
    _avg_lam_0 = _rep_avg_by_name['x0_lambdas']
    _avg_gate1 = _rep_avg_by_name['transformer.h.1.attn.ve_gate.weight']
    _w_lam = float(1.0 - 0.5 * (last_block / 2) / last_block)
    _w_gate1 = float(1.0 - 0.5 * 1 / last_block)
    _avg_ve1 = _rep_avg_by_name['value_embeds.1.weight']
    _ve1_sh = model.value_embeds['1'].weight[rank * 512:(rank + 1) * 512]
    _s0_active = FREEZE_STEP0 < len(updates)
    _s1_active = FREEZE_STEP1 < len(updates)
    _sb0_active = B0_FREEZE_STEP < FREEZE_STEP0
    frz0_rank = _s0_active and ((rank == 1) if _sb0_active else (rank in (0, 1)))
    frz1_rank = _s1_active and (not KEEP_B4_MLP_FRZ1) and ((rank == 4) if _s0_active else (rank in (0, 1, 4)))
    frz0_cnt = frz1_cnt = frz_b0_cnt = 0
    if _sb0_active and B0_FREEZE_STEP > 0 and rank == 0:
        frz_b0_avg = torch.zeros_like(owned_masters[1])
        frz_b0_qc = torch.zeros((512, 2048), device=device, dtype=torch.float32)
    frz0_cw = sum(1 for _k in average_steps if _k <= FREEZE_STEP0) / float(len(average_steps))
    frz1_cw = sum(1 for _k in average_steps if _k <= FREEZE_STEP1) / float(len(average_steps))
    frz0_lam_r = torch.zeros(2, device=device, dtype=torch.float32)
    frz0_lam_0 = torch.zeros(2, device=device, dtype=torch.float32)
    frz0_gate1 = torch.zeros_like(model.transformer.h[1].attn.ve_gate.weight)
    frz1_lam_r = torch.zeros(5, device=device, dtype=torch.float32)
    frz1_lam_0 = torch.zeros(5, device=device, dtype=torch.float32)
    frz1_gate1 = torch.zeros_like(model.transformer.h[1].attn.ve_gate.weight)
    if frz0_rank or frz1_rank:
        frz_avg = [torch.zeros_like(m) for m in owned_masters]
        frz_q_c = torch.zeros((512, 2048), device=device, dtype=torch.float32)
    if qm_here:
        qm_r = owned_masters[-1][:mlp_writer].view(2048, 512)
        qm_w = owned_masters[-1][mlp_writer:].view(512, 2048)
        qm_c = torch.zeros_like(qm_w)
    refresh_stream = torch.cuda.Stream()
    kv_stream = torch.cuda.Stream()
    cov_ready, refresh_done = torch.cuda.Event(), torch.cuda.Event()
    for cut in (early_short, split_wide, estimator, frz1_wide):
        cut._refresh_stream, cut._gram_ready, cut._refresh_done = refresh_stream, cov_ready, refresh_done
    copy_table = model.value_embeds['7'].weight
    copy_classifier = early_short._bf16_weights['lm_head']
    copy_writer = early_short._bf16_weights['transformer.h.7.attn.c_proj']
    updater.prepare_value_axes(early_short._bf16_weights)
    updater.value_axes.zero_()
    updater.prepare_self_logit_axes(early_short._bf16_weights)
    anvil._sl_done = torch.cuda.Event()
    anvil._self_logit_graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(anvil._self_logit_graph, stream=refresh_stream):
        updater.prepare_self_logit_axes(early_short._bf16_weights)
    torch.cuda.current_stream().wait_stream(refresh_stream)
    updater.self_logit_axes.zero_()
    updater.copy_drift.zero_()
    route_sens.capture_graphs(early_short._bf16_weights, refresh_stream)
    torch.cuda.current_stream().wait_stream(refresh_stream)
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
    attention_wire.reset_sparse_state(device)
    for stage in (early_short, split_wide, estimator, frz1_wide):
        stage._packed.zero_()
        stage._dest5_buf.zero_()
        stage.capture.buffers.clear()
        stage.receiver.clear()
    torch.cuda.synchronize()
    # Capture handoff CUDA graphs and restore seeded state and RNG prior to begin_training.
    xfer_eye_d = torch.eye(D, device=device, dtype=F32)
    xfer_diag_mask = torch.zeros((VOCAB // 8, VOCAB), dtype=torch.bool, device=device)
    _idx_512 = torch.arange(512, device=device)
    xfer_diag_mask[_idx_512, rank * 512 + _idx_512] = True
    xfer_lex_stream = torch.cuda.Stream()
    xfer_b0_stream = torch.cuda.Stream()
    xfer_warm_stream = torch.cuda.Stream()
    prior_mass_val = (1.0 - settings.betas[1] ** 16) / (1.0 - BETA2 ** ACTUAL_IDENTITY_STEPS)
    with torch.no_grad():
        _saved_cuda_rng = torch.cuda.get_rng_state()
        _saved_cpu_rng = torch.get_rng_state()
        _id_snap = [x.clone() for x in identity.model.tensors()]
        _cut_snap = updater.snapshot()
        _extra_tensors = [
            t for t in (
                getattr(anvil, k, None) for k in (
                    '_vo_precond', 'writer_axis', 'key_band_basis', 'key_band_inputs',
                    'qk_step_ratio', 'attn_send_views', 'attn_self_recv_views', 'attn_send_bf16',
                    '_lag_factor',
                )
            ) if isinstance(t, torch.Tensor)
        ] + [anvil.mlp_publication.send, anvil.mlp_publication.weight_norms,
             anvil.cut_symm.attn_recv, anvil.cut_symm.mlp_recv,
             anvil.cut_symm.mlp_amax_v4, anvil.cut_symm.mlp_rr_stack, anvil.cut_symm.mlp_wcp567_sq,
             anvil.cut_symm.head_metric_bf16, updater.value_axes, updater.ve_mobility,
             anvil._vo_row_energy, anvil._vo_agree_ema, *anvil.rank_stores,
             *[v for d_ in anvil._qk_state.values() for v in d_.values()],
             *[v for _, st_, *_ in anvil.batches for v in st_.values()]] + list(b1_tbl.values())
        _extra_snap = [t.clone() for t in _extra_tensors]
        def _restore_id(snap=_id_snap):
            for x, saved in zip(identity.model.tensors(), snap):
                x.copy_(saved)
            identity.model.cast_all()
        torch.cuda.synchronize()
        dist.barrier()
        xfer_ve7_snap = identity.model.ve[7].clone()
        for _ in range(3):
            _restore_id()
            xfer_ve7_snap.copy_(identity.model.ve[7])
            torch.cuda.synchronize()
            with torch.cuda.stream(xfer_lex_stream):
                confidence = word_radius_into(identity.model, model.transformer.wte.weight)
                updater.prepare_ve_mobility(confidence)
                id_kernels.share_lexical_frame_fast(
                    model.transformer.wte.weight, xfer_ve7_snap, identity.model.lm_head_t_f32,
                    xfer_eye_d, xfer_diag_mask, rank, identity.model.owner_stats_p2p, model.lm_head.weight, confidence)
            if rank == 0:
                with torch.cuda.stream(xfer_b0_stream):
                    identity.model.xfer_b0_phase()
            with torch.cuda.stream(xfer_warm_stream):
                identity.model.xfer_attn_phase(model, optimizer)
            torch.cuda.synchronize()
            with torch.cuda.stream(xfer_warm_stream):
                identity.model.xfer_mlp_phase(model, optimizer)
                identity.model.xfer_finish_phase(model, optimizer)
            torch.cuda.synchronize()
            with torch.cuda.stream(xfer_warm_stream):
                identity.model.xfer_tail_phase(model, optimizer, updater, prior_mass_val)
            with torch.cuda.stream(kv_stream):
                id_kernels.copy_handoff_fast(copy_table, copy_classifier, copy_writer, copy_table)
            with torch.cuda.stream(copy_stream):
                updater.prepare_value_axes(early_short._bf16_weights)
                b1_toeplitz.prepare_b1_tables(
                    early_short._bf16_weights['transformer.h.1.attn.qkv'][:512],
                    early_short._bf16_weights['transformer.h.1.attn.qkv'][512:1024],
                    model.cos[0, :2048, 0], model.sin[0, :2048, 0], out=b1_tbl)
            torch.cuda.synchronize()
        _restore_id()
        xfer_ve7_snap.copy_(identity.model.ve[7])
        torch.cuda.synchronize(); dist.barrier()
        g_xfer_lex = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_xfer_lex, stream=xfer_lex_stream):
            confidence = word_radius_into(identity.model, model.transformer.wte.weight)
            updater.prepare_ve_mobility(confidence)
            id_kernels.share_lexical_frame_fast(
                model.transformer.wte.weight, xfer_ve7_snap, identity.model.lm_head_t_f32,
                xfer_eye_d, xfer_diag_mask, rank, identity.model.owner_stats_p2p, model.lm_head.weight, confidence)
        g_xfer_b0 = None
        if rank == 0:
            g_xfer_b0 = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_xfer_b0, stream=xfer_b0_stream):
                identity.model.xfer_b0_phase()
        g_xfer_attn = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_xfer_attn):
            identity.model.xfer_attn_phase(model, optimizer)
        g_xfer_mlp = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_xfer_mlp):
            identity.model.xfer_mlp_phase(model, optimizer)
        g_xfer_finish = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_xfer_finish):
            identity.model.xfer_finish_phase(model, optimizer)
        g_xfer_tail = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_xfer_tail):
            identity.model.xfer_tail_phase(model, optimizer, updater, prior_mass_val)
        g_xfer_ch = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_xfer_ch, stream=kv_stream):
            id_kernels.copy_handoff_fast(copy_table, copy_classifier, copy_writer, copy_table)
        g_xfer_va = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_xfer_va, stream=copy_stream):
            updater.prepare_value_axes(early_short._bf16_weights)
            b1_toeplitz.prepare_b1_tables(
                early_short._bf16_weights['transformer.h.1.attn.qkv'][:512],
                early_short._bf16_weights['transformer.h.1.attn.qkv'][512:1024],
                model.cos[0, :2048, 0], model.sin[0, :2048, 0], out=b1_tbl)
        torch.cuda.synchronize(); dist.barrier()
        # Restore fresh seeded weights, optimizer state, symmetric buffers, and RNG before timing.
        _restore_id()
        identity.model.owner_stats_p2p.wide_grad.zero_()
        identity.model.owner_stats_p2p.sq_grad.zero_()
        xfer_ve7_snap.zero_()
        anvil.cut_symm.packed.zero_()
        updater.restore(_cut_snap)
        for t, saved in zip(_extra_tensors, _extra_snap):
            t.copy_(saved)
        torch.cuda.set_rng_state(_saved_cuda_rng)
        torch.set_rng_state(_saved_cpu_rng)
        del _id_snap, _cut_snap, _extra_snap, _saved_cuda_rng, _saved_cpu_rng
        torch.cuda.synchronize(); dist.barrier()
    anvil.cut_symm.reset_b1_flags(capture_mode=False)
    anvil._hm_wait_pending = False
    anvil._hm_pending = False
    torch.cuda.synchronize()
    dist.barrier()
    begin_training()
    start = time.perf_counter()
    start_event.record()
    plan_state = {}
    es_row_count = nw * settings.wide_rows
    ws_row_count = ws_count * 2 * settings.wide_rows
    long_row_count = train_count - es_row_count - ws_row_count
    assert long_row_count == (FRZ0_STEPS * 4 + FRZ1_STEPS * frk) * world

    def prepare_stage_a():
        if rank == 0:
            all_np = all_rows.numpy()
            all_tok = all_np[:, 1:]
            token_ids = cut_rows.numpy()[:, 1:]
            with ThreadPoolExecutor(max_workers=1) as doc_pool:
                docs = doc_pool.submit(document_selector.document_fragments, all_np)
                curriculum, pool_difficulty = difficulty_order(token_ids, settings)
                order = batch_history_order(token_ids, curriculum, settings)
                fragments = docs.result()
            pool = pool_indices[torch.from_numpy(order)]
            full = torch.cat((pool[:prefix_rows], extra_indices, pool[prefix_rows:])).view(-1, settings.wide_rows)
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
            drop_n = len(reference_batches) - plan_count // settings.wide_rows - 2 * ANCHORED_LONG_OMIT
            omissions = middle[(2 * torch.arange(drop_n) + 1) * middle.numel() // (2 * drop_n)]
            budget_mask = torch.ones(len(reference_batches), dtype=torch.bool)
            budget_mask[omissions] = False
            difficulty = np.full(TRAIN_ROWS, np.nan)
            difficulty[pool_indices.numpy()] = pool_difficulty
            used_id_np = identity_indices[:USED_ID_ROWS].numpy()
            extra_diff_ids = torch.cat((extra_indices, identity_indices[USED_ID_ROWS:])).numpy()
            eligible = np.ones(TRAIN_ROWS, dtype=bool)
            eligible[used_id_np] = False
            target_count = int(eligible.sum() - plan_count)
            with ThreadPoolExecutor(max_workers=2) as scores:
                counts = scores.submit(document_selector.solve_counts, fragments, eligible, target_count)
                extra = scores.submit(plan_host.deferred_scores, all_np, extra_diff_ids, settings.model.vocab_size)
                chosen, layout = document_selector.choose_rows(
                    all_np, reference_batches.numpy(), budget_mask.numpy(), omissions.numpy(),
                    used_id_np, difficulty, fragments)
                selected_rows = torch.from_numpy(chosen)
                long_start = (ES_PLAN_STEPS + 2 * WIDE_SHORT_UPDATES) * settings.wide_rows
                long_rows = selected_rows[long_start:].reshape(-1, 2 * settings.wide_rows)
                omit = (2 * torch.arange(ANCHORED_LONG_OMIT) + 1) * len(long_rows) // (2 * ANCHORED_LONG_OMIT)
                used_raw = torch.cat((selected_rows[:long_start], _drop_indices(long_rows, omit).flatten()))
                assert used_raw.numel() == plan_count
                difficulty[extra_diff_ids] = extra.result()
                path = (eligible, target_count, counts.result())
            document_selector.refine(layout, used_raw.numpy(), used_id_np,
                                     slice(0, plan_count), difficulty, path)
            used_raw_np = used_raw.numpy()
            n_vocab = settings.model.vocab_size
            es_n, ws_n, lg_n, f0, es_end, ws_end, ws_ramp, es_wins, ws_wins, lg_wins = _stage_herd_windows(
                len(used_raw_np), settings, frz0_steps=16)
            tot_cnt = plan_host.total_counts_indexed(all_tok, used_raw_np, n_vocab)
            mean_16 = tot_cnt.astype(np.float64) / (es_n + 2 * (ws_n + lg_n))
            inv16 = np.power(np.maximum(mean_16, 1.0), -0.25)
            inv32 = np.power(np.maximum(2.0 * mean_16, 1.0), -0.25)
            es_kept, es_pairs = _herd_stage_es(
                all_tok, used_raw_np, difficulty, es_wins, es_n, settings.wide_rows, inv16, n_vocab,
                rho=0.75, use_min_k=1, swap_frac_pct=50, gamma=0.5, near_pen=250.0)
            plan_state.update(
                all_np=all_np, all_tok=all_tok, used_raw_np=used_raw_np, difficulty=difficulty,
                layout=layout, used_id_np=used_id_np, es_kept_np=es_kept.numpy().copy(),
                es_end=es_end, ws_end=ws_end, ws_n=ws_n, ws_ramp=ws_ramp, lg_n=lg_n, f0=f0,
                ws_wins=ws_wins, lg_wins=lg_wins, inv32=inv32, es_pairs=es_pairs, n_vocab=n_vocab)
        else:
            es_kept = indices.new_empty(es_row_count)
        dist.broadcast(es_kept, src=0, group=plan_group)
        local_es = es_kept.view(nw, world, 2)[:, rank].reshape(-1)
        torch.index_select(all_rows, 0, local_es, out=staged_rows[:2 * nw])
        return es_kept

    def prepare_stage_b():
        if rank == 0:
            ps = plan_state
            ws_out = _herd_stage_ws(
                ps['all_tok'], ps['used_raw_np'], ps['difficulty'], ps['ws_wins'],
                ps['es_end'], ps['ws_end'], ps['ws_n'], ps['ws_ramp'], 2 * settings.wide_rows,
                ps['inv32'], ps['n_vocab'],
                rho=0.75, use_min_k=1, swap_frac_pct=50, gamma=0.5, near_pen=250.0)
            plan_host.global_ws_panel(
                ps['all_np'], ws_out.numpy().reshape(-1, 2, world, 2), THIN_WS_STEPS)
            ps['ws_out_np'] = ws_out.numpy().copy()
        else:
            ws_out = indices.new_empty(ws_row_count)
        dist.broadcast(ws_out, src=0, group=plan_group)
        local_ws = ws_out.view(2 * ws_count, world, 2)[:, rank].reshape(-1)
        torch.index_select(all_rows, 0, local_ws, out=staged_rows[2 * nw : end_ws])
        return ws_out

    def prepare_stage_c():
        if rank == 0:
            ps = plan_state
            long_out_full = _herd_stage_long(
                ps['all_tok'], ps['used_raw_np'], ps['difficulty'], ps['lg_wins'],
                ps['ws_end'], ps['lg_n'], ps['f0'], 2 * settings.wide_rows,
                ps['inv32'], ps['es_pairs'], ps['n_vocab'],
                rho=0.75, use_min_k=1, swap_frac_pct=50, gamma=0.5, near_pen=250.0)
            used_trunc = np.concatenate((ps['es_kept_np'], ps['ws_out_np'], long_out_full[:long_row_count].numpy())).copy()
            assert len(used_trunc) == train_count
            tail_start = train_count - FRZ1_STEPS * world * frk
            document_selector.refine(ps['layout'], used_trunc, ps['used_id_np'],
                                     slice(tail_start, train_count), ps['difficulty'])
            long_out = torch.from_numpy(used_trunc[es_row_count + ws_row_count:]).contiguous()
        else:
            long_out = indices.new_empty(long_row_count)
        dist.broadcast(long_out, src=0, group=plan_group)
        local_long = long_out.view(long_row_count // (2 * world), world, 2)[:, rank].reshape(-1)
        torch.index_select(all_rows, 0, local_long, out=staged_rows[end_ws:])
        return long_out

    id_done = torch.cuda.Event(enable_timing=True)
    plan_pool = ThreadPoolExecutor(max_workers=1)
    plan_box = []
    identity.run(on_started=lambda: plan_box.append(plan_pool.submit(prepare_stage_a)))
    id_done.record()
    es_kept = plan_box[0].result()
    ws_future = plan_pool.submit(prepare_stage_b)
    long_future = None
    ws_out = None
    long_out = None
    copy_stream.wait_event(id_done)
    with torch.cuda.stream(copy_stream):
        device_rows[:2 * nw].copy_(staged_rows[:2 * nw], non_blocking=True)
        forward_kernels.plans(wrows[:, :, :-1], wmeta)
    with torch.no_grad():
        main_s = torch.cuda.current_stream()
        # Snapshot ve[7] before launching g_xfer_lex concurrently with g_xfer_attn,
        # which permutes identity.model.ve[7] in-place for the symmetric 4+4 B7 head layout.
        xfer_ve7_snap.copy_(identity.model.ve[7])
        xfer_lex_stream.wait_stream(main_s)
        with torch.cuda.stream(xfer_lex_stream):
            g_xfer_lex.replay()
        if g_xfer_b0 is not None:
            xfer_b0_stream.wait_stream(main_s)
            with torch.cuda.stream(xfer_b0_stream):
                g_xfer_b0.replay()
        g_xfer_attn.replay()
        if g_xfer_b0 is not None:
            main_s.wait_stream(xfer_b0_stream)
        g_xfer_mlp.replay()
        anvil.mlp_publication.published.record()
        main_s.wait_stream(xfer_lex_stream)
        g_xfer_finish.replay()
        refresh_stream.wait_stream(main_s)
        kv_stream.wait_stream(main_s)
        copy_stream.wait_stream(main_s)
        with torch.cuda.stream(refresh_stream):
            route_sens.run_staged()
            route_sens.commit_staged()
        with torch.cuda.stream(kv_stream):
            g_xfer_ch.replay()
        with torch.cuda.stream(copy_stream):
            g_xfer_va.replay()
        g_xfer_tail.replay()
        main_s.wait_stream(refresh_stream)
        main_s.wait_stream(kv_stream)
    identity_end.record()
    torch.cuda.current_stream().wait_stream(copy_stream)
    means_stream.wait_event(identity_end)
    with torch.cuda.stream(means_stream):
        long_copy.set_mobility(identity.model.v1_mean)
    active = early_short
    short_end = settings.short_cut_updates
    anvil.cut_symm.clear_rank3_wire()
    anvil._rest_done.record()
    anvil._attn_done.record()
    anvil.mlp_publication.published.record()
    anvil._lm_done.record()
    anvil._scalars_ready.record()
    if B6_KEEP < 8:
        for _s6 in (3 * 6, 3 * 6 + 1, 3 * 6 + 2):
            _o6 = early_short.attention_layout.readers[_s6]
            anvil.cut_symm.packed[_o6 + B6_KEEP * 64 * 512 : _o6 + 512 * 512].zero_()
    if _sb0_active and B0_FREEZE_STEP == 0 and rank == 0:
        merger.owned_avgs[1].copy_(owned_masters[1])
        qm_c.copy_(qm_w * qm_r.square().sum(1))
    stages = {short_end + 1: split_wide, split_end + 1: estimator, FREEZE_STEP1 + 1: frz1_wide}
    for step in range(1, len(updates) + 1):
        if step in stages:  # the stage's Cut takes over behind the last replay, at its generators' states
            previous, active = active, stages[step]
            torch.cuda.current_stream().wait_stream(previous._stage_stream)
            torch.cuda.current_stream().wait_stream(copy_stream)
            for source, dest in zip(previous.graph_generators(), active.graph_generators()):
                dest.set_state(source.get_state())
            active._means_done = getattr(previous, '_means_done', None)
            if active is estimator:
                torch.cuda.current_stream().wait_stream(anvil._attn_stream)
                anvil.rotary_gain.fill_(1.)
                for _rg in anvil.rotary_gain_by_blk.values():
                    _rg.fill_(1.)
        if step <= nw:
            batch, metadata = wrows[step - 1], wmeta[step - 1]
            rows_in, rows_out = batch[:, :-1], batch[:, 1:]
        elif step <= split_end:
            assert active is split_wide
            metadata = wsmeta[step - nw - 1]
            rows_in = ws_input[step - nw - 1].view(4, 2048)
            rows_out = ws_target[step - nw - 1].view(4, 2048)
        elif step <= FREEZE_STEP1:
            assert active is estimator
            batch, metadata = f0rows[step - split_end - 1], f0meta[step - split_end - 1]
            rows_in, rows_out = batch[:, :-1], batch[:, 1:]
        else:
            assert active is frz1_wide
            batch, metadata = f1rows[step - FREEZE_STEP1 - 1], f1meta[step - FREEZE_STEP1 - 1]
            rows_in, rows_out = batch[:, :-1], batch[:, 1:]
        nxt = step + 1
        refresh_rs = (
            nxt == short_end + 1
            or (nxt not in stages and nxt <= FREEZE_STEP1
                and (nxt == 16 or (nxt + (ES_EXCHANGE if nxt > short_end else 0)) % FRAME_REFRESH_INTERVAL == 0)
                and not short_end < nxt <= short_end + 16)
        )
        min_live_blk = 5 if (step > FREEZE_STEP1 and step > split_end) else (4 if (step > FREEZE_STEP0 and step > split_end) else (1 if (_sb0_active and step > B0_FREEZE_STEP) else 0))
        _need_sync_tail = (
            (_sb0_active and B0_FREEZE_STEP > 0 and step == B0_FREEZE_STEP)
            or (_s0_active and step == FREEZE_STEP0)
            or (_s1_active and step == FREEZE_STEP1)
            or (step == len(updates))
        )
        active.wide_step(rows_in, rows_out, metadata, optimizer, cut_loss_sums[step - 1],
                         refresh_rs=refresh_rs, use_kv=kv_active_for_step(step), min_live_blk=min_live_blk, sync_tail=_need_sync_tail)
        if step == short_end - 4:
            ws_out = ws_future.result()
            long_future = plan_pool.submit(prepare_stage_c)
            with torch.cuda.stream(copy_stream):
                device_rows[2 * nw : end_ws].copy_(staged_rows[2 * nw : end_ws], non_blocking=True)
                orders = document_selector.panel(split_rows, orders)
                split_x = split_rows[:, :, :-1].reshape(ws_count, 8, 1024)
                split_y = split_rows[:, :, 1:].reshape(ws_count, 8, 1024)
                torch.gather(split_x, 1, orders, out=ws_input)
                torch.gather(split_y, 1, orders, out=ws_target)
                forward_kernels.plans(ws_input.view(ws_count, 4, 2048), wsmeta)
        elif step == split_end - 4:
            long_out = long_future.result()
            with torch.cuda.stream(copy_stream):
                device_rows[end_ws:].copy_(staged_rows[end_ws:], non_blocking=True)
                forward_kernels.plans(f0rows[:, :, :-1], f0meta)
                forward_kernels.plans(f1rows[:, :, :-1], f1meta)
        if step in average_steps:
            _skip_own = (rank in (2, 3)) or (_sb0_active and step > B0_FREEZE_STEP and rank == 0) or (_s0_active and step > FREEZE_STEP0 and frz0_rank and not (KEEP_B1_WRITER_LONG and rank == 1)) or (_s1_active and step > FREEZE_STEP1 and frz1_rank)
            _frz_max = FREEZE_MAX_BLOCK1 if (_s1_active and step > FREEZE_STEP1) else (FREEZE_MAX_BLOCK0 if (_s0_active and step > FREEZE_STEP0) else -1)
            means_stream.wait_stream(torch.cuda.current_stream())
            means_stream.wait_stream(anvil._attn_stream)
            for _us in active._last_upd_streams:
                means_stream.wait_stream(_us)
            with torch.cuda.stream(means_stream):
                merger.record_knot(skip_owned=_skip_own, alpha_val=float(average_steps[step]), frozen_max_blk=_frz_max, skip_ve1=(_s1_active and step > FREEZE_STEP1), qm_c=qm_c if qm_here else None)
                active._means_done = torch.cuda.Event()
                active._means_done.record()
        if _sb0_active and B0_FREEZE_STEP > 0 and (B0_FREEZE_STEP - 7 <= step <= B0_FREEZE_STEP):
            frz_b0_cnt += 1
            w_b0 = 1.0 / frz_b0_cnt
            if rank == 0:
                means_stream.wait_stream(torch.cuda.current_stream())
                means_stream.wait_stream(anvil._attn_stream)
                for _us in active._last_upd_streams:
                    means_stream.wait_stream(_us)
                with torch.cuda.stream(means_stream):
                    snapshot_merge.fused_mlp_lerp_qm(
                        frz_b0_avg[:mlp_writer].view(2048, 512), qm_r,
                        frz_b0_avg[mlp_writer:].view(512, 2048), qm_w,
                        merger.qn_tmp, frz_b0_qc, w_b0)
                    active._means_done = torch.cuda.Event()
                    active._means_done.record()
        if _sb0_active and B0_FREEZE_STEP > 0 and step == B0_FREEZE_STEP:
            torch.cuda.current_stream().wait_stream(means_stream)
            if rank == 0:
                _b0_cw = sum(1 for _k in average_steps if _k <= B0_FREEZE_STEP) / float(len(average_steps))
                _a0_lh = torch.lerp(frz_b0_avg, merger.owned_avgs[1], _b0_cw) if _b0_cw > 0.0 else frz_b0_avg
                _qc0 = torch.lerp(frz_b0_qc, qm_c, _b0_cw) if _b0_cw > 0.0 else frz_b0_qc
                owned_masters[1][:mlp_writer].copy_(_a0_lh[:mlp_writer])
                owned_masters[1][mlp_writer:].copy_(_a0_lh[mlp_writer:])
                _fr = owned_masters[-1][:mlp_writer].view(2048, 512)
                _fw = owned_masters[-1][mlp_writer:].view(512, 2048)
                _fd = _fr.square().sum(1).clamp_min(1e-12)
                _fw.lerp_(_qc0 / _fd, 0.75)
                merger.owned_avgs[1].copy_(owned_masters[1])
                qm_c.copy_(_fw * _fd)
            anvil.cut_symm.pool.barrier(channel=1)
            anvil.mlp_publication.initialize()
        if _s0_active and (FREEZE_STEP0 - 31 <= step <= FREEZE_STEP0):
            frz0_cnt += 1
            w_f0 = 1.0 / frz0_cnt
            means_stream.wait_stream(torch.cuda.current_stream())
            means_stream.wait_stream(anvil._attn_stream)
            for _us in active._last_upd_streams:
                means_stream.wait_stream(_us)
            with torch.cuda.stream(means_stream):
                snapshot_merge.fused_frz_step(
                    frz0_lam_r, model.resid_lambdas, frz0_lam_0, model.x0_lambdas,
                    frz0_gate1, model.transformer.h[1].attn.ve_gate.weight, w_f0, 2, True,
                    (None, frz_avg[1]) if frz0_rank else None, (None, owned_masters[1]) if frz0_rank else None,
                    qm_r if frz0_rank else None, qm_w if frz0_rank else None,
                    merger.qn_tmp if frz0_rank else None, frz_q_c if frz0_rank else None)
                for _blk, _is_vo, _msl, _, _ in merger.owned_attn_slices:
                    if _blk <= FREEZE_MAX_BLOCK0:
                        _frz_attn_avgs[(_blk, _is_vo)].lerp_(_msl, w_f0)
                active._means_done = torch.cuda.Event()
                active._means_done.record()
        if _s0_active and step == FREEZE_STEP0:
            torch.cuda.current_stream().wait_stream(means_stream)
            # The 2048-context phase starts with the early feature stack frozen.
            # Initialize the long-context copy circuit from the short-context classifier.
            anvil.cut_symm.pool.barrier(channel=3)
            long_copy.run(model, active._bf16_weights)
            anvil.cut_symm.pool.barrier(channel=3)
            if anvil._vo_refresh_pending:
                torch.cuda.current_stream().wait_event(anvil._vo_refresh_done)
                anvil._vo_refresh_pending = False
            model.resid_lambdas[:2].lerp_(torch.lerp(frz0_lam_r, _avg_lam_r[:2], frz0_cw), _w_lam)
            model.x0_lambdas[:2].lerp_(torch.lerp(frz0_lam_0, _avg_lam_0[:2], frz0_cw), _w_lam)
            model.transformer.h[1].attn.ve_gate.weight.lerp_(torch.lerp(frz0_gate1, _avg_gate1, frz0_cw), _w_gate1)
            optimizer._adam_bf16['transformer.h.1.attn.ve_gate'].copy_(model.transformer.h[1].attn.ve_gate.weight)
            _avg_lam_r[:2].copy_(model.resid_lambdas[:2])
            _avg_lam_0[:2].copy_(model.x0_lambdas[:2])
            _avg_gate1.copy_(model.transformer.h[1].attn.ve_gate.weight)
            if frz0_rank:
                _w_r, _w_mw = 1.0, 1.0
                _a1_lh = torch.lerp(frz_avg[1], merger.owned_avgs[1], frz0_cw)
                owned_masters[1][:mlp_writer].lerp_(_a1_lh[:mlp_writer], _w_r)
                if KEEP_B1_WRITER_LONG and rank == 1:
                    merger.owned_avgs[1][:mlp_writer].copy_(owned_masters[1][:mlp_writer])
                else:
                    _final_n = qm_r.square().sum(1)
                    _qavg = torch.lerp(qm_w * _final_n, torch.lerp(frz_q_c, qm_c, frz0_cw), _w_mw)
                    owned_masters[1][mlp_writer:].lerp_(_a1_lh[mlp_writer:], _w_mw)
                    _fr = owned_masters[-1][:mlp_writer].view(2048, 512)
                    _fw = owned_masters[-1][mlp_writer:].view(512, 2048)
                    _fd = _fr.square().sum(1).clamp_min(1e-12)
                    _fw.lerp_(_qavg / _fd, 0.75)
                    merger.owned_avgs[1].copy_(owned_masters[1])
                    qm_c.copy_(_fw * _fd)
            for _blk, _is_vo, _msl, _asl, _wb in merger.owned_attn_slices:
                if _blk <= FREEZE_MAX_BLOCK0:
                    _msl.copy_(torch.lerp(_frz_attn_avgs[(_blk, _is_vo)], _asl, frz0_cw))
                    _asl.copy_(_msl)
                    _mc_t = anvil.cut_symm.attn_recv_mc_vo[_blk] if _is_vo else anvil.cut_symm.attn_recv_mc_qk[_blk]
                    anvil.cut_symm.publish_attn_slice_f32(_msl.view(2, 512, 512), _mc_t)
            anvil.cut_symm.pool.barrier(channel=1)
            anvil.mlp_publication.initialize()
        if _s1_active and (FREEZE_STEP1 - 31 <= step <= FREEZE_STEP1):
            frz1_cnt += 1
            w_f1 = 1.0 / frz1_cnt
            means_stream.wait_stream(torch.cuda.current_stream())
            means_stream.wait_stream(anvil._attn_stream)
            for _us in active._last_upd_streams:
                means_stream.wait_stream(_us)
            with torch.cuda.stream(means_stream):
                snapshot_merge.fused_frz_step(
                    frz1_lam_r, model.resid_lambdas, frz1_lam_0, model.x0_lambdas,
                    frz1_gate1, model.transformer.h[1].attn.ve_gate.weight, w_f1, 5, not _s0_active,
                    (None, frz_avg[1]) if frz1_rank else None, (None, owned_masters[1]) if frz1_rank else None,
                    qm_r if frz1_rank else None, qm_w if frz1_rank else None,
                    merger.qn_tmp if frz1_rank else None, frz_q_c if frz1_rank else None)
                for _blk, _is_vo, _msl, _, _ in merger.owned_attn_slices:
                    if (FREEZE_MAX_BLOCK0 < _blk <= FREEZE_MAX_BLOCK1) or (not _s0_active and _blk <= FREEZE_MAX_BLOCK1):
                        _frz_attn_avgs[(_blk, _is_vo)].lerp_(_msl, w_f1)
                active._means_done = torch.cuda.Event()
                active._means_done.record()
        if _s1_active and step == FREEZE_STEP1:
            torch.cuda.current_stream().wait_stream(means_stream)
            if anvil._vo_refresh_pending:
                torch.cuda.current_stream().wait_event(anvil._vo_refresh_done)
                anvil._vo_refresh_pending = False
            _lo1 = 2 if _s0_active else 0
            model.resid_lambdas[_lo1:5].lerp_(torch.lerp(frz1_lam_r[_lo1:5], _avg_lam_r[_lo1:5], frz1_cw), _w_lam)
            model.x0_lambdas[_lo1:5].lerp_(torch.lerp(frz1_lam_0[_lo1:5], _avg_lam_0[_lo1:5], frz1_cw), _w_lam)
            _avg_lam_r[_lo1:5].copy_(model.resid_lambdas[_lo1:5])
            _avg_lam_0[_lo1:5].copy_(model.x0_lambdas[_lo1:5])
            if not _s0_active:
                model.transformer.h[1].attn.ve_gate.weight.lerp_(torch.lerp(frz1_gate1, _avg_gate1, frz1_cw), _w_gate1)
                optimizer._adam_bf16['transformer.h.1.attn.ve_gate'].copy_(model.transformer.h[1].attn.ve_gate.weight)
                _avg_gate1.copy_(model.transformer.h[1].attn.ve_gate.weight)
            if frz1_rank:
                _w_r, _w_mw = 1.0, 1.0
                _final_n = qm_r.square().sum(1)
                _qavg = torch.lerp(qm_w * _final_n, torch.lerp(frz_q_c, qm_c, frz1_cw), _w_mw)
                _a1_lh = torch.lerp(frz_avg[1], merger.owned_avgs[1], frz1_cw)
                owned_masters[1][:mlp_writer].lerp_(_a1_lh[:mlp_writer], _w_r)
                owned_masters[1][mlp_writer:].lerp_(_a1_lh[mlp_writer:], _w_mw)
                _fr = owned_masters[-1][:mlp_writer].view(2048, 512)
                _fw = owned_masters[-1][mlp_writer:].view(512, 2048)
                _fd = _fr.square().sum(1).clamp_min(1e-12)
                _fw.lerp_(_qavg / _fd, 0.75)
                merger.owned_avgs[1].copy_(owned_masters[1])
                qm_c.copy_(_fw * _fd)
            _ve1_sh.copy_(_avg_ve1)
            anvil.cut_symm.pool.barrier(channel=3)
            snapshot_merge._mm_pub_f32_bf16_k[(16,)](
                _ve1_sh, anvil.cut_symm.tbl5_mc, (rank * 512 * 512) // 8,
                (512 * 512) // 8, 16, 256, num_warps=8)
            for _blk, _is_vo, _msl, _asl, _wb in merger.owned_attn_slices:
                if (FREEZE_MAX_BLOCK0 < _blk <= FREEZE_MAX_BLOCK1) or (not _s0_active and _blk <= FREEZE_MAX_BLOCK1):
                    _msl.copy_(torch.lerp(_frz_attn_avgs[(_blk, _is_vo)], _asl, frz1_cw))
                    _asl.copy_(_msl)
                    _mc_t = anvil.cut_symm.attn_recv_mc_vo[_blk] if _is_vo else anvil.cut_symm.attn_recv_mc_qk[_blk]
                    anvil.cut_symm.publish_attn_slice_f32(_msl.view(2, 512, 512), _mc_t)
            anvil.cut_symm.pool.barrier(channel=1)
            if not KEEP_B4_MLP_FRZ1:
                anvil.mlp_publication.initialize()
    if getattr(anvil, '_hm_pending', False):
        torch.cuda.current_stream().wait_event(anvil._hm_done)
        anvil._hm_pending = False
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
        merged_w.copy_(qavg_c / denom)
    w_mlp = dist.all_gather_into_tensor(anvil.rank_stores[1], send_bufs[1], group=cut_group(1), async_op=True)
    _cs_end = anvil.cut_symm
    for _si, (_blk, _is_vo, _msl, _asl, _wb) in enumerate(merger.owned_attn_slices):
        _msl.lerp_(_asl, _wb)
        _cs_end.handoff_f32[_si * 2 : _si * 2 + 2].copy_(_msl.view(2, 512, 512))
    _cs_end.pool.barrier(channel=0)
    _rs0_end = anvil.rank_stores[0].view(world, 4, 512, 512)
    for _owner in range(world):
        _sidx = 0
        if _owner in VO_OWNER_BLK:
            _rs0_end[VO_OWNER_BLK[_owner], 2:4].copy_(_cs_end.handoff_peers[_owner][_sidx * 2 : _sidx * 2 + 2])
            _sidx += 1
        for _bq in QK_OWNER_BLKS.get(_owner, ()):
            _rs0_end[_bq, 0:2].copy_(_cs_end.handoff_peers[_owner][_sidx * 2 : _sidx * 2 + 2])
            _sidx += 1
    _cs_end.pool.barrier(channel=1)
    merger.end_merge_replicated()
    w_mlp.wait()
    # Materialize the exact branch order used in Cut. B2/B3 were
    # otherwise identity blocks and both their attention branches are zero.
    for name in ('c_fc', 'c_proj'):
        src = getattr(model.transformer.h[4].mlp, name).weight
        getattr(model.transformer.h[2].mlp, name).weight.copy_(src)
        src.zero_()
    model.resid_lambdas[2].copy_(model.resid_lambdas[4])
    model.x0_lambdas[2].copy_(model.x0_lambdas[4])
    model.resid_lambdas[4].fill_(1.)
    model.x0_lambdas[4].zero_()
    torch.cuda.synchronize()
    end_training()

    elapsed = time.perf_counter() - start
    if rank != 0:
        plan_pool.shutdown(wait=True)

    if rank == 0:
        cut_peaks = [torch.cuda.max_memory_allocated()] * len(updates)

    assert (model.x0_lambdas[list((1, 3, 5))] == 0).all(), (
        f'x0_lambdas={model.x0_lambdas.tolist()} resid_lambdas={model.resid_lambdas.tolist()} '
        f'id_loss={identity.model.loss.item()} bad_cut={(~torch.isfinite(cut_loss_sums)).nonzero().flatten()[:8].tolist()}'
    )
    identity_loss = average_ranks(identity.model.loss.clone())
    # Every Cut update's clean loss, from the sums wide_step took (NaN where none was written).
    if not (torch.isfinite(identity_loss).all() and torch.isfinite(cut_loss_sums).all()):
        bad = (~torch.isfinite(cut_loss_sums)).nonzero().flatten()[:4].tolist()
        raise FloatingPointError(f'Identity loss {identity_loss.item()}, first non-finite Cut indices {bad}')
    cut_losses = average_ranks(torch.cat((cut_loss_sums[:nw], cut_loss_sums[nw:FREEZE_STEP1]/2, cut_loss_sums[FREEZE_STEP1:]*(2.0/frk))) / (2*settings.model.sequence_len))
    identity.close()
    state = {name: value.detach().cpu() for name, value in model.state_dict().items()}
    assert state['transformer.h.0.mlp.c_fc.weight'][cut_mlp.INPUT_UNITS:].count_nonzero().item() == 0
    assert state['transformer.h.0.mlp.c_proj.weight'][:, cut_mlp.INPUT_UNITS:].count_nonzero().item() == 0
    for kind in ('c_q', 'c_proj'):
        assert state[f'transformer.h.0.attn.{kind}.weight'].count_nonzero().item() == 0
    if rank == 7:
        for k in ('c_q', 'c_k'):
            hv = state[f'transformer.h.7.attn.{k}.weight'].reshape(8, 64, 512)
            if B7_GROUPS == 2 and B7_SYM44:
                assert torch.equal(hv[0], hv[1]) and torch.equal(hv[0:2], hv[2:4]) and torch.equal(hv[4], hv[5]) and torch.equal(hv[4:6], hv[6:8])
            elif B7_GROUPS == 2:
                assert torch.equal(hv[0], hv[1]) and torch.equal(hv[2], hv[3]) and torch.equal(hv[2:4], hv[4:6]) and hv[6:].count_nonzero().item() == 0
            else:
                assert torch.equal(hv[0::2], hv[1::2]) and torch.equal(hv[4:6], hv[6:8])
    assert state['transformer.h.3.attn.c_proj.weight'][:, HD:].count_nonzero().item() == 0
    assert state['transformer.h.3.attn.c_v.weight'][HD:].count_nonzero().item() == 0
    assert state['value_embeds.3.weight'][:, HD:].count_nonzero().item() == 0
    for name in ('c_q', 'c_k', 'c_v', 'c_proj'):
        assert state[f'transformer.h.3.attn.{name}.weight'].count_nonzero().item() == 0
    assert state['value_embeds.3.weight'].count_nonzero().item() == 0
    assert state['transformer.h.4.mlp.c_fc.weight'].count_nonzero().item() == 0
    assert state['transformer.h.4.mlp.c_proj.weight'].count_nonzero().item() == 0
    assert state['transformer.h.3.mlp.c_fc.weight'].count_nonzero().item() == 0
    assert state['transformer.h.3.mlp.c_proj.weight'].count_nonzero().item() == 0
    for name in ('c_v', 'c_proj'):
        assert state[f'transformer.h.2.attn.{name}.weight'].count_nonzero().item() == 0
    if B6_KEEP == 0:
        for name in ('c_q', 'c_k', 'c_v', 'c_proj'):
            assert state[f'transformer.h.6.attn.{name}.weight'].count_nonzero().item() == 0
    if rank == 0:
        w = state['transformer.h.0.mlp.c_proj.weight'].view(256, 2, 2048)
        a = anvil.writer_axis.cpu()
        assert torch.linalg.vector_norm(w - (w * a).sum(1, keepdim=True) * a) < 1e-5 * w.norm()
    if rank == 1:
        key = state['transformer.h.1.attn.c_k.weight'].view(H, 2, 8, 4, D)
        basis = anvil.key_band_basis.cpu().view(H, 2, 8, 4, 1)
        projected = basis * (basis * key).sum((1, 3), keepdim=True)
        assert (key - projected).norm() < 1e-5 * key.norm()
        for kind in ('c_q', 'c_k'):
            w1 = state[f'transformer.h.1.attn.{kind}.weight'].float()
            sv = torch.linalg.svdvals(w1)
            assert sv[1] < 1e-3 * sv[0]
    result = dict(
        val_loss=evaluate(state, args.data_dir), train_seconds=round(elapsed, 2),
        steps=len(updates) + ACTUAL_IDENTITY_STEPS, identity_steps=ACTUAL_IDENTITY_STEPS, cut_steps=len(updates),
        seqs=train_count + USED_ID_ROWS,
        tokens=(train_count + USED_ID_ROWS) * settings.model.sequence_len,
        peak_cuda_gb=round(torch.cuda.max_memory_allocated() / 1e9, 3), average_samples=len(average_steps),
    )
    if rank == 0:
        assert (2 * TOTAL_WIDE_STEPS) % identity_batches.WINDOW == 0
        plan_pool.shutdown(wait=True)
        used = torch.cat((es_kept, ws_out, long_out))
        unused_id = len(identity_indices) - USED_ID_ROWS
        all_used = torch.cat((identity_indices[:USED_ID_ROWS], used))
        expected = TRAIN_ROWS - CUT_OMIT_BATCHES * settings.wide_rows - unused_id
        assert all_used.unique().numel() == len(all_used) == result['seqs'] == expected
        metrics = metrics_records(updates, settings, identity_loss.item(),
                                  start_event.elapsed_time(identity_end) / 1000,
                                  cut_losses.tolist(), cut_peaks, start_event.elapsed_time(cut_end) / 1000)
        (args.output / 'metrics.jsonl').write_text(''.join(json.dumps(m) + '\n' for m in metrics))
        if not args.no_ckpt:
            torch.save(state, args.output / 'final.pt')
        (args.output / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
        print(json.dumps(result), flush=True)


def main():
    global SEED
    torch.set_grad_enabled(False)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data-dir', type=Path, default=Path('data'))
    parser.add_argument('--output', type=Path, default=Path('logs/speedrun'))
    parser.add_argument('--no-ckpt', action='store_true')
    parser.add_argument('--seed', type=int, default=SEED)
    args, _ = parser.parse_known_args()
    SEED = args.seed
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
