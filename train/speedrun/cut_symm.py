"""Hopper NVSwitch symmetric-memory, direct P2P, and multimem collectives for Cut.

Coordinates 8-rank symmetric slabs, multicast reduction/publication, and per-block
release/acquire publication flags across Cut estimate, MLP/attention ANVIL, and
8-way sharded CutAdam update streams."""
import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem
import triton
import triton.language as tl
from cut_mlp import INPUT_UNITS


@triton.jit
def _mm_bf16_k(A, B, OFF: tl.constexpr, N: tl.constexpr, C: tl.constexpr, T: tl.constexpr, MODE: tl.constexpr):
    pid, ln, a, b = tl.program_id(0), tl.arange(0, T), A.to(tl.uint64), B.to(tl.uint64)
    for k in range(pid, N // T, C):
        i = (k * T + ln).to(tl.uint64)
        if MODE == 0:
            tl.inline_asm_elementwise(
                "{.reg .b32 r0,r1,r2,r3; multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2 {r0,r1,r2,r3},[$1]; st.global.v4.b32 [$2],{r0,r1,r2,r3}; mov.u32 $0,0;}",
                "=r,l,l", [a + (OFF + i) * 16, b + i * 16], tl.uint32, False, 1)
        elif MODE == 1:
            tl.inline_asm_elementwise(
                "{.reg .b32 x,y,z,w; ld.global.v4.b32 {x,y,z,w},[$1]; multimem.st.relaxed.sys.global.v4.f32 [$2],{x,y,z,w}; mov.u32 $0,0;}",
                "=r,l,l", [a + i * 16, b + (OFF + i) * 16], tl.uint32, False, 1)
        else:
            tl.inline_asm_elementwise(
                "{.reg .b32 r0,r1,r2,r3; multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2 {r0,r1,r2,r3},[$1]; multimem.st.relaxed.sys.global.v4.f32 [$1],{r0,r1,r2,r3}; mov.u32 $0,0;}",
                "=r,l", [a + (OFF + i) * 16], tl.uint32, False, 1)


@triton.jit
def _mm_f32_cov_ld_k(Mc, Dst, C: tl.constexpr):
    """Persistent C-CTA multimem.ld_reduce.add.v4.f32 of 512*512 fp32 (65536 float4s = 1MB)."""
    pid = tl.program_id(0).to(tl.uint64)
    mc = Mc.to(tl.uint64)
    dst = Dst.to(tl.uint64)
    v256 = tl.arange(0, 256).to(tl.uint64)
    for blk in range(pid, 256, C):
        off = (blk * 256 + v256) * 16
        tl.inline_asm_elementwise(
            "{.reg .f32 r0,r1,r2,r3; multimem.ld_reduce.relaxed.sys.global.add.v4.f32 {r0,r1,r2,r3},[$1]; st.global.v4.f32 [$2],{r0,r1,r2,r3}; mov.u32 $0,0;}",
            "=r,l,l", [mc + off, dst + off], dtype=tl.uint32, is_pure=False, pack=1)


@triton.jit
def _lm_sum_part_k(GLm, LmPart):
    """Vectorized 2D (16x64) partial column sums of local lm_head gradient."""
    block = tl.program_id(0).to(tl.int64)
    rb = block // 8
    cb = block % 8
    r_off = tl.arange(0, 16)[:, None].to(tl.int64)
    c_off = (cb * 64 + tl.arange(0, 64))[None, :].to(tl.int64)
    acc = tl.zeros((16, 64), dtype=tl.float32)
    base_row = rb * 128
    for r in tl.static_range(0, 128, 16):
        acc += tl.load(GLm + (base_row + r + r_off) * 512 + c_off, eviction_policy='evict_first').to(tl.float32)
    tl.store(LmPart + rb * 512 + cb * 64 + tl.arange(0, 64), tl.sum(acc, axis=0))


@triton.jit
def _lm_col_reduce_local_k(LmPart, OutCol):
    """Finish local 32->1 reduction of lm_head column sums into 2KB symm_mem slot (8 CTAs)."""
    cb = tl.program_id(0).to(tl.int64)
    col = cb * 64 + tl.arange(0, 64)
    acc = tl.zeros((64,), dtype=tl.float32)
    for b in tl.static_range(32):
        acc += tl.load(LmPart + b * 512 + col)
    tl.store(OutCol + col, acc)


_B0_PACKET = 2 * 512 * INPUT_UNITS
_FULL_PACKET = 2 * 512 * 2048
MLP_ELEM_OFF = {0: 0, 1: _B0_PACKET} | {
    r: _B0_PACKET + 256 + (r - 3) * _FULL_PACKET for r in range(4,8)
}
ATTN_ELEM_OFF = {1: 262272, 3: 786688, 4: 983296, 5: 2031872, 6: 3080448, 7: 4129024}


@triton.jit
def _signal_b1_ready_k(P0, P1, P2, P3, P4, P5, P6, P7, GenPtr):
    """Flush prior NVSwitch multimem.st writes from Rank 1 and release-store generation to all 8 peers."""
    gen = tl.load(GenPtr) + 1
    tl.store(GenPtr, gen)
    tl.inline_asm_elementwise(
        "{.reg .u32 tid; .reg .pred p; mov.u32 tid, %tid.x; setp.ne.u32 p, tid, 0; @p bra DONE_SIG1; "
        "fence.acq_rel.sys; "
        "st.release.sys.global.u32 [$1], $9; st.release.sys.global.u32 [$2], $9; "
        "st.release.sys.global.u32 [$3], $9; st.release.sys.global.u32 [$4], $9; "
        "st.release.sys.global.u32 [$5], $9; st.release.sys.global.u32 [$6], $9; "
        "st.release.sys.global.u32 [$7], $9; st.release.sys.global.u32 [$8], $9; "
        "DONE_SIG1: bar.sync 0; mov.u32 $0, 0;}",
        "=r,l,l,l,l,l,l,l,l,r",
        [P0.to(tl.uint64), P1.to(tl.uint64), P2.to(tl.uint64), P3.to(tl.uint64),
         P4.to(tl.uint64), P5.to(tl.uint64), P6.to(tl.uint64), P7.to(tl.uint64), gen],
        dtype=tl.uint32, is_pure=False, pack=1)


@triton.jit
def _wait_b1_ready_k(FlagLocal, GenPtr):
    """1-thread acquire spin-wait until Rank 1 (B1 c_proj) has published."""
    want = tl.load(GenPtr) + 1
    tl.store(GenPtr, want)
    ptr0 = FlagLocal.to(tl.uint64)
    tl.inline_asm_elementwise(
        "{.reg .u32 tid, v0; .reg .pred pt, p0; "
        "mov.u32 tid, %tid.x; setp.ne.u32 pt, tid, 0; @pt bra DONE_WAIT1; "
        "WAIT_B1_LOOP: "
        "ld.acquire.sys.global.u32 v0, [$1]; "
        "setp.lt.u32 p0, v0, $2; "
        "@p0 bra WAIT_B1_LOOP; "
        "DONE_WAIT1: bar.sync 0; mov.u32 $0, 0;}",
        "=r,l,r",
        [ptr0, want],
        dtype=tl.uint32, is_pure=False, pack=1)



@triton.jit
def _wait_pair_ready_k(FlagA, FlagB, GenPtr):
    """1-thread acquire spin-wait until both FlagA and FlagB >= want."""
    want = tl.load(GenPtr) + 1
    tl.store(GenPtr, want)
    pa = FlagA.to(tl.uint64)
    pb = FlagB.to(tl.uint64)
    tl.inline_asm_elementwise(
        "{.reg .u32 tid, va, vb; .reg .pred pt, pa, pb; "
        "mov.u32 tid, %tid.x; setp.ne.u32 pt, tid, 0; @pt bra DONE_WP; "
        "WAIT_WPA: ld.acquire.sys.global.u32 va, [$1]; setp.lt.u32 pa, va, $3; @pa bra WAIT_WPA; "
        "WAIT_WPB: ld.acquire.sys.global.u32 vb, [$2]; setp.lt.u32 pb, vb, $3; @pb bra WAIT_WPB; "
        "DONE_WP: bar.sync 0; mov.u32 $0, 0;}",
        "=r,l,l,r", [pa, pb, want], dtype=tl.uint32, is_pure=False, pack=1)


@triton.jit
def _mm_f32_2048_st_k(Src, Mc):
    """16-CTA x 1-warp (32 threads x v4.f32 = 128 f32/CTA) multimem.st of 2048 fp32 (8KB, zero dup)."""
    pid = tl.program_id(0).to(tl.uint64)
    lane = tl.arange(0, 32).to(tl.uint64)
    off = (pid * 32 + lane) * 16
    s = Src.to(tl.uint64) + off
    m = Mc.to(tl.uint64) + off
    tl.inline_asm_elementwise(
        "{.reg .b32 x,y,z,w; ld.global.v4.b32 {x,y,z,w},[$1]; multimem.st.relaxed.sys.global.v4.f32 [$2],{x,y,z,w}; mov.u32 $0,0;}",
        "=r,l,l", [s, m], dtype=tl.uint32, is_pure=False, pack=1)


@triton.jit
def _mm_v4_1elem_st_k(Src, Mc):
    """1-thread multimem.st of 16 bytes (4 int32/f32) to Mc."""
    s = Src.to(tl.uint64)
    m = Mc.to(tl.uint64)
    tl.inline_asm_elementwise(
        "{.reg .u32 tid,x,y,z,w; .reg .pred pt; mov.u32 tid, %tid.x; setp.ne.u32 pt, tid, 0; @pt bra DONE_V4S; "
        "ld.global.v4.b32 {x,y,z,w}, [$1]; multimem.st.relaxed.sys.global.v4.f32 [$2], {x,y,z,w}; "
        "DONE_V4S: mov.u32 $0, 0;}",
        "=r,l,l", [s, m], dtype=tl.uint32, is_pure=False, pack=1)


class CutSymm:
    """Single unified NVSwitch symmetric-memory pool for all Cut wires, replicas, 5 token tables, and sharded lm_head."""

    def __init__(self, device, rank: int, world: int, mlp_wire_len: int, packed_len: int,
                 rest_start: int, lm_head_off: int, table_off: int, tbl5_mode: str = '8way'):
        self.device, self.rank, self.world = device, rank, world
        self.rest_start = rest_start
        self.lm_head_off = lm_head_off
        self.table_off = table_off
        self.tbl5_mode = tbl5_mode
        assert rest_start == 5177600 and lm_head_off == 5178640 and table_off == 7275792
        assert tbl5_mode == '8way'
        self.tbl5_active = True
        self.tbl5_shard_idx = rank
        self.tbl5_words = 512
        self.tbl5_w_start = rank * 512
        self.tbl5_c = 16
        self.tbl5_c_per_tbl = 8

        self.group = dist.new_group()
        mlp_pad = ((mlp_wire_len + 127) // 128) * 128
        mlp_recv_len = world * 2 * 2048 * 512
        packed_pad = ((packed_len + 127) // 128) * 128
        attn_recv_len = world * 4 * 512 * 512
        tbl5_len = 5 * 4096 * 512
        lm_bf_len = 4096 * 512
        lm_f32_len_bf = 4096 * 512 * 2
        lm_msq_len_bf = 4096 * 2
        lm_col_len_bf = 512 * 2
        sq_len_bf = 128  # 16 fp32 (mlp_sq) + 48 fp32 (attn_sq) = 64 fp32 = 128 bf16
        cov_len_bf = 512 * 512 * 2  # 1MB fp32 head_gram covariance multimem slot
        hm_bf_len = 512 * 512       # 512KB bf16 head_metric multicast slot
        b1_flag_len_bf = 64
        mlp_amax_len_bf = 8 * 4 * 2        # (8, 4) int32 = 128 bytes
        mlp_rr_len_bf = 5 * 2048 * 2       # (5, 2048) f32 = 40 KB
        mlp_wcp_len_bf = 3 * 2048 * 2      # (3, 2048) f32 = 24 KB

        total = (mlp_pad + mlp_recv_len + packed_pad + attn_recv_len + tbl5_len
                 + lm_bf_len + lm_f32_len_bf + lm_msq_len_bf + lm_col_len_bf + sq_len_bf + cov_len_bf
                 + hm_bf_len + b1_flag_len_bf
                 + mlp_amax_len_bf + mlp_rr_len_bf + mlp_wcp_len_bf)
        self.slab = symm_mem.empty((total,), dtype=torch.bfloat16, device=device)
        self.slab.zero_()
        self.pool = symm_mem.rendezvous(self.slab, group=self.group)
        mc = self.pool.multicast_ptr
        if not mc:
            raise RuntimeError("NVSwitch multicast (cuMulticast) required for CutSymm")
        self.mc = mc

        o_mlp_w = 0
        o_mlp_r = mlp_pad
        o_pack = o_mlp_r + mlp_recv_len
        o_attn_r = o_pack + packed_pad
        o_tbl5 = o_attn_r + attn_recv_len
        o_lm_bf = o_tbl5 + tbl5_len
        o_lm_f32 = o_lm_bf + lm_bf_len
        o_lm_msq = o_lm_f32 + lm_f32_len_bf
        o_lm_col = o_lm_msq + lm_msq_len_bf
        o_sq = o_lm_col + lm_col_len_bf
        o_cov = o_sq + sq_len_bf
        o_hm_bf = o_cov + cov_len_bf
        o_b1 = o_hm_bf + hm_bf_len
        o_m_amax = o_b1 + b1_flag_len_bf
        o_m_rr = o_m_amax + mlp_amax_len_bf
        o_m_wcp = o_m_rr + mlp_rr_len_bf

        self.early_wire = self.slab[o_mlp_w:o_mlp_w + mlp_wire_len]
        self.mlp_recv = self.slab[o_mlp_r:o_mlp_r + mlp_recv_len].view(world, 2 * 2048 * 512)
        self.mlp_recv_mc = mc + o_mlp_r * 2
        self.mlp_recv_mc_self0 = self.mlp_recv_mc + rank * (2 * 2048 * 512 * 2)
        self.mlp_recv_mc_self1 = self.mlp_recv_mc_self0 + (2048 * 512 * 2)

        self.packed = self.slab[o_pack:o_pack + packed_len]
        self.small_mc = mc + (o_pack + rest_start) * 2
        self.lm_head_mc = mc + (o_pack + lm_head_off) * 2
        self.tables_mc = mc + (o_pack + table_off) * 2
        self.lm_grad_local = self.packed[lm_head_off : lm_head_off + 4096 * 512]

        self.attn_recv = self.slab[o_attn_r:o_attn_r + attn_recv_len].view(world, 4, 512, 512)
        self.attn_recv_mc = mc + o_attn_r * 2
        self.attn_recv_mc_self_qk = self.attn_recv_mc + rank * (4 * 512 * 512 * 2)
        self.attn_recv_mc_self_vo = self.attn_recv_mc_self_qk + (2 * 512 * 512 * 2)

        self.tbl5_slab = self.slab[o_tbl5:o_tbl5 + tbl5_len]
        self.tbl5_mc = mc + o_tbl5 * 2
        self.tbl5_views = {
            '1': self.tbl5_slab[0 * 4096 * 512 : 1 * 4096 * 512].view(4096, 512),
            '3': self.tbl5_slab[1 * 4096 * 512 : 2 * 4096 * 512].view(4096, 512),
            '5': self.tbl5_slab[2 * 4096 * 512 : 3 * 4096 * 512].view(4096, 512),
            '7': self.tbl5_slab[3 * 4096 * 512 : 4 * 4096 * 512].view(4096, 512),
            'wte': self.tbl5_slab[4 * 4096 * 512 : 5 * 4096 * 512].view(4096, 512),
        }

        # Multicast-backed lm_head fp32 master, bf16 mirror, msq, and 2KB col-sum slot
        self.lm_w_bf16 = self.slab[o_lm_bf:o_lm_bf + lm_bf_len].view(4096, 512)
        self.lm_w_bf16_mc = mc + o_lm_bf * 2
        self.lm_w_f32 = self.slab[o_lm_f32:o_lm_f32 + lm_f32_len_bf].view(torch.float32).view(4096, 512)
        self.lm_w_f32_mc = mc + o_lm_f32 * 2
        self.lm_msq_f32 = self.slab[o_lm_msq:o_lm_msq + lm_msq_len_bf].view(torch.float32).view(4096)
        self.lm_msq_f32_mc = mc + o_lm_msq * 2
        self.lm_col_f32 = self.slab[o_lm_col:o_lm_col + lm_col_len_bf].view(torch.float32).view(512)
        self.lm_col_f32_mc = mc + o_lm_col * 2
        self.mlp_sq_f32 = self.slab[o_sq:o_sq + 32].view(torch.float32).view(16)
        self.mlp_sq_f32_mc = mc + o_sq * 2
        self.attn_sq_f32 = self.slab[o_sq + 32:o_sq + 128].view(torch.float32).view(48)
        self.attn_sq_f32_mc = mc + (o_sq + 32) * 2
        self.head_cov_f32 = self.slab[o_cov:o_cov + cov_len_bf].view(torch.float32).view(512, 512)
        self.head_cov_f32_mc = mc + o_cov * 2
        self.head_cov_red = torch.zeros((512, 512), device=device, dtype=torch.float32)
        self.head_metric_bf16 = self.slab[o_hm_bf:o_hm_bf + hm_bf_len].view(512, 512)
        self.head_metric_mc = mc + o_hm_bf * 2
        self.mlp_sq_part32 = torch.zeros((16, 32), device=device, dtype=torch.float32)
        self.attn_sq_part16 = torch.zeros((64, 16), device=device, dtype=torch.float32)

        # Multicast base addresses for V5 multimem.ld_reduce momentum!
        _mlp_slot_map = {0: 0, 1: 1, 4: 2, 5: 3, 6: 4, 7: 5}
        self.mlp_wire_mc_self = (mc + (o_mlp_w + MLP_ELEM_OFF[rank]) * 2) if rank in MLP_ELEM_OFF else 0
        self.mlp_sq_mc_self = (self.mlp_sq_f32_mc + _mlp_slot_map[rank] * 2 * 4) if rank in _mlp_slot_map else 0
        self.attn_wire_mc_self = (mc + (o_pack + ATTN_ELEM_OFF[rank]) * 2) if rank in ATTN_ELEM_OFF else 0
        self.attn_vo_mc_self = (mc + (o_pack + ATTN_ELEM_OFF[rank] + (2 * 262144 if rank >= 4 else 0)) * 2) if rank in ATTN_ELEM_OFF else 0
        self.attn_qk_wire_mc = {b: mc + (o_pack + ATTN_ELEM_OFF[b]) * 2 for b in ATTN_ELEM_OFF}
        self.attn_vo_wire_mc = {b: mc + (o_pack + ATTN_ELEM_OFF[b] + (2 * 262144 if b >= 4 else 0)) * 2 for b in ATTN_ELEM_OFF}
        self.attn_recv_mc_qk = {b: self.attn_recv_mc + b * (4 * 512 * 512 * 2) for b in range(world)}
        self.attn_recv_mc_vo = {b: self.attn_recv_mc + b * (4 * 512 * 512 * 2) + (2 * 512 * 512 * 2) for b in range(world)}
        if rank >= 4:
            self.attn_qk_sq_mc_self = self.attn_sq_f32_mc + ((rank - 4) * 10) * 4
            self.attn_vo_sq_mc_self = self.attn_sq_f32_mc + ((rank - 4) * 10 + 8) * 4
        elif rank == 1:
            self.attn_qk_sq_mc_self = 0
            self.attn_vo_sq_mc_self = self.attn_sq_f32_mc + 40 * 4
        elif rank == 3:
            self.attn_qk_sq_mc_self = self.attn_sq_f32_mc + 42 * 4
            self.attn_vo_sq_mc_self = self.attn_sq_f32_mc + 44 * 4
        else:
            self.attn_qk_sq_mc_self = 0
            self.attn_vo_sq_mc_self = 0

        # Direct 8-peer NVLink P2P views for MLP & Attn momentum (zero a2a, zero sq!)
        peers_raw = tuple(self.pool.get_buffer(r, (total,), torch.bfloat16) for r in range(world))
        _ho_bf = 24 * 512 * 512
        self.handoff_f32 = self.packed[:_ho_bf].view(torch.float32).view(12, 512, 512)
        self.handoff_peers = tuple(p[o_pack : o_pack + _ho_bf].view(torch.float32).view(12, 512, 512) for p in peers_raw)
        def _mk_slot(slot_idx, init_rel=1):
            off = o_b1 + slot_idx * 4
            loc = self.slab[off : off + 4].view(torch.int32)
            peers = tuple(p[off : off + 4].view(torch.int32) for p in peers_raw)
            g_rel = torch.full((1,), init_rel, device=device, dtype=torch.int32)
            g_wait = torch.zeros((1,), device=device, dtype=torch.int32)
            loc.fill_(1000000)
            return loc, peers, g_rel, g_wait

        self._mlp_flags = {b: _mk_slot(idx, 1) for idx, b in enumerate((0, 1, 4, 5, 6, 7))}
        self._vo_flags = {b: _mk_slot(6 + idx, 1) for idx, b in enumerate((1, 4, 5, 7))}
        self._qk_flags = {b: _mk_slot(10 + idx, 1) for idx, b in enumerate((4, 5, 7))}
        self._attn_pair_wait = {b: torch.zeros((1,), device=device, dtype=torch.int32) for b in (4, 5, 7)}
        self.hm_flag_local, self.hm_flag_peers, self.hm_gen_rel, self.hm_gen_wait = _mk_slot(13, 0)
        # Keep backwards-compatible aliases
        self.b0_flag_local, self.b0_flag_peers, self.b0_gen_rel, self.b0_gen_wait = self._mlp_flags[0]
        self.b1_flag_local, self.b1_flag_peers, self.b1_gen_rel, self.b1_gen_wait = self._mlp_flags[1]
        self.vo1_flag_local, self.vo1_flag_peers, self.vo1_gen_rel, self.vo1_gen_wait = self._vo_flags[1]
        self._slice_bf_tmp = torch.empty((2, 512, 512), device=device, dtype=torch.bfloat16)
        if rank in MLP_ELEM_OFF:
            mo = o_mlp_w + MLP_ELEM_OFF[rank]
            self.mlp_peers = tuple(p[mo:] for p in peers_raw)
        else:
            self.mlp_peers = None
        if rank in ATTN_ELEM_OFF:
            ao = o_pack + ATTN_ELEM_OFF[rank]
            self.attn_peers = tuple(p[ao:] for p in peers_raw)
            if rank >= 4:
                self.attn_vo_peers = tuple(p[ao + 2 * 262144:] for p in peers_raw)
            else:
                self.attn_vo_peers = self.attn_peers
        else:
            self.attn_peers = None
            self.attn_vo_peers = None
        self.rank1_ck_peers = tuple(p[o_pack + 128 : o_pack + 128 + 262144] for p in peers_raw)

        # Local scratch for 8-way sharded lm_head CutAdam & 2 KB reduced small
        self.small_reduced = torch.zeros((1040,), device=device, dtype=torch.bfloat16)

        self.lm_col_part = torch.empty((32, 512), device=device, dtype=torch.float32)
        self.lm_col_reduced = torch.zeros((512,), device=device, dtype=torch.float32)
        self.lm_grad_shard = torch.zeros((512, 512), device=device, dtype=torch.bfloat16)
        self.lm_f32_shard = torch.zeros((512, 512), device=device, dtype=torch.float32)
        self.lm_bf_shard = torch.zeros((512, 512), device=device, dtype=torch.bfloat16)
        self.lm_msq_shard = torch.zeros((512,), device=device, dtype=torch.float32)
        self.mlp_amax_v4 = self.slab[o_m_amax:o_m_amax + mlp_amax_len_bf].view(torch.int32).view(8, 4)
        self.mlp_amax_v4_mc = mc + o_m_amax * 2
        self.mlp_amax_mc_self = self.mlp_amax_v4_mc + rank * 16
        self.mlp_rr_stack = self.slab[o_m_rr:o_m_rr + mlp_rr_len_bf].view(torch.float32).view(5, 2048)
        self.mlp_rr_mc = mc + o_m_rr * 2
        _rr_slot = {1: 0, 4: 1, 5: 2, 6: 3, 7: 4}.get(rank, -1)
        self.mlp_rr_mc_self = (self.mlp_rr_mc + _rr_slot * 2048 * 4) if _rr_slot >= 0 else 0
        self.mlp_wcp567_sq = self.slab[o_m_wcp:o_m_wcp + mlp_wcp_len_bf].view(torch.float32).view(3, 2048)
        self.mlp_wcp567_mc = mc + o_m_wcp * 2
        self.mlp_wcp_mc_self = (self.mlp_wcp567_mc + (rank - 5) * 2048 * 4) if rank >= 5 else 0
        self._amax_tmp_v4 = torch.zeros((4,), device=device, dtype=torch.int32)
        self._rr_tmp = torch.empty((2048,), device=device, dtype=torch.float32)
        self._wcp_tmp = torch.empty((2048,), device=device, dtype=torch.float32)

    def clear_rank3_wire(self):
        """Zero Block-3's (3, 128, 512) slice in packed at early_short -> short transition."""
        self.packed[786688 : 786688 + 3 * 128 * 512].zero_()

    def compute_lm_col_local(self):
        """Local-only lm_head column sum inside est_graph right after write_lm_head (ZERO cross-GPU barriers!)."""
        _lm_sum_part_k[(256,)](self.lm_grad_local, self.lm_col_part, num_warps=4)
        _lm_col_reduce_local_k[(8,)](self.lm_col_part, self.lm_col_f32, num_warps=2)

    def ld_reduce_head_cov(self):
        """32-CTA NVSwitch multimem.ld_reduce.add.v4.f32 of 1MB head_gram covariance."""
        _mm_f32_cov_ld_k[(32,)](self.head_cov_f32_mc, self.head_cov_red, C=32, num_warps=8)

    def publish_bf16(self, src_bf16: torch.Tensor, dst_mc: int, ctas: int = 32):
        """Single-rank NVSwitch multimem.st of a contiguous BF16 buffer to all 8 ranks."""
        n_v4 = src_bf16.numel() // 8
        _mm_bf16_k[(ctas,)](src_bf16, dst_mc, 0, n_v4, ctas, 128, 1, num_warps=4)

    def ld_reduce_lm_shard(self):
        """1/8-sharded multimem.ld_reduce of this rank's 512 lm_head grad rows (0.5 MB)."""
        _mm_bf16_k[(64,)](self.lm_head_mc, self.lm_grad_shard, self.rank * 32768, 32768, 64, 256, 0, num_warps=4)

    def publish_mlp_weights_full(self, send_bf16):
        """Full 8-rank MLP weight multicast + BF16-exact amax/rr/wcp_sq metadata used at init / handoff / freeze."""
        import id_kernels
        fc_bf = send_bf16[:2048 * 512].view(2048, 512)
        cp_bf = send_bf16[2048 * 512:].view(512, 2048)
        id_kernels.compute_mlp_pub_stats_fast(
            fc_bf, cp_bf, self.rank, self._amax_tmp_v4,
            self._rr_tmp if self.mlp_rr_mc_self else None,
            self._wcp_tmp if self.mlp_wcp_mc_self else None,
        )
        self.pool.barrier(channel=4)
        _mm_bf16_k[(32,)](send_bf16, self.mlp_recv_mc, self.rank * 262144, 262144, 32, 256, 1, num_warps=8)
        _mm_v4_1elem_st_k[(1,)](self._amax_tmp_v4, self.mlp_amax_mc_self, num_warps=1)
        if self.mlp_rr_mc_self:
            _mm_f32_2048_st_k[(16,)](self._rr_tmp, self.mlp_rr_mc_self, num_warps=1)
        if self.mlp_wcp_mc_self:
            _mm_f32_2048_st_k[(16,)](self._wcp_tmp, self.mlp_wcp_mc_self, num_warps=1)
        self.pool.barrier(channel=5)

    def publish_attn_slice_f32(self, src_f32_2x512, mc_dst: int):
        self._slice_bf_tmp.copy_(src_f32_2x512)
        _mm_bf16_k[(16,)](self._slice_bf_tmp, mc_dst, 0, (2 * 512 * 512) // 8, 16, 256, 1, num_warps=8)

    def publish_attn_weights_full(self, send_bf16):
        """Full 8-rank Attention weight multicast used at initialization / handoff."""
        self.pool.barrier(channel=4)
        _mm_bf16_k[(32,)](send_bf16, self.attn_recv_mc, self.rank * 131072, 131072, 32, 256, 1, num_warps=8)
        self.pool.barrier(channel=5)

    def signal_mlp_ready(self, blk: int):
        _, peers, g_rel, _ = self._mlp_flags[blk]
        _signal_b1_ready_k[(1,)](*peers, g_rel, num_warps=1)

    def wait_mlp_ready(self, blk: int):
        loc, _, _, g_wait = self._mlp_flags[blk]
        _wait_b1_ready_k[(1,)](loc, g_wait, num_warps=1)

    def signal_vo_ready(self, blk: int):
        _, peers, g_rel, _ = self._vo_flags[blk]
        _signal_b1_ready_k[(1,)](*peers, g_rel, num_warps=1)

    def wait_vo_ready(self, blk: int):
        loc, _, _, g_wait = self._vo_flags[blk]
        _wait_b1_ready_k[(1,)](loc, g_wait, num_warps=1)

    def signal_qk_ready(self, blk: int):
        _, peers, g_rel, _ = self._qk_flags[blk]
        _signal_b1_ready_k[(1,)](*peers, g_rel, num_warps=1)

    def wait_attn_ready(self, blk: int):
        loc_v = self._vo_flags[blk][0]
        loc_q = self._qk_flags[blk][0]
        _wait_pair_ready_k[(1,)](loc_v, loc_q, self._attn_pair_wait[blk], num_warps=1)

    def wait_b1_ready(self):
        self.wait_mlp_ready(1)

    def signal_hm_ready(self):
        _signal_b1_ready_k[(1,)](*self.hm_flag_peers, self.hm_gen_rel, num_warps=1)

    def wait_hm_ready(self):
        _wait_b1_ready_k[(1,)](self.hm_flag_local, self.hm_gen_wait, num_warps=1)

    def reset_b1_flags(self, capture_mode: bool = False):
        val = 1000000 if capture_mode else 1
        for loc, _, g_rel, g_wait in (*self._mlp_flags.values(), *self._vo_flags.values(), *self._qk_flags.values()):
            loc.fill_(val)
            g_rel.fill_(1)
            g_wait.fill_(0)
        for gw in self._attn_pair_wait.values():
            gw.fill_(0)
        self.hm_flag_local.fill_(1000000 if capture_mode else 0)
        self.hm_gen_rel.fill_(0)
        self.hm_gen_wait.fill_(0)
