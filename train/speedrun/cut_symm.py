"""Hopper NVSwitch symmetric-memory, direct P2P, & multimem collectives for Cut (NVSwitch multimem).

- Zero NCCL in Cut (pre-warms cut_group(0/1) only for end-of-training snapshot merge).
- ZERO cross-GPU barriers inside est_graph! (Local lm_head col-sum only -> 2KB f32 ld_reduce at bar0).
- 3 barriers TOTAL per Cut step (bar4 at _early_ready, bar0 after est_graph, bar1 after wait_stream(early))!
- Early MLP P2P ANVIL + fused multimem.st at _early_ready on priority=0 stream (NO SM preemption of internals!).
- Post-estimate 8-way sharded 5-table CutAdam (2.6MB/rank) + 8-way sharded lm_head CutAdam (0.5MB/rank + multimem.st)
  || Attn V4 P2P + fused multimem.st + 1-CTA zero-barrier small."""
import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem
import triton
import triton.language as tl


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
def _mm_small_ld_130_k(Mc, Dst):
    """All ranks independently ld_reduce 130 vec16 (1,040 bf16: lambdas + ve_gates) into local Dst (zero extra barrier!)."""
    s, d = Mc.to(tl.uint64), Dst.to(tl.uint64)
    l0 = tl.arange(0, 128).to(tl.uint64) * 16
    tl.inline_asm_elementwise(
        "{.reg .b32 r0,r1,r2,r3; multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2 {r0,r1,r2,r3},[$1]; st.global.v4.b32 [$2],{r0,r1,r2,r3}; mov.u32 $0,0;}",
        "=r,l,l", [s + l0, d + l0], tl.uint32, False, 1)
    l1 = (128 + tl.arange(0, 2)).to(tl.uint64) * 16
    tl.inline_asm_elementwise(
        "{.reg .b32 r0,r1,r2,r3; multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2 {r0,r1,r2,r3},[$1]; st.global.v4.b32 [$2],{r0,r1,r2,r3}; mov.u32 $0,0;}",
        "=r,l,l", [s + l1, d + l1], tl.uint32, False, 1)


@triton.jit
def _mm_f32_128_ld_k(Mc, Dst):
    """1-CTA multimem.ld_reduce.add.v4.f32 of 512 fp32 (128 float4s = 2KB lm_head col sums)."""
    s, d = Mc.to(tl.uint64), Dst.to(tl.uint64)
    l0 = tl.arange(0, 128).to(tl.uint64) * 16
    tl.inline_asm_elementwise(
        "{.reg .f32 r0,r1,r2,r3; multimem.ld_reduce.relaxed.sys.global.add.v4.f32 {r0,r1,r2,r3},[$1]; st.global.v4.f32 [$2],{r0,r1,r2,r3}; mov.u32 $0,0;}",
        "=r,l,l", [s + l0, d + l0], tl.uint32, False, 1)


@triton.jit
def _mm_v4_st_128_k(Src, Mc, OFF_V4: tl.constexpr):
    """1-CTA multimem.st.v4.f32 of 128 vec16 (512 fp32 = 2KB lm_head msq shard)."""
    s, d = Src.to(tl.uint64), Mc.to(tl.uint64)
    l0 = tl.arange(0, 128).to(tl.uint64)
    tl.inline_asm_elementwise(
        "{.reg .b32 x,y,z,w; ld.global.v4.b32 {x,y,z,w},[$1]; multimem.st.relaxed.sys.global.v4.f32 [$2],{x,y,z,w}; mov.u32 $0,0;}",
        "=r,l,l", [s + l0 * 16, d + (OFF_V4 + l0) * 16], tl.uint32, False, 1)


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


@triton.jit
def _mm_5tbl_ld_reduce_k(TblGradMc, Dst, SHARD_IDX: tl.constexpr, WORDS: tl.constexpr, C: tl.constexpr):
    """Persistent C-CTA multimem.ld_reduce of this shard's WORDS words from all 5 tables in TblGradMc into contiguous Dst."""
    pid = tl.program_id(0)
    ln = tl.arange(0, 256).to(tl.uint64)
    g_mc = TblGradMc.to(tl.uint64)
    dst = Dst.to(tl.uint64)
    CHUNKS_PER_TBL: tl.constexpr = WORDS // 4     # 128 (512 words) or 512 (2048 words)
    SHIFT: tl.constexpr = 7 if WORDS == 512 else 9
    MASK: tl.constexpr = CHUNKS_PER_TBL - 1
    TOTAL_FULL: tl.constexpr = 4 * CHUNKS_PER_TBL
    VE3_CHUNKS: tl.constexpr = WORDS // 32        # 16 (512 words) or 64 (2048 words)
    W_BYTE: tl.constexpr = SHARD_IDX * WORDS * 512 * 2
    W3_BYTE: tl.constexpr = SHARD_IDX * WORDS * 64 * 2

    for c in range(pid, TOTAL_FULL, C):
        j = c >> SHIFT
        cb = (c & MASK).to(tl.uint64)
        src_base = tl.where(j == 0, 0,
                   tl.where(j == 1, 4096 * 576 * 2,
                   tl.where(j == 2, 4096 * 1088 * 2, 4096 * 1600 * 2))).to(tl.uint64)
        src_off = src_base + W_BYTE + (cb * 256 + ln) * 16
        dst_off = (c.to(tl.uint64) * 256 + ln) * 16
        tl.inline_asm_elementwise(
            "{.reg .b32 r0,r1,r2,r3; multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2 {r0,r1,r2,r3},[$1]; st.global.v4.b32 [$2],{r0,r1,r2,r3}; mov.u32 $0,0;}",
            "=r,l,l", [g_mc + src_off, dst + dst_off], tl.uint32, False, 1)
    for cb3 in range(pid, VE3_CHUNKS, C):
        src_off3 = (4096 * 512 * 2) + W3_BYTE + (cb3.to(tl.uint64) * 256 + ln) * 16
        dst_off3 = ((TOTAL_FULL + cb3).to(tl.uint64) * 256 + ln) * 16
        tl.inline_asm_elementwise(
            "{.reg .b32 r0,r1,r2,r3; multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2 {r0,r1,r2,r3},[$1]; st.global.v4.b32 [$2],{r0,r1,r2,r3}; mov.u32 $0,0;}",
            "=r,l,l", [g_mc + src_off3, dst + dst_off3], tl.uint32, False, 1)


@triton.jit
def _mm_5tbl_st_k(Src, TblParamMc, SHARD_IDX: tl.constexpr, WORDS: tl.constexpr, C: tl.constexpr):
    """Persistent C-CTA multimem.st of this shard's updated WORDS words of all 5 tables into TblParamMc."""
    pid = tl.program_id(0)
    ln = tl.arange(0, 256).to(tl.uint64)
    src = Src.to(tl.uint64)
    p_mc = TblParamMc.to(tl.uint64)
    TBL_4MB: tl.constexpr = 4096 * 512 * 2
    CHUNKS_PER_TBL: tl.constexpr = WORDS // 4
    SHIFT: tl.constexpr = 7 if WORDS == 512 else 9
    MASK: tl.constexpr = CHUNKS_PER_TBL - 1
    TOTAL_FULL: tl.constexpr = 4 * CHUNKS_PER_TBL
    VE3_CHUNKS: tl.constexpr = WORDS // 32
    W_BYTE: tl.constexpr = SHARD_IDX * WORDS * 512 * 2
    W_START: tl.constexpr = SHARD_IDX * WORDS

    for c in range(pid, TOTAL_FULL, C):
        j = c >> SHIFT
        cb = (c & MASK).to(tl.uint64)
        dst_base = tl.where(j == 0, 0,
                   tl.where(j == 1, 2 * TBL_4MB,
                   tl.where(j == 2, 3 * TBL_4MB, 4 * TBL_4MB))).to(tl.uint64)
        src_off = (c.to(tl.uint64) * 256 + ln) * 16
        dst_off = dst_base + W_BYTE + (cb * 256 + ln) * 16
        tl.inline_asm_elementwise(
            "{.reg .b32 x,y,z,w; ld.global.v4.b32 {x,y,z,w},[$1]; multimem.st.relaxed.sys.global.v4.f32 [$2],{x,y,z,w}; mov.u32 $0,0;}",
            "=r,l,l", [src + src_off, p_mc + dst_off], tl.uint32, False, 1)
    for cb3 in range(pid, VE3_CHUNKS, C):
        w_in_chunk = ln >> 3  # 0..31
        v_in_row = ln & 7     # 0..7
        src_off3 = ((TOTAL_FULL + cb3).to(tl.uint64) * 256 + ln) * 16
        dst_off3 = TBL_4MB + ((W_START + cb3.to(tl.uint64) * 32 + w_in_chunk) * 512 + v_in_row * 8) * 2
        tl.inline_asm_elementwise(
            "{.reg .b32 x,y,z,w; ld.global.v4.b32 {x,y,z,w},[$1]; multimem.st.relaxed.sys.global.v4.f32 [$2],{x,y,z,w}; mov.u32 $0,0;}",
            "=r,l,l", [src + src_off3, p_mc + dst_off3], tl.uint32, False, 1)











@triton.jit
def _rank3_mm_reduce_k(Rank3Mc, OutCk, OutCv, OutCprojT):
    """12-CTA NVSwitch multimem.ld_reduce of Rank 3's 384 KB slice (3, 128, 512) -> local HBM!
    Grid: (16, 3). Each CTA does 16*256 = 4096 bf16 = 512 vec8 -> ~4 us!"""
    pid = tl.program_id(0).to(tl.int64)
    kind = tl.program_id(1).to(tl.int64)
    ln = tl.arange(0, 256).to(tl.uint64)
    mc = Rank3Mc.to(tl.uint64)
    dst = tl.where(kind == 0, OutCk.to(tl.uint64),
          tl.where(kind == 1, OutCv.to(tl.uint64), OutCprojT.to(tl.uint64)))
    for i in tl.static_range(2):
        idx = (pid * 2 + i).to(tl.uint64) * 256 + ln
        src_addr = mc + (kind.to(tl.uint64) * 65536 + idx * 8) * 2
        dst_addr = dst + (idx * 8) * 2
        tl.inline_asm_elementwise(
            "{.reg .b32 r0,r1,r2,r3; multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2 {r0,r1,r2,r3},[$1]; st.global.v4.b32 [$2],{r0,r1,r2,r3}; mov.u32 $0,0;}",
            "=r,l,l", [src_addr, dst_addr], tl.uint32, False, 1)



@triton.jit
def _mlp_sq_fast_k(EarlyWire, OutPart):
    """Fast 3TB/s MLP local_sq: Grid (32, 12), num_warps=8. Static unrolled 4096-bf16 coalesced loads."""
    pid = tl.program_id(0).to(tl.int64)
    slot = tl.program_id(1)
    offs = tl.arange(0, 4096).to(tl.int64)
    acc = tl.zeros((4096,), dtype=tl.float32)
    if slot < 2:
        # 524288 elems / 32 = 16384 elems/pid = 4 x 4096
        base = slot.to(tl.int64) * 524288 + pid * 16384
        for i in tl.static_range(4):
            x = tl.load(EarlyWire + base + i * 4096 + offs, eviction_policy='evict_first').to(tl.float32)
            acc += x * x
    else:
        # Slots 2..11 -> ranks 1,4,5,6,7 (1048576 elems each -> 32768 elems/pid = 8 x 4096)
        b_large = tl.where(slot == 2, 1048576,
                  tl.where(slot == 3, 2097152,
                  tl.where(slot == 4, 3145984,
                  tl.where(slot == 5, 4194560,
                  tl.where(slot == 6, 5243136,
                  tl.where(slot == 7, 6291712,
                  tl.where(slot == 8, 7340288,
                  tl.where(slot == 9, 8388864,
                  tl.where(slot == 10, 9437440, 10486016))))))))).to(tl.int64)
        base = b_large + pid * 32768
        for i in tl.static_range(8):
            x = tl.load(EarlyWire + base + i * 4096 + offs, eviction_policy='evict_first').to(tl.float32)
            acc += x * x
    tl.store(OutPart + slot.to(tl.int64) * 32 + pid, tl.sum(acc, axis=0))


@triton.jit
def _sq_finish_32_k(InPart, OutSq):
    """1-CTA reduction of (16, 32) -> (16,)."""
    s = tl.arange(0, 16).to(tl.int64)
    acc = tl.zeros((16,), dtype=tl.float32)
    for i in tl.static_range(32):
        acc += tl.load(InPart + s * 32 + i)
    tl.store(OutSq + s, acc)


@triton.jit
def _attn_sq_fast_k(Packed, OutPart):
    """Local attention sum-of-squares; averages Block-7 tied Q/K head groups ({0,1}, {2,3}, {4,5,6,7}) in-place before squaring."""
    pid = tl.program_id(0).to(tl.int64)
    slot = tl.program_id(1)
    offs = tl.arange(0, 2048).to(tl.int64)
    acc = tl.zeros((2048,), dtype=tl.float32)
    if slot < 40:
        r_idx = slot // 10
        sub = slot % 10
        r_base = 983296 + r_idx.to(tl.int64) * 1048576
        if sub < 8:
            # 32768 / 16 = 2048 elems/pid for cq and ck
            if (r_idx == 3):
                if sub < 3:
                    o = r_base + sub.to(tl.int64) * 65536 + pid * 2048 + offs
                    q = tl.load(Packed + o).to(tl.float32); q2 = tl.load(Packed + o + 32768).to(tl.float32)
                    k = tl.load(Packed + o + 262144).to(tl.float32); k2 = tl.load(Packed + o + 262144 + 32768).to(tl.float32)
                    q=q+q2; k=k+k2
                    if sub==2:
                        q+=tl.load(Packed+o+65536).to(tl.float32)+tl.load(Packed+o+98304).to(tl.float32)
                        k+=tl.load(Packed+o+262144+65536).to(tl.float32)+tl.load(Packed+o+262144+98304).to(tl.float32)
                    w0=tl.where(sub==2,.25,.5); q=(q*w0).to(tl.bfloat16); k=(k*w0).to(tl.bfloat16)
                    tl.store(Packed + o, q); tl.store(Packed + o + 262144, k)
                    q = q.to(tl.float32); k = k.to(tl.float32); acc = q * q + k * k
            else:
                h_off = sub.to(tl.int64) * 32768 + pid * 2048
                xq = tl.load(Packed + r_base + h_off + offs, eviction_policy='evict_first').to(tl.float32)
                xk = tl.load(Packed + r_base + 262144 + h_off + offs, eviction_policy='evict_first').to(tl.float32)
                acc = xq * xq + xk * xk
        else:
            # 262144 / 16 = 16384 = 8 x 2048
            v_off = r_base + (2 + (sub - 8)).to(tl.int64) * 262144 + pid * 16384
            for i in tl.static_range(8):
                xv = tl.load(Packed + v_off + i * 2048 + offs, eviction_policy='evict_first').to(tl.float32)
                acc += xv * xv
    elif slot < 42:
        v_off = (262272 + (slot - 40).to(tl.int64) * 262144) + pid * 16384
        for i in tl.static_range(8):
            xv = tl.load(Packed + v_off + i * 2048 + offs, eviction_policy='evict_first').to(tl.float32)
            acc += xv * xv
    else:
        sub3 = slot - 42
        if sub3 < 2:
            b3 = 786688 + sub3.to(tl.int64) * 32768 + pid * 2048
            x3 = tl.load(Packed + b3 + offs, eviction_policy='evict_first').to(tl.float32)
            acc = x3 * x3
        else:
            b3 = 786688 + (sub3 - 1).to(tl.int64) * 65536 + pid * 4096
            for i in tl.static_range(2):
                x3 = tl.load(Packed + b3 + i * 2048 + offs, eviction_policy='evict_first').to(tl.float32)
                acc += x3 * x3
    tl.store(OutPart + slot.to(tl.int64) * 16 + pid, tl.sum(acc, axis=0))


@triton.jit
def _sq_finish_16_48_k(InPart, OutSq):
    """1-CTA reduction of (48, 16) -> (48,)."""
    s = tl.arange(0, 64).to(tl.int64)
    m = s < 48
    acc = tl.zeros((64,), dtype=tl.float32)
    for i in tl.static_range(16):
        acc += tl.load(InPart + s * 16 + i, mask=m, other=0.0)
    tl.store(OutSq + s, acc, mask=m)


MLP_ELEM_OFF = {0: 0, 1: 1048576, 4: 3145984, 5: 5243136, 6: 7340288, 7: 9437440}
ATTN_ELEM_OFF = {1: 262272, 3: 786688, 4: 983296, 5: 2031872, 6: 3080448, 7: 4129024}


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
        assert tbl5_mode in ('r02', '8way', 'r0123', 'r01237')

        if tbl5_mode == 'r02':
            self.tbl5_active = (rank in (0, 2))
            self.tbl5_shard_idx = 0 if rank == 0 else (1 if rank == 2 else -1)
            self.tbl5_words = 2048
            self.tbl5_w_start = 0 if rank == 0 else (2048 if rank == 2 else 0)
            self.tbl5_c = 64
            self.tbl5_c_per_tbl = 32
        elif tbl5_mode == 'r0123':
            # Asymmetric 5tbl NVSwitch load-balancing: R0/R2 take 1536w (120 CTAs on 132 idle SMs),
            # R1/R3 keep 512w (40 CTAs), R4..7 drop to 0w -> ZERO 5tbl SM contention on stragglers R4..7!
            _cfg = {0: (0, 1536, 24), 1: (1536, 512, 8), 2: (2048, 1536, 24), 3: (3584, 512, 8)}
            if rank in _cfg:
                self.tbl5_active = True
                self.tbl5_w_start, self.tbl5_words, self.tbl5_c_per_tbl = _cfg[rank]
                self.tbl5_shard_idx = rank
                self.tbl5_c = self.tbl5_c_per_tbl * 2
            else:
                self.tbl5_active = False
                self.tbl5_w_start, self.tbl5_words, self.tbl5_c_per_tbl = 0, 0, 0
                self.tbl5_shard_idx = -1
                self.tbl5_c = 0
        elif tbl5_mode == 'r01237':
            # 5-rank asymmetric load-balancing paired with B7 4-polar QK (R7 half-loaded!):
            # R0/R2=1280w (100 CTAs), R1/R3/R7=512w (40 CTAs), R4/R5/R6=0w!
            _cfg = {0: (0, 1280, 20), 1: (1280, 512, 8), 2: (1792, 1280, 20), 3: (3072, 512, 8), 7: (3584, 512, 8)}
            if rank in _cfg:
                self.tbl5_active = True
                self.tbl5_w_start, self.tbl5_words, self.tbl5_c_per_tbl = _cfg[rank]
                self.tbl5_shard_idx = rank
                self.tbl5_c = self.tbl5_c_per_tbl * 2
            else:
                self.tbl5_active = False
                self.tbl5_w_start, self.tbl5_words, self.tbl5_c_per_tbl = 0, 0, 0
                self.tbl5_shard_idx = -1
                self.tbl5_c = 0
        else:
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

        total = (mlp_pad + mlp_recv_len + packed_pad + attn_recv_len + tbl5_len
                 + lm_bf_len + lm_f32_len_bf + lm_msq_len_bf + lm_col_len_bf + sq_len_bf)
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
        self.mlp_sq_part = torch.zeros((16, 16), device=device, dtype=torch.float32)
        self.attn_sq_part = torch.zeros((64, 8), device=device, dtype=torch.float32)
        self.rank3_ck_buf = torch.zeros((128, 512), device=device, dtype=torch.bfloat16)
        self.rank3_cv_buf = torch.zeros((128, 512), device=device, dtype=torch.bfloat16)
        self.rank3_co_buf = torch.zeros((128, 512), device=device, dtype=torch.bfloat16)
        self.mlp_sq_part32 = torch.zeros((16, 32), device=device, dtype=torch.float32)
        self.attn_sq_part16 = torch.zeros((64, 16), device=device, dtype=torch.float32)
        self.mlp_grad_local = torch.zeros((2 * 2048 * 512,), device=device, dtype=torch.bfloat16)
        self.attn_grad_local = torch.zeros((4 * 512 * 512,), device=device, dtype=torch.bfloat16)

        # Multicast base addresses for V5 multimem.ld_reduce momentum!
        _mlp_slot_map = {0: 0, 1: 1, 4: 2, 5: 3, 6: 4, 7: 5}
        self.mlp_wire_mc_self = (mc + (o_mlp_w + MLP_ELEM_OFF[rank]) * 2) if rank in MLP_ELEM_OFF else 0
        self.mlp_sq_mc_self = (self.mlp_sq_f32_mc + _mlp_slot_map[rank] * 2 * 4) if rank in _mlp_slot_map else 0
        self.attn_wire_mc_self = (mc + (o_pack + ATTN_ELEM_OFF[rank]) * 2) if rank in ATTN_ELEM_OFF else 0
        self.attn_vo_mc_self = (mc + (o_pack + ATTN_ELEM_OFF[rank] + (2 * 262144 if rank >= 4 else 0)) * 2) if rank in ATTN_ELEM_OFF else 0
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

        # Local scratch for sharded 5-table CutAdam, 8-way sharded lm_head CutAdam, & 2 KB reduced small
        shard_len = (4 * self.tbl5_words * 512 + self.tbl5_words * 64) if self.tbl5_active else 8
        self.tbl5_grad_shard = torch.zeros((shard_len,), device=device, dtype=torch.bfloat16)
        self.tbl5_param_shard = torch.zeros((shard_len,), device=device, dtype=torch.bfloat16)
        self.small_reduced = torch.zeros((1040,), device=device, dtype=torch.bfloat16)

        self.lm_col_part = torch.empty((32, 512), device=device, dtype=torch.float32)
        self.lm_col_reduced = torch.zeros((512,), device=device, dtype=torch.float32)
        self.lm_grad_shard = torch.zeros((512, 512), device=device, dtype=torch.bfloat16)
        self.lm_f32_shard = torch.zeros((512, 512), device=device, dtype=torch.float32)
        self.lm_bf_shard = torch.zeros((512, 512), device=device, dtype=torch.bfloat16)
        self.lm_msq_shard = torch.zeros((512,), device=device, dtype=torch.float32)

    def clear_rank3_wire(self):
        """Zero Block-3's (3, 128, 512) slice in packed at early_short -> short transition."""
        self.packed[786688 : 786688 + 3 * 128 * 512].zero_()

    def compute_lm_col_local(self):
        """Local-only lm_head column sum inside est_graph right after write_lm_head (ZERO cross-GPU barriers!)."""
        _lm_sum_part_k[(256,)](self.lm_grad_local, self.lm_col_part, num_warps=4)
        _lm_col_reduce_local_k[(8,)](self.lm_col_part, self.lm_col_f32, num_warps=2)

    def ld_reduce_lm_col(self):
        """1-CTA multimem.ld_reduce.add.v4.f32 of 512 fp32 lm_head col sums at bar0."""
        _mm_f32_128_ld_k[(1,)](self.lm_col_f32_mc, self.lm_col_reduced, num_warps=4)

    def ld_reduce_lm_shard(self):
        """1/8-sharded multimem.ld_reduce of this rank's 512 lm_head grad rows (0.5 MB)."""
        _mm_bf16_k[(16,)](self.lm_head_mc, self.lm_grad_shard, self.rank * 32768, 32768, 16, 256, 0, num_warps=8)

    def publish_lm_shard(self):
        """1/8-sharded multimem.st of updated lm_head fp32 (1MB), bf16 (0.5MB), and msq (2KB)."""
        _mm_bf16_k[(32,)](self.lm_f32_shard, self.lm_w_f32_mc, self.rank * 65536, 65536, 32, 256, 1, num_warps=8)
        _mm_bf16_k[(16,)](self.lm_bf_shard, self.lm_w_bf16_mc, self.rank * 32768, 32768, 16, 256, 1, num_warps=8)
        _mm_v4_st_128_k[(1,)](self.lm_msq_shard, self.lm_msq_f32_mc, self.rank * 128, num_warps=4)

    def reduce_small_local(self):
        """Zero-barrier 1-CTA multimem.ld_reduce of 1,040 bf16 small grads into local buffer."""
        _mm_small_ld_130_k[(1,)](self.small_mc, self.small_reduced, num_warps=4)

    def ld_reduce_5tbl_shard(self):
        if self.tbl5_active:
            _mm_5tbl_ld_reduce_k[(self.tbl5_c,)](
                self.tables_mc, self.tbl5_grad_shard,
                SHARD_IDX=self.tbl5_shard_idx, WORDS=self.tbl5_words, C=self.tbl5_c, num_warps=8)

    def publish_5tbl_shard(self):
        if self.tbl5_active:
            _mm_5tbl_st_k[(self.tbl5_c,)](
                self.tbl5_param_shard, self.tbl5_mc,
                SHARD_IDX=self.tbl5_shard_idx, WORDS=self.tbl5_words, C=self.tbl5_c, num_warps=8)

    def publish_attn_qk_postproj(self, send_bf16):
        """Tiny post-projection QK multicast ONLY for Rank 1 (c_k, 0.5MB) and Rank 3 (c_q+c_k, 1MB)."""
        r = self.rank
        if r == 1:
            _mm_bf16_k[(32,)](send_bf16[262144:], self.attn_recv_mc, r * 131072 + 32768, 32768, 32, 256, 1, num_warps=8)
        elif r == 3:
            _mm_bf16_k[(32,)](send_bf16, self.attn_recv_mc, r * 131072, 65536, 32, 256, 1, num_warps=8)

    def publish_mlp_weights_full(self, send_bf16):
        """Full 8-rank MLP weight multicast used at initialization / handoff."""
        self.pool.barrier(channel=4)
        _mm_bf16_k[(32,)](send_bf16, self.mlp_recv_mc, self.rank * 262144, 262144, 32, 256, 1, num_warps=8)
        self.pool.barrier(channel=5)

    def publish_attn_weights_full(self, send_bf16):
        """Full 8-rank Attention weight multicast used at initialization / handoff."""
        self.pool.barrier(channel=4)
        _mm_bf16_k[(32,)](send_bf16, self.attn_recv_mc, self.rank * 131072, 131072, 32, 256, 1, num_warps=8)
        self.pool.barrier(channel=5)


    def compute_mlp_sq_local(self):
        """Fast 3TB/s local deterministic sum-of-squares for 12 MLP matrices (~15.6 us, ZERO barriers)."""
        self.compute_mlp_sq_fast()

    def compute_attn_sq_local(self):
        """Fast 3TB/s local deterministic sum-of-squares for 46 Attn matrices/heads (~10.6 us, ZERO barriers)."""
        self.compute_attn_sq_fast()

    def reduce_rank3_mm(self):
        """NVSwitch multimem.ld_reduce of Rank 3's 384 KB slice into local HBM (~4 us)."""
        _rank3_mm_reduce_k[(16, 3)](self.attn_wire_mc_self, self.rank3_ck_buf, self.rank3_cv_buf, self.rank3_co_buf, num_warps=8)

    def compute_mlp_sq_fast(self):
        _mlp_sq_fast_k[(32, 12)](self.early_wire, self.mlp_sq_part32, num_warps=16)
        _sq_finish_32_k[(1,)](self.mlp_sq_part32, self.mlp_sq_f32, num_warps=1)

    def compute_attn_sq_fast(self):
        _attn_sq_fast_k[(16, 46)](self.packed, self.attn_sq_part16, num_warps=8)
        _sq_finish_16_48_k[(1,)](self.attn_sq_part16, self.attn_sq_f32, num_warps=1)

    def ld_reduce_mlp_contig(self, c: int = 32):
        if self.rank in MLP_ELEM_OFF:
            n_v = 131072 if self.rank == 0 else 262144  # vec8 count (1M or 2M bf16)
            _mm_bf16_k[(c,)](self.mlp_wire_mc_self, self.mlp_grad_local, 0, n_v, c, 256, 0, num_warps=8)

    def publish_mlp_contig(self, send_bf16, c: int = 32):
        _mm_bf16_k[(c,)](send_bf16, self.mlp_recv_mc, self.rank * 262144, 262144, c, 256, 1, num_warps=8)

    def ld_reduce_attn_contig(self, c: int = 32):
        if self.rank >= 4:
            _mm_bf16_k[(c,)](self.attn_wire_mc_self, self.attn_grad_local, 0, 131072, c, 256, 0, num_warps=8)
        elif self.rank == 1:
            _mm_bf16_k[(c,)](self.attn_vo_mc_self, self.attn_grad_local, 0, 65536, c, 256, 0, num_warps=8)

    def publish_attn_contig(self, send_bf16, c: int = 32):
        _mm_bf16_k[(c,)](send_bf16, self.attn_recv_mc, self.rank * 131072, 131072, c, 256, 1, num_warps=8)
