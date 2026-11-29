"""Block 5's attention replay for root 4: block 4's MLP writer and root 4's frame through block 5's query matrix, and
both rows' selected queries with their strong keys and value tables."""
import torch
import triton
import triton.language as tl
import bin_attention


@torch.compile(dynamic=False)
def project_weights(writer, frame, query_bf16):
    """The full product writer @ query^T and frame @ query^T (bf16; query's RoPE halves interleaved)."""
    width = writer.shape[1]
    heads = width // 64
    c = query_bf16.shape[0]
    packed_query = query_bf16.to(torch.bfloat16).view(heads, 2, c // heads // 2, -1).transpose(1, 2).reshape(c, -1).contiguous()
    table = torch.mm(writer, packed_query.T)
    projected = torch.mm(frame.to(torch.bfloat16), packed_query.T)
    return table, projected


@triton.jit
def _gather_selected_q_kernel(Blocks5, YStack5, QWin5, SqWin5, TakeAll, OutX, OutY, OutQ, OutRef,
                              T_CTX: tl.constexpr):
    """Per selected position and head: block 5's input, its clean attention output, the forward's unit (rotated,
    normed) bf16 query, and the replay's reference query, that unit query times the forward's pre-norm RMS."""
    m = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    d = tl.arange(0, 64)
    idx = tl.load(TakeAll + m).to(tl.int64)
    x = tl.load(Blocks5 + idx * 512 + h * 64 + d)
    tl.store(OutX + m * 512 + h * 64 + d, x)
    y5 = tl.load(YStack5 + idx * 512 + h * 64 + d)
    tl.store(OutY + (m * 8 + h) * 64 + d, y5)
    ctx = idx // T_CTX
    tok = idx % T_CTX
    qh_off = (ctx * 8 + h) * T_CTX + tok
    q_bf = tl.load(QWin5 + qh_off * 64 + d)
    tl.store(OutQ + (m * 8 + h) * 64 + d, q_bf)
    sq = tl.load(SqWin5 + qh_off)
    rms = tl.sqrt(sq * (1.0 / 64.0) + 1.1920928955078125e-7)
    tl.store(OutRef + (m * 8 + h) * 64 + d, q_bf.to(tl.float32) * rms)


def prepare_selected(raw_own, inside_rows, take_all, pos_all, count, product, frame, context_length,
                            precomputed_table):
    """Block 5's replay inputs for both rows' selected positions (take_all: their indices in the flattened batch)."""
    inputs, wq, keys, values, wp, cos, sin, windows, q_win5, sq_win5, t_ctx, y_stack5 = raw_own
    site = 5
    rows, k_sel = inside_rows.shape
    heads = keys[site].shape[1]
    n_sel = rows * k_sel
    dev = take_all.device
    x = torch.empty((n_sel, 512), device=dev, dtype=torch.float32)
    q = torch.empty((rows, k_sel, heads, 64), device=dev, dtype=torch.bfloat16)
    y_clean = torch.empty_like(q)
    reference = torch.empty((n_sel, heads, 64), device=dev, dtype=torch.float32)
    _gather_selected_q_kernel[(n_sel, heads)](
        inputs[site], y_stack5, q_win5, sq_win5, take_all, x, y_clean, q, reference, T_CTX=t_ctx, num_warps=2)
    prob, ix, mean_value, mean_key, maxima, sums = bin_attention.selected_moments(
        q, y_clean, keys[site], values[site], inside_rows, windows[site], count, context_length)
    shifted, payload = bin_attention.selected_tables(
        values[site], mean_value, ix, wp[site], keys[site], q, maxima, sums, prob, mean_key,
        precomputed_table=precomputed_table)
    def layer_list(item):
        entries = [None] * len(inputs)
        entries[site] = item
        return entries
    return (pos_all, layer_list(x), layer_list(shifted), layer_list(payload),
            layer_list(prob), (cos, sin), (product, frame, reference))
