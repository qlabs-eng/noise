"""The Identity value tables' credits in token-id order: every update's plan and each step's operands. The plan's
sorted positions also order the embedding's gradient (id_kernels.wte_csr_to_bf16)."""
import torch


VOCAB = 4096
N = 2048
WIDTH = 512


def make_plan(rows):
    # Per update: each position's slot among its row's tokens sorted by id, each id's run start, and sorted positions.
    count, n_tok = rows.shape
    words, positions = rows.int().contiguous().sort(dim=1, stable=True)
    inverse = torch.empty_like(words)
    order = torch.arange(n_tok, device=rows.device, dtype=torch.int32).expand(count, -1)
    inverse.scatter_(1, positions, order)
    keys = torch.arange(VOCAB + 1, dtype=torch.int32, device=rows.device).expand(count, -1).contiguous()
    starts = torch.searchsorted(words, keys, out_int32=True)
    return inverse, starts, positions.to(torch.int32)


def allocate(model):
    max_n = 2 * N if hasattr(model, 'wide_rows') else N
    model.lexical_sums_full = model.flat_grad[model.owner_ve_start:][:max_n * 4 * WIDTH].view(max_n, 4, WIDTH)
    model.lexical_sums = model.lexical_sums_full[:N]
    model.lexical_plan = make_plan(model.rows[:, model.rank, :N])
    if hasattr(model, 'wide_rows'):
        wide_tok = model.wide_rows[:, 2 * model.rank:2 * model.rank + 2, :N].reshape(-1, 2 * N)
        model.wide_lexical_plan = make_plan(wide_tok)


def bind_training_plan_wide(model):
    if hasattr(model, 'wide_rows'):
        wide_tok = model.wide_rows[:, 2 * model.rank:2 * model.rank + 2, :N].reshape(-1, 2 * N)
        for target, source in zip(model.wide_lexical_plan, make_plan(wide_tok)):
            target.copy_(source)


def prepare(model, gates, at, wide=False):
    """at: the update's index, (1,) int64."""
    plan = model.wide_lexical_plan if wide else model.lexical_plan
    sums = model.lexical_sums_full if wide else model.lexical_sums
    position, boundaries, wte_positions = (p.index_select(0, at)[0] for p in plan)
    return (torch.stack(gates), position, sums), boundaries, wte_positions
