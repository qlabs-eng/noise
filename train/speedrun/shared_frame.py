"""Root 4's probe frames, from the weights and seeded Gaussian draws: each rank's estimate of the leading subspace of
a weight Gram and, at each rebuild, 9 or 13 independent blocks of 32 Gaussian vectors projected out of it and
orthonormalised. An update's frame is the leading directions and one block, (rank + world * t) mod the block count
at the stage's update t, at squared norm about 512 (bf16) with one sign per direction."""
import math
import torch


def _orthonormal_rows(rows):
    """Cholesky QR for a matrix or a batch of matrices, with the basis vectors in rows."""
    chol, _ = torch.linalg.cholesky_ex(rows @ rows.mT)
    return torch.linalg.solve_triangular(chol, rows, upper=False)


def _weight_gram(bf16_weights: dict) -> torch.Tensor:
    """The frame's 512 x 512 Gram of blocks 4 and 5's MLP weights and block 5's c_q, trace-normalised."""
    w4 = bf16_weights['transformer.h.4.mlp.c_fc'].float()
    o4 = bf16_weights['transformer.h.4.mlp.c_proj'].float().square().sum(0)
    w5 = bf16_weights['transformer.h.5.mlp.c_fc'].float()
    o5 = bf16_weights['transformer.h.5.mlp.c_proj'].float().square().sum(0)
    wq5 = bf16_weights['transformer.h.5.attn.c_q']
    w4s = (w4 * o4.sqrt().unsqueeze(1)).to(torch.bfloat16)
    w5s = (w5 * o5.sqrt().unsqueeze(1)).to(torch.bfloat16)
    c_mlp = torch.mm(w4s.T, w4s, out_dtype=torch.float32) + 0.35 * torch.mm(w5s.T, w5s, out_dtype=torch.float32)
    c_q = torch.mm(wq5.T, wq5, out_dtype=torch.float32)
    c_tot = c_mlp / c_mlp.diagonal().sum().clamp_min(1e-12) + 0.5 * c_q / c_q.diagonal().sum().clamp_min(1e-12)
    return c_tot / c_tot.diagonal().sum().clamp_min(1e-12)


class SharedRoot4Frame:
    """The current and staged frame blocks for one stage of Root 4."""

    def __init__(self, p: int, p_top: int, device: torch.device, seed: int, rank: int, world: int):
        self.p = p
        self.p_top = p_top
        self._width = p - p_top
        self._count, remainder = divmod(512 - p_top, self._width)
        assert not remainder
        self._first = rank % self._count
        self._stride = world
        self._cursor = torch.tensor([self._first], device=device, dtype=torch.int64)
        self._rng = torch.Generator(device=device).manual_seed(seed + 7919 + 104729 * rank)
        normal = torch.randn((p_top, p_top), device=device, dtype=torch.float64, generator=self._rng)
        self._mix, _ = torch.linalg.qr(normal)
        eye = torch.eye(512, device=device, dtype=torch.float64)
        self._top = eye[:p_top].clone()
        self._next_top = torch.empty_like(self._top)
        self._gram = torch.zeros_like(eye)
        self._blocks = torch.empty((self._count, p, 512), device=device, dtype=torch.bfloat16)
        self._blocks[:, :p_top] = (self._mix @ self._top) * math.sqrt(512)
        self._blocks[:, p_top:] = eye[p_top:].view(self._count, self._width, 512) * math.sqrt(512)
        self._next_blocks = torch.empty_like(self._blocks)
        self._picked = torch.empty_like(self._blocks[:1])
        self._frame = torch.empty_like(self._blocks[0])

    def reset_cursor(self):
        self._cursor.fill_(self._first)

    def sample_frame_in_graph(self, signs):
        """Select one block and sign every probe row."""
        torch.index_select(self._blocks, 0, self._cursor, out=self._picked)
        self._cursor.add_(self._stride).remainder_(self._count)
        torch.mul(self._picked[0], signs[:, None].to(torch.bfloat16), out=self._frame)
        return self._frame

    def prepare_gram(self, bf16_weights):
        """Snapshot the squared weight Gram with the ridge equal to 0.05 of its mean eigenvalue."""
        gram = _weight_gram(bf16_weights)
        square = gram @ gram
        square.div_(square.diagonal().sum().clamp_min(1e-12))
        square.diagonal().add_(0.05 / 512)
        self._gram.copy_(square)

    def compute_staged_from_gram(self, fresh_q0):
        top = self._top
        if fresh_q0:
            top = torch.randn(top.shape, dtype=top.dtype, device=top.device, generator=self._rng)
        for _ in range(4):
            top = _orthonormal_rows(top @ self._gram)
        blocks = torch.randn((self._count, self._width, 512), dtype=top.dtype, device=top.device, generator=self._rng)
        blocks = _orthonormal_rows(blocks - (blocks @ top.T) @ top)
        self._next_top.copy_(top)
        self._next_blocks[:, :self.p_top] = (self._mix @ top) * math.sqrt(512)
        self._next_blocks[:, self.p_top:] = blocks * math.sqrt(512)

    def commit_staged(self):
        self._top.copy_(self._next_top)
        self._blocks.copy_(self._next_blocks)

    def init_from_weights(self, bf16_weights):
        self.reset_cursor()
        self.prepare_gram(bf16_weights)
        self.compute_staged_from_gram(fresh_q0=True)
        self.commit_staged()

    def warmup_cublas(self, stream):
        """Run the refresh on an identity Gram, then restore the generator and clear every buffer written."""
        rng = self._rng.get_state()
        with torch.cuda.stream(stream):
            self._gram.copy_(torch.eye(512, device=self._gram.device, dtype=self._gram.dtype))
            self.compute_staged_from_gram(fresh_q0=True)
            self._gram.zero_()
            self._next_top.zero_()
            self._next_blocks.zero_()
        self._rng.set_state(rng)
