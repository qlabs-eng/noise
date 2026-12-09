"""Rotate 64 pairwise leading Root 4 directions by a shifted Gram iteration within their own span.
The iteration starts from the leading directions of 64 disjoint planes and uses fp64 Cholesky QR."""
import math
import torch


def _orthonormal_rows(rows):
    """Cholesky QR for a matrix or a batch of matrices, with the basis vectors in rows."""
    chol, _ = torch.linalg.cholesky_ex(rows @ rows.mT, check_errors=False)
    return torch.linalg.solve_triangular(chol, rows, upper=False)


class SharedRoot4Frame:
    """The current and staged leading frames for one stage of Root 4."""

    p = 128

    def __init__(self, device: torch.device, seed: int, rank: int):
        self._rng = torch.Generator(device=device).manual_seed(seed + 7919 + 104729 * rank)
        normal = torch.randn((self.p, self.p), device=device, dtype=torch.float64, generator=self._rng)
        self._mix, _ = torch.linalg.qr(torch.stack((normal[:64, :64], normal[64:, 64:])))
        eye = torch.eye(480, device=device, dtype=torch.float64)
        self._top = eye[:self.p].clone()
        self._fresh_top = torch.empty_like(self._top)
        self._next_top = torch.empty_like(self._top)
        self._gram = torch.zeros_like(eye)
        self._frame = self._mixed_frame(self._top).to(torch.bfloat16)
        self._next_frame = torch.empty_like(self._frame)
        self._signed = torch.empty_like(self._frame)
        self._gram_graph = None
        self._warm_graph = None
        self._fresh_graph = None

    def _mixed_frame(self, top):
        planes = self._mix @ top.view(2, 64, 480)
        upper, lower = planes
        image_hi, image_lo = (planes.reshape(128, 480) @ self._gram).reshape_as(planes)
        cross = (image_hi * lower).sum(1, keepdim=True)
        gap = (image_hi * upper - image_lo * lower).sum(1, keepdim=True)
        angle = 0.5 * torch.atan2(2 * cross, gap)
        c, s = angle.cos(), angle.sin()
        leading = c * upper + s * lower
        image = c * image_hi + s * image_lo
        directions = _orthonormal_rows(((image @ leading.T) @ leading) + leading / 480)
        return torch.nn.functional.pad(directions, (32, 0)) * math.sqrt(512)

    def sample_frame_in_graph(self, signs):
        """Sign the 64 mixed pair directions."""
        torch.mul(self._frame, signs[:64, None].to(torch.bfloat16), out=self._signed)
        return self._signed

    def prepare_gram(self, bf16_weights):
        """Filter the reader–query Gram in adjacent writer channel pairs, then square, trace-normalize and ridge it."""
        reader = bf16_weights['transformer.h.4.mlp.c_fc']
        query = bf16_weights['transformer.h.5.attn.c_q']
        reader_gram = torch.mm(reader.T, reader, out_dtype=torch.float32)
        query_gram = torch.mm(query.T, query, out_dtype=torch.float32)
        gram = reader_gram / reader_gram.trace().clamp_min(1e-12) + 0.5 * query_gram / query_gram.trace().clamp_min(1e-12)
        gram = gram[32:, 32:]
        writer = bf16_weights['transformer.h.0.mlp.c_proj'][32:, :16].float().reshape(240, 2, 16)
        strongest = writer.square().sum(1).argmax(1)
        axis = writer.gather(2, strongest[:, None, None].expand(-1, 2, 1)).squeeze(2)
        axis = torch.nn.functional.normalize(axis, dim=1)
        direction = axis[:, :, None]
        for _ in range(2):
            rows = gram.reshape(240, 2, 480)
            gram = (rows + direction * (rows * direction).sum(1, keepdim=True)).reshape(480, 480).T
        square = gram @ gram
        square.div_(square.diagonal().sum().clamp_min(1e-12))
        square.diagonal().add_(0.05 / 480)
        self._gram.copy_(square)

    def _solve_from_top(self, top):
        for _ in range(4):
            top = _orthonormal_rows(top @ self._gram)
        self._next_top.copy_(top)
        self._next_frame.copy_(self._mixed_frame(top))

    def run_gram(self, bf16_weights):
        if self._gram_graph is not None:
            self._gram_graph.replay()
        else:
            self.prepare_gram(bf16_weights)

    def run_solve(self, fresh_q0):
        if fresh_q0:
            torch.randn(self._top.shape, dtype=self._top.dtype, device=self._top.device,
                        generator=self._rng, out=self._fresh_top)
            if self._fresh_graph is not None:
                self._fresh_graph.replay()
            else:
                self._solve_from_top(self._fresh_top)
        else:
            if self._warm_graph is not None:
                self._warm_graph.replay()
            else:
                self._solve_from_top(self._top)

    def commit_staged(self):
        self._top.copy_(self._next_top)
        self._frame.copy_(self._next_frame)

    def init_from_weights(self, bf16_weights):
        self.run_gram(bf16_weights)
        self.run_solve(fresh_q0=True)
        self.commit_staged()

    def capture_graphs(self, bf16_weights, stream, pool=None):
        """Capture and pre-replay prepare_gram and warm/fresh solves into CUDA graphs on stream, restoring all state."""
        rng = self._rng.get_state()
        top0 = self._top.clone()
        frame0 = self._frame.clone()
        eye = torch.eye(480, device=self._gram.device, dtype=self._gram.dtype)
        cur = torch.cuda.current_stream()
        stream.wait_stream(cur)
        with torch.cuda.stream(stream):
            for _ in range(3):
                self.prepare_gram(bf16_weights)
        cur.wait_stream(stream)
        torch.cuda.synchronize()
        self._gram_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._gram_graph, pool=pool, stream=stream):
            self.prepare_gram(bf16_weights)
        if pool is None:
            pool = self._gram_graph.pool()
        with torch.cuda.stream(stream):
            self._gram_graph.replay()
        torch.cuda.synchronize()
        self._gram.copy_(eye)
        self._fresh_top.copy_(self._top)
        torch.cuda.synchronize()
        try:
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self._solve_from_top(self._top)
                    self._solve_from_top(self._fresh_top)
            cur.wait_stream(stream)
            torch.cuda.synchronize()
            wg = torch.cuda.CUDAGraph()
            with torch.cuda.graph(wg, pool=pool, stream=stream):
                self._solve_from_top(self._top)
            fg = torch.cuda.CUDAGraph()
            with torch.cuda.graph(fg, pool=pool, stream=stream):
                self._solve_from_top(self._fresh_top)
            with torch.cuda.stream(stream):
                wg.replay()
                fg.replay()
            self._warm_graph = wg
            self._fresh_graph = fg
        except RuntimeError:
            self._warm_graph = None
            self._fresh_graph = None
        torch.cuda.synchronize()
        self._top.copy_(top0)
        self._frame.copy_(frame0)
        self._gram.zero_()
        self._next_top.zero_()
        self._next_frame.zero_()
        self._fresh_top.zero_()
        self._rng.set_state(rng)
        torch.cuda.synchronize()
        return pool
