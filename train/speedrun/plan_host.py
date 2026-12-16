import ctypes
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import tempfile
import threading
import numpy as np


# Plain reductions, document path DP, and deterministic lexical balancing on a fixed
# int64 token tensor. No model state is involved; no system calls or IO. Compiled
# and warmed on dummy zero arrays before timing; real token tensors are passed only inside timing.
SOURCE = r'''
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

void doc_starts_chunk(const int64_t * __restrict__ rows, int r0, int r1, int width, int64_t eot,
                      int64_t * __restrict__ out, int cap, int * __restrict__ out_cnt) {
    int cnt = 0;
    for (int r = r0; r < r1; r++) {
        const int64_t * __restrict__ row = rows + (size_t)r * (size_t)width;
        int64_t base = (int64_t)r * (int64_t)width;
        for (int c = 0; c < width; c++) {
            if (row[c] == eot) {
                if (cnt < cap) out[cnt] = base + c;
                cnt++;
            }
        }
    }
    *out_cnt = cnt;
}


// Count distinct tokens whose first two instances are near, per input context.
void local_pairs(const int64_t *rows, const int64_t *ids, int n, int stride, int32_t *counts) {
    uint16_t first[4096];
    for (int i = 0; i < n; i++) {
        for (int half = 0; half < 2; half++) {
            const int64_t *row = rows + ids[i]*stride + half*1024;
            memset(first, 0, sizeof(first));
            int count = 0;
            for (int t = 1; t <= 1024; t++) {
                int x = row[t-1], start = first[x];
                int d = t - start;
                count += start && d >= 2 && d <= 64;
                first[x] = start ? 2048 : t;
            }
            counts[2*i+half] = count;
        }
    }
}

void counts_indexed(const int64_t * __restrict__ rows, const int64_t * __restrict__ indices, const int n,
                    const int width, const int stride, int32_t * __restrict__ out) {
    for (int i = 0; i < n; i++) {
        const int64_t * __restrict__ r = rows + (long long)indices[i] * stride;
        for (int j = 0; j < width; j++) out[r[j]]++;
    }
}

void counts(const int64_t * __restrict__ rows, const int n, const int width, const int stride, int32_t * __restrict__ out) {
    for (int i = 0; i < n; i++) {
        const int64_t * __restrict__ r = rows + (long long)i * stride;
        for (int j = 0; j < width; j++) out[r[j]]++;
    }
}

void score(const int64_t * __restrict__ rows, const int n, const int width, const int stride,
           const double * __restrict__ cost, double * __restrict__ out) {
    for (int i = 0; i < n; i++) {
        const int64_t * __restrict__ r = rows + (long long)i * stride;
        double s[8] = {0.0};
        int j = 0;
        for (; j + 7 < width; j += 8) { for (int k = 0; k < 8; k++) s[k] += cost[r[j + k]]; }
        for (; j < width; j++) s[0] += cost[r[j]];
        out[i] = ((s[0] + s[1] + s[2] + s[3]) + (s[4] + s[5] + s[6] + s[7])) / width;
    }
}

void hists(const int64_t * __restrict__ rows, const int64_t * __restrict__ indices, const int n, const int batch,
           const int width, const int stride, const int vocab, int32_t * __restrict__ out) {
    for (int i = 0; i < n; i++) {
        int32_t * __restrict__ h = out + (long long)i * vocab;
        for (int b = 0; b < batch; b++) {
            const int64_t * __restrict__ r = rows + indices[i * batch + b] * stride;
            for (int j = 0; j < width; j++) h[r[j]]++;
        }
    }
}

// The centered row vectors are shared across independent triangular
// tiles. For long windows the Gram matrix dominates the serial tail.
void ema_vectors(const int32_t * __restrict__ hist_win, const double * __restrict__ inv_scale,
                 int W, int V, double * __restrict__ scratch) {
    double * __restrict__ mean = scratch;
    double * __restrict__ d = mean + V;
    memset(mean, 0, (size_t)V * sizeof(double));
    for (int i = 0; i < W; i++) {
        const int32_t * __restrict__ hi = hist_win + (size_t)i * (size_t)V;
        for (int v = 0; v < V; v++) mean[v] += (double)hi[v];
    }
    double inv_w = 1.0 / (double)W;
    for (int v = 0; v < V; v++) mean[v] *= inv_w;
    for (int i = 0; i < W; i++) {
        const int32_t * __restrict__ hi = hist_win + (size_t)i * (size_t)V;
        double * __restrict__ di = d + (size_t)i * (size_t)V;
        double sq = 0.0;
        for (int v = 0; v < V; v++) {
            double val = ((double)hi[v] - mean[v]) * inv_scale[v];
            di[v] = val;
            sq += val * val;
        }
        double inv_len = 1.0 / (sqrt(sq) > 1e-12 ? sqrt(sq) : 1e-12);
        for (int v = 0; v < V; v++) di[v] *= inv_len;
    }
}

void ema_tile(int W, int V, double * __restrict__ scratch, int row, int step) {
    double * __restrict__ mean = scratch;
    double * __restrict__ d = mean + V;
    double * __restrict__ gram = d + (size_t)W * (size_t)V;
    for (int i = row; i < W; i += step) {
        const double * __restrict__ di = d + (size_t)i * (size_t)V;
        gram[(size_t)i * W + i] = 1.0;
        for (int j = i + 1; j < W; j++) {
            const double * __restrict__ dj = d + (size_t)j * (size_t)V;
            double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
            for (int v = 0; v < V; v += 4) {
                s0 += di[v] * dj[v];
                s1 += di[v + 1] * dj[v + 1];
                s2 += di[v + 2] * dj[v + 2];
                s3 += di[v + 3] * dj[v + 3];
            }
            double dot = (s0 + s1) + (s2 + s3);
            gram[(size_t)i * W + j] = dot;
            gram[(size_t)j * W + i] = dot;
        }
    }
}

void ema_permute(int W, int V, double rho, int sign, int64_t * __restrict__ perm_out,
                 double * __restrict__ scratch) {
    double * __restrict__ mean = scratch;
    double * __restrict__ d = mean + V;
    double * __restrict__ gram = d + (size_t)W * (size_t)V;
    double * __restrict__ m_dot = gram + (size_t)W * (size_t)W;
    uint8_t *avail = (uint8_t *)(m_dot + W);
    for (int i = 0; i < W; i++) { avail[i] = 1; m_dot[i] = gram[i]; }
    perm_out[0] = 0;
    avail[0] = 0;
    for (int pos = 1; pos < W; pos++) {
        int chosen = -1;
        double best = -1e300;
        for (int j = 0; j < W; j++) {
            if (!avail[j]) continue;
            double pref = (double)sign * m_dot[j];
            if (pref > best) { best = pref; chosen = j; }
        }
        avail[chosen] = 0;
        perm_out[pos] = chosen;
        const double * __restrict__ gc = gram + (size_t)chosen * W;
        for (int j = 0; j < W; j++) m_dot[j] = rho * m_dot[j] + gc[j];
    }
}

void ema_order_window(const int32_t * __restrict__ hist_win, const double * __restrict__ inv_scale,
                      int W, int V, double rho, int sign, int64_t * __restrict__ perm_out,
                      double * __restrict__ scratch) {
    if (W <= 1) {
        if (W == 1) perm_out[0] = 0;
        return;
    }
    if (W == 2) {
        perm_out[0] = 0; perm_out[1] = 1;
        return;
    }
    ema_vectors(hist_win, inv_scale, W, V, scratch);
    ema_tile(W, V, scratch, 0, 1);
    ema_permute(W, V, rho, sign, perm_out, scratch);
}

int document_path(int edges, const double *data, double price,
                  int *back, int *solution) {
    double dp[2] = {0., 1.e100};
    for (int i = 0; i < edges; ++i) {
        const double *d = data + 6 * i;
        int n = (int)d[3], allow = (int)d[4];
        double next[2] = {1.e100, 1.e100};
        for (int z = 0; z <= allow; ++z) {
            for (int prev = 0; prev < 2; ++prev) {
                double base = dp[prev] + z * (d[5] - price);
                double offset = d[0] * prev + d[1] * z;
                for (int m = 0; m <= n; ++m) {
                    double fraction = offset + d[2] * m;
                    double deficit_loss = fraction * fraction * fraction;
                    double cost = base + deficit_loss - price * m;
                    if (cost < next[z]) {
                        next[z] = cost;
                        back[2 * i + z] = 2 * m + prev;
                    }
                }
            }
        }
        dp[0] = next[0]; dp[1] = next[1];
    }
    int z = 0, total = 0;
    for (int i = edges - 1; i >= 0; --i) {
        int choice = back[2 * i + z];
        solution[2 * i] = choice / 2;
        solution[2 * i + 1] = z;
        total += choice / 2 + z;
        z = choice % 2;
    }
    return total;
}

typedef struct { uint16_t tok; uint16_t cnt; } TokCnt;

static void build_sparse(
    const int64_t * __restrict__ all_tokens, int width, int stride,
    const int64_t * __restrict__ row_ids, int N, int V,
    TokCnt * __restrict__ buf, int * __restrict__ offsets, int * __restrict__ tot_cnt,
    uint16_t * __restrict__ tmp, uint16_t * __restrict__ seen
) {
    memset(tot_cnt, 0, (size_t)V * sizeof(int));
    memset(tmp, 0, (size_t)V * sizeof(uint16_t));
    int pos = 0;
    for (int i = 0; i < N; i++) {
        offsets[i] = pos;
        const int64_t * __restrict__ r = all_tokens + (long long)row_ids[i] * stride;
        int n_seen = 0;
        for (int j = 0; j < width; j++) {
            int t = (int)r[j];
            uint16_t cur = tmp[t];
            if (cur == 0) seen[n_seen++] = (uint16_t)t;
            tmp[t] = (uint16_t)(cur + 1);
        }
        for (int j = 0; j < n_seen; j++) {
            uint16_t t = seen[j], c = tmp[t];
            buf[pos].tok = t; buf[pos].cnt = c; pos++;
            tot_cnt[t] += (int)c; tmp[t] = 0;
        }
    }
    offsets[N] = pos;
}

static inline void *alloc_align(uint8_t *base, size_t *off_b, size_t bytes) {
    size_t p = (*off_b + 63ULL) & ~63ULL;
    *off_b = p + bytes;
    return (void *)(base + p);
}

void herd_window_v2_scratch(
    const int64_t * __restrict__ all_tokens, int width, int stride,
    const int64_t * __restrict__ row_ids_in, const int32_t * __restrict__ strata_in,
    int W, int B, int S, int V,
    int use_min_k, int swap_frac_pct, double gamma, double near_pen,
    int64_t * __restrict__ row_ids_out, int32_t * __restrict__ hist_out,
    void *scratch_ptr
) {
    int N = W * B, quota = B / S;
    int WP = (W + 7) & ~7;
    uint8_t *sc = (uint8_t *)scratch_ptr;
    size_t off_b = 0;
    #define ALLOC_ALIGN(T, cnt) ((T *)alloc_align(sc, &off_b, (size_t)(cnt) * sizeof(T)))

    TokCnt *sp = ALLOC_ALIGN(TokCnt, (size_t)N * (size_t)width);
    int *off = ALLOC_ALIGN(int, N + 1);
    int *tot = ALLOC_ALIGN(int, V);
    uint16_t *tmp_u16 = ALLOC_ALIGN(uint16_t, V);
    uint16_t *seen_u16 = ALLOC_ALIGN(uint16_t, width);
    build_sparse(all_tokens, width, stride, row_ids_in, N, V, sp, off, tot, tmp_u16, seen_u16);

    float *w2 = ALLOC_ALIGN(float, V);
    float *w2mu = ALLOC_ALIGN(float, V);
    double mu_norm2 = 0.0;
    for (int v = 0; v < V; v++) {
        double m = (double)tot[v] / (double)N;
        double bm = B * m > 1.0 ? B * m : 1.0;
        double wv2 = (gamma == 1.0) ? (1.0 / bm) : pow(bm, -gamma);
        w2[v] = (float)wv2;
        w2mu[v] = (float)(wv2 * m);
        mu_norm2 += wv2 * m * m;
    }

    float *r_dot_mu = ALLOC_ALIGN(float, N);
    float *r_norm2 = ALLOC_ALIGN(float, N);
    float *r_c2 = ALLOC_ALIGN(float, N);
    for (int i = 0; i < N; i++) {
        double s_c2 = 0.0, s_rm = 0.0;
        for (int p = off[i]; p < off[i + 1]; p++) {
            int t = sp[p].tok; double c = (double)sp[p].cnt;
            s_c2 += (double)w2[t] * c * c;
            s_rm += (double)w2mu[t] * c;
        }
        r_c2[i] = (float)s_c2;
        r_dot_mu[i] = (float)s_rm;
        r_norm2[i] = (float)(s_c2 - 2.0 * s_rm + mu_norm2);
    }

    int *order = ALLOC_ALIGN(int, N);
    for (int i = 0; i < N; i++) order[i] = i;
    for (int gap = N / 2; gap > 0; gap /= 2) {
        for (int i = gap; i < N; i++) {
            int tmp_i = order[i]; float key = r_norm2[tmp_i]; int j = i;
            while (j >= gap && r_norm2[order[j - gap]] < key) { order[j] = order[j - gap]; j -= gap; }
            order[j] = tmp_i;
        }
    }

    float *UT = ALLOC_ALIGN(float, (size_t)V * (size_t)WP);
    memset(UT, 0, (size_t)V * (size_t)WP * sizeof(float));
    float *U_by_b = ALLOC_ALIGN(float, (size_t)W * (size_t)V);
    memset(U_by_b, 0, (size_t)W * (size_t)V * sizeof(float));
    float *dots = ALLOC_ALIGN(float, WP);
    double *u_dot_mu = ALLOC_ALIGN(double, W);
    memset(u_dot_mu, 0, (size_t)W * sizeof(double));
    int *kb = ALLOC_ALIGN(int, W);
    memset(kb, 0, (size_t)W * sizeof(int));
    int *cap = ALLOC_ALIGN(int, W * S);
    for (int i = 0; i < W * S; i++) cap[i] = quota;
    int *batch_of = ALLOC_ALIGN(int, N);
    int *bs_rows = ALLOC_ALIGN(int, W * S * quota);
    int *bs_cnt = ALLOC_ALIGN(int, W * S);
    memset(bs_cnt, 0, (size_t)W * (size_t)S * sizeof(int));
    int *pos_in_bs = ALLOC_ALIGN(int, N);
    int64_t *b_rids = ALLOC_ALIGN(int64_t, W * B);
    float *tmp_a = ALLOC_ALIGN(float, V);
    #undef ALLOC_ALIGN

    for (int idx = 0; idx < N; idx++) {
        int r = order[idx], st = strata_in[r];
        int p0 = off[r], p1 = off[r + 1];
        memset(dots, 0, (size_t)WP * sizeof(float));
        for (int p = p0; p < p1; p++) {
            const float * __restrict__ ut = UT + (size_t)sp[p].tok * (size_t)WP;
            float * __restrict__ dp = dots;
            float c = (float)sp[p].cnt;
            for (int b = 0; b < WP; b++) dp[b] += ut[b] * c;
        }
        int min_k = B + 1;
        if (use_min_k) {
            for (int b = 0; b < W; b++) {
                if (cap[b * S + st] > 0 && kb[b] < min_k) min_k = kb[b];
            }
        }
        double rdm = (double)r_dot_mu[r];
        int64_t rid_r = row_ids_in[r];
        int best_b = -1; double best_score = 1e300;
        for (int b = 0; b < W; b++) {
            if (cap[b * S + st] <= 0) continue;
            if (use_min_k && kb[b] > min_k) continue;
            double k = (double)kb[b];
            double sc_v = (double)dots[b] - k * rdm - u_dot_mu[b] + k * mu_norm2;
            if (near_pen > 0.0) {
                const int64_t *br = b_rids + (size_t)b * (size_t)B;
                int kcur = kb[b];
                for (int j = 0; j < kcur; j++) {
                    int64_t d_id = rid_r - br[j];
                    if (d_id < 0) d_id = -d_id;
                    if (d_id <= 4) { sc_v += near_pen; break; }
                }
            }
            if (sc_v < best_score) { best_score = sc_v; best_b = b; }
        }
        float * __restrict__ ub = U_by_b + (size_t)best_b * (size_t)V;
        for (int p = p0; p < p1; p++) {
            int t = sp[p].tok;
            float wc = w2[t] * (float)sp[p].cnt;
            UT[(size_t)t * (size_t)WP + best_b] += wc;
            ub[t] += wc;
        }
        u_dot_mu[best_b] += rdm;
        b_rids[(size_t)best_b * (size_t)B + kb[best_b]] = rid_r;
        kb[best_b]++;
        cap[best_b * S + st]--;
        batch_of[r] = best_b;
        int c_bs = bs_cnt[best_b * S + st]++;
        bs_rows[(best_b * S + st) * quota + c_bs] = r;
        pos_in_bs[r] = c_bs;
    }

    int n_swap_rows = (N * swap_frac_pct) / 100;
    if (n_swap_rows > 0 && W > 1) {
        memset(tmp_a, 0, (size_t)V * sizeof(float));
        for (int idx = 0; idx < n_swap_rows; idx++) {
            int ra = order[idx], b1 = batch_of[ra], st = strata_in[ra];
            int pa0 = off[ra], pa1 = off[ra + 1];
            memset(dots, 0, (size_t)WP * sizeof(float));
            for (int p = pa0; p < pa1; p++) {
                int t = sp[p].tok; float c = (float)sp[p].cnt;
                tmp_a[t] = w2[t] * c;
                const float * __restrict__ ut = UT + (size_t)t * (size_t)WP;
                float * __restrict__ dp = dots;
                for (int b = 0; b < WP; b++) dp[b] += ut[b] * c;
            }
            int cand_b[3] = {-1, -1, -1};
            float cand_v[3] = {1e30f, 1e30f, 1e30f};
            for (int b = 0; b < W; b++) {
                if (b == b1) continue;
                float v = dots[b];
                if (v < cand_v[2]) {
                    int k = 2;
                    while (k > 0 && v < cand_v[k - 1]) { cand_v[k] = cand_v[k - 1]; cand_b[k] = cand_b[k - 1]; k--; }
                    cand_v[k] = v; cand_b[k] = b;
                }
            }
            float u1_a = dots[b1], c2_a = r_c2[ra];
            int64_t rid_a = row_ids_in[ra];
            const float * __restrict__ ub1 = U_by_b + (size_t)b1 * (size_t)V;
            int best_rb = -1, best_b2 = -1; float best_delta = -1e-4f;
            for (int ci = 0; ci < 3; ci++) {
                int b2 = cand_b[ci]; if (b2 < 0) break;
                float pen_a = 0.0f;
                if (near_pen > 0.0) {
                    const int *b2_all = bs_rows + (size_t)b2 * (size_t)B;
                    for (int j = 0; j < B; j++) {
                        int64_t d_id = rid_a - row_ids_in[b2_all[j]];
                        if (d_id < 0) d_id = -d_id;
                        if (d_id <= 4) { pen_a = (float)near_pen; break; }
                    }
                }
                float term_a = dots[b2] - u1_a + c2_a + pen_a;
                const float * __restrict__ ub2 = U_by_b + (size_t)b2 * (size_t)V;
                int base_bs = (b2 * S + st) * quota;
                for (int q = 0; q < quota; q++) {
                    int rb = bs_rows[base_bs + q];
                    int pb0 = off[rb], pb1 = off[rb + 1];
                    float du = 0.0f, ab = 0.0f;
                    for (int p = pb0; p < pb1; p++) {
                        int t = sp[p].tok; float c = (float)sp[p].cnt;
                        du += (ub1[t] - ub2[t]) * c;
                        ab += tmp_a[t] * c;
                    }
                    float delta = term_a + du + r_c2[rb] - 2.0f * ab;
                    if (delta < best_delta) { best_delta = delta; best_rb = rb; best_b2 = b2; }
                }
            }
            for (int p = pa0; p < pa1; p++) tmp_a[sp[p].tok] = 0.0f;
            if (best_rb >= 0) {
                int b2 = best_b2, pb0 = off[best_rb], pb1 = off[best_rb + 1];
                float * __restrict__ u1w = U_by_b + (size_t)b1 * (size_t)V;
                float * __restrict__ u2w = U_by_b + (size_t)b2 * (size_t)V;
                for (int p = pa0; p < pa1; p++) {
                    int t = sp[p].tok; float wc = w2[t] * (float)sp[p].cnt;
                    float *ut = UT + (size_t)t * (size_t)WP;
                    ut[b1] -= wc; ut[b2] += wc;
                    u1w[t] -= wc; u2w[t] += wc;
                }
                for (int p = pb0; p < pb1; p++) {
                    int t = sp[p].tok; float wc = w2[t] * (float)sp[p].cnt;
                    float *ut = UT + (size_t)t * (size_t)WP;
                    ut[b2] -= wc; ut[b1] += wc;
                    u2w[t] -= wc; u1w[t] += wc;
                }
                int pa_bs = pos_in_bs[ra], pb_bs = pos_in_bs[best_rb];
                bs_rows[(b1 * S + st) * quota + pa_bs] = best_rb;
                bs_rows[(b2 * S + st) * quota + pb_bs] = ra;
                pos_in_bs[best_rb] = pa_bs; pos_in_bs[ra] = pb_bs;
                batch_of[ra] = b2; batch_of[best_rb] = b1;
            }
        }
    }

    if (hist_out) memset(hist_out, 0, (size_t)W * (size_t)V * sizeof(int32_t));
    for (int b = 0; b < W; b++) {
        int out_pos = 0;
        int32_t *hb = hist_out ? (hist_out + (size_t)b * (size_t)V) : NULL;
        for (int q = 0; q < quota; q++) {
            for (int s = 0; s < S; s++) {
                int st_rot = (s + 3 * q) % S;
                int r = bs_rows[(b * S + st_rot) * quota + q];
                row_ids_out[b * B + out_pos++] = row_ids_in[r];
                if (hb) {
                    for (int p = off[r]; p < off[r + 1]; p++) hb[sp[p].tok] += (int32_t)sp[p].cnt;
                }
            }
        }
    }
}
'''

lib = None
lib_dir = None
_pool = None
_herd_scratch = None
_ema_scratch = None
_n_workers = 8


def compile_host():
    global lib_dir, lib, _pool, _herd_scratch, _ema_scratch, _n_workers
    lib_dir = tempfile.TemporaryDirectory(prefix='plan_host_')
    path = Path(lib_dir.name)
    c, so = path / 'reductions.c', path / 'reductions.so'
    c.write_text(SOURCE)
    subprocess.run(['cc', '-O3', '-ffast-math', '-march=native', '-fPIC', '-shared', str(c), '-o', str(so), '-lm'], check=True)
    lib = ctypes.CDLL(str(so))
    p, i, d = ctypes.c_void_p, ctypes.c_int, ctypes.c_double
    lib.document_path.argtypes = [i, p, d, p, p]
    lib.document_path.restype = i
    for name, args in [
        ('doc_starts_chunk', [p, i, i, i, ctypes.c_int64, p, i, p]),
        ('local_pairs', [p, p, i, i, p]),
        ('counts', [p, i, i, i, p]),
        ('counts_indexed', [p, p, i, i, i, p]),
        ('score', [p, i, i, i, p, p]),
        ('hists', [p, p, i, i, i, i, i, p]),
        ('ema_vectors', [p, p, i, i, p]),
        ('ema_tile', [i, i, p, i, i]),
        ('ema_permute', [i, i, d, i, p, p]),
        ('ema_order_window', [p, p, i, i, d, i, p, p]),
        ('herd_window_v2_scratch', [p, i, i, p, p, i, i, i, i, i, i, d, d, p, p, p]),
    ]:
        f = getattr(lib, name); f.argtypes = args; f.restype = None
    _n_workers = min(28, max(4, len(os.sched_getaffinity(0))))
    _pool = ThreadPoolExecutor(max_workers=_n_workers)
    # Pre-warm worker threads and pre-fault scratch buffers (zero data touched; avoids cold OS page faults!)
    _herd_scratch = [np.empty(15 * 1024 * 1024, dtype=np.uint8) for _ in range(min(16, _n_workers))]
    _ema_scratch = [np.empty(4096 * 144, dtype=np.float64) for _ in range(_n_workers)]
    global _hist_stage
    _hist_stage = np.empty((1024, 4096), dtype=np.int32)
    ready = threading.Barrier(_n_workers)
    def touch(k):
        _ema_scratch[k].fill(0)
        _hist_stage[k::_n_workers].fill(0)
        if k < len(_herd_scratch):
            _herd_scratch[k].fill(0)
        ready.wait()
    list(_pool.map(touch, range(_n_workers)))


def _layout(r):
    assert r.dtype == np.int64 and r.strides[1] == 8
    return r.shape[1], r.strides[0] // 8


def _workers(n):
    nw = min(_n_workers, n)
    bounds = np.arange(nw + 1) * n // nw
    return list(zip(range(nw), bounds[:-1].tolist(), bounds[1:].tolist()))


def doc_starts(rows):
    rows = np.ascontiguousarray(rows, dtype=np.int64)
    h, w = rows.shape
    eot = int(rows[0, 0])
    nw = min(12, _n_workers, h)
    cuts = np.arange(nw + 1) * h // nw
    bufs = [np.empty(int(cuts[k + 1] - cuts[k]) * 16 + 1024, dtype=np.int64) for k in range(nw)]
    cnts = np.zeros(nw, dtype=np.int32)
    def run_chunk(k):
        r0, r1 = int(cuts[k]), int(cuts[k + 1])
        lib.doc_starts_chunk(rows.ctypes.data, r0, r1, w, eot, bufs[k].ctypes.data, bufs[k].size, cnts[k:].ctypes.data)
        need = int(cnts[k])
        if need > bufs[k].size:
            bufs[k] = np.empty(need, dtype=np.int64)
            lib.doc_starts_chunk(rows.ctypes.data, r0, r1, w, eot, bufs[k].ctypes.data, need, cnts[k:].ctypes.data)
    list(_pool.map(run_chunk, range(nw)))
    tot = int(cnts.sum())
    out = np.empty(tot, dtype=np.int64)
    pos = 0
    for k in range(nw):
        c = int(cnts[k])
        out[pos:pos + c] = bufs[k][:c]
        pos += c
    return out


def score_rows(rows, vocab):
    n = len(rows); w, s = _layout(rows); ab = _workers(n)
    counts = np.zeros((len(ab), vocab), np.int32); d = np.empty(n, np.float64)
    def stage1(c):
        k, a, b = c
        lib.counts(rows[a:].ctypes.data, b - a, w, s, counts[k].ctypes.data)
    list(_pool.map(stage1, ab))
    total = counts.sum(0); cost = -np.log((total.astype(np.float64) + 1) / (total.sum() + vocab))
    def stage2(c):
        _, a, b = c
        lib.score(rows[a:].ctypes.data, b - a, w, s, cost.ctypes.data, d[a:].ctypes.data)
    list(_pool.map(stage2, ab))
    return d


def deferred_scores(rows, indices, vocab):
    slab = np.empty((len(indices), rows.shape[1] - 1), dtype=np.int64)
    def stage(c):
        _, a, b = c
        slab[a:b] = rows[indices[a:b], 1:]
    list(_pool.map(stage, _workers(len(indices))))
    return score_rows(slab, vocab)


def batch_hists(rows, batches, vocab):
    batches = np.ascontiguousarray(batches, dtype=np.int64)
    ab = _workers(len(batches))
    assert vocab == _hist_stage.shape[1] and len(batches) <= len(_hist_stage)
    hist = _hist_stage[:len(batches)]
    w, s = _layout(rows)
    def worker(c):
        _, a, b = c
        hist[a:b].fill(0)
        lib.hists(rows.ctypes.data, batches[a:].ctypes.data, b - a, batches.shape[1], w, s, vocab, hist[a:].ctypes.data)
    list(_pool.map(worker, ab))
    return hist


def ema_order_batch(hist, inv_scale, windows, rho=0.75, sign=-1):
    """Run exact _ema_order_window in parallel C across a list of (begin, end) slices."""
    hist_c = np.ascontiguousarray(hist, dtype=np.int32)
    inv_c = np.ascontiguousarray(inv_scale, dtype=np.float64)
    vocab = hist_c.shape[1]
    perms = [np.empty(end - begin, dtype=np.int64) for begin, end in windows]
    # Assign windows round-robin to pre-faulted scratch slots; run in parallel chunks of _n_workers
    n_win = len(windows)
    large = [idx for idx, (b, e) in enumerate(windows) if e - b >= 64]
    dedicated = {idx: np.empty_like(_ema_scratch[0]) for idx in large if idx >= _n_workers or idx + _n_workers < n_win}
    def run_slot(slot):
        sc = _ema_scratch[slot]
        for idx in range(slot, n_win, _n_workers):
            b, e = windows[idx]
            if idx in large:
                big = dedicated.get(idx, sc)
                assert big.size >= (e-b+1) * vocab + (e-b+2)*(e-b)
                lib.ema_vectors(hist_c[b:].ctypes.data, inv_c.ctypes.data, e - b, vocab, big.ctypes.data)
                continue
            lib.ema_order_window(hist_c[b:].ctypes.data, inv_c.ctypes.data, e - b, vocab,
                                 float(rho), int(sign), perms[idx].ctypes.data, sc.ctypes.data)
    list(_pool.map(run_slot, range(min(_n_workers, n_win))))
    for idx in large:
        b, e = windows[idx]
        sc = dedicated.get(idx, _ema_scratch[idx % _n_workers])
        workers = min(_n_workers, 12)
        def tile(row):
            lib.ema_tile(e - b, vocab, sc.ctypes.data, row, workers)
        list(_pool.map(tile, range(workers)))
        lib.ema_permute(e - b, vocab, float(rho), int(sign), perms[idx].ctypes.data, sc.ctypes.data)
    return perms


def herd_windows_v2(all_tokens, used_np, difficulty, windows_spec, vocab,
                    n_strata=8, use_min_k=1, swap_frac_pct=50, gamma=1.0, near_pen=50.0):
    """Run stratum-preserving within-batch lexical herding in parallel across windows, returning (herded_rows, batch_hists)."""
    w, s = _layout(all_tokens)
    used_c = np.ascontiguousarray(used_np, dtype=np.int64)
    out = np.empty_like(used_c)
    tot_batches = sum(W for _, W, _ in windows_spec)
    hist_all = np.empty((tot_batches, vocab), dtype=np.int32)

    diff_c = np.where(np.isfinite(difficulty), difficulty, np.nanmedian(difficulty))
    strata_all = np.empty(len(used_c), dtype=np.int32)
    jobs = []
    bo = 0
    for o0, W, B in windows_spec:
        N = W * B
        d_win = diff_c[used_c[o0:o0 + N]]
        ranks = np.empty(N, dtype=np.int32)
        ranks[np.argsort(d_win, kind='stable')] = np.arange(N, dtype=np.int32)
        strata_all[o0:o0 + N] = (ranks * n_strata) // N
        jobs.append((o0, W, B, bo))
        bo += W

    jobs_sorted = sorted(jobs, key=lambda j: j[1] * j[2], reverse=True)
    n_jobs = len(jobs_sorted)
    nw = min(len(_herd_scratch), n_jobs)
    # Shared work queue protected by a lock so stragglers never wait behind other jobs on the same worker.
    next_idx = [0]
    lock = threading.Lock()
    def run_worker(slot):
        sc = _herd_scratch[slot]
        while True:
            with lock:
                idx = next_idx[0]
                if idx >= n_jobs:
                    return
                next_idx[0] = idx + 1
            o0, W, B, b_off = jobs_sorted[idx]
            need = (W * B * w * 4) + (W * vocab * 8) + (vocab * 64 * 4) + 1024 * 1024
            buf = sc if sc.size >= need else np.empty(need, dtype=np.uint8)
            lib.herd_window_v2_scratch(
                all_tokens.ctypes.data, w, s,
                used_c[o0:].ctypes.data, strata_all[o0:].ctypes.data,
                W, B, n_strata, vocab,
                int(use_min_k), int(swap_frac_pct), float(gamma), float(near_pen),
                out[o0:].ctypes.data, hist_all[b_off:].ctypes.data, buf.ctypes.data,
            )
    list(_pool.map(run_worker, range(nw)))
    return out, hist_all


def global_ws_panel(rows, windows, thin_steps):
    assert windows.shape[1:] == (2, 8, 2)
    ids = windows.reshape(-1)
    n = len(ids)
    width, stride = _layout(rows)
    assert width == 2049
    counts = np.empty((n, 2), dtype=np.int32)
    def worker(job):
        _, a, b = job
        lib.local_pairs(rows.ctypes.data, ids[a:].ctypes.data, b-a, stride, counts[a:].ctypes.data)
    list(_pool.map(worker, _workers(n)))
    score = counts.max(axis=1).reshape(-1, 32)
    front = np.ones((2, 8, 2), dtype=bool)
    front[1, :, 1] = False
    active = np.broadcast_to(front.reshape(1, 32), score.shape).copy()
    active[:thin_steps, 16:] = False
    priority = np.argsort(-(2 * score + active), kind='stable')
    want = np.zeros_like(score, dtype=bool)
    np.put_along_axis(want[:thin_steps], priority[:thin_steps, :16], True, axis=1)
    np.put_along_axis(want[thin_steps:], priority[thin_steps:, :24], True, axis=1)
    a, src = np.nonzero(want & ~active)
    b, dst = np.nonzero(active & ~want)
    assert np.array_equal(a, b)
    updated = windows.reshape(-1, 32)
    updated[a, dst], updated[a, src] = updated[a, src], updated[a, dst]


def total_counts_indexed(rows, indices, vocab):
    indices = np.ascontiguousarray(indices, dtype=np.int64)
    n = len(indices); w, s = _layout(rows); ab = _workers(n)
    counts = np.zeros((len(ab), vocab), np.int32)
    def worker(c):
        k, a, b = c
        lib.counts_indexed(rows.ctypes.data, indices[a:].ctypes.data, b - a, w, s, counts[k].ctypes.data)
    list(_pool.map(worker, ab))
    return counts.sum(0, dtype=np.int64)
