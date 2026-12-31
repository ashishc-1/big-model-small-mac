#!/usr/bin/env python3
"""probelab.py TRAIN.bin TEST.bin [SLOTS]: can the hidden state of the present token foretell the experts that the NEXT token needs in the first expert layers?
A linear predictor per layer, trained on one text (tools/probedump.cpp) and tested on another. Only experts missing from the cache count.
Compared with two simpler guesses: the experts of the present token, and a table from the next token itself (which is known only once the step has begun)."""
import sys, collections, numpy as np
K = 10
def load(p):
    b = np.memmap(p, dtype=np.uint8, mode='r'); assert bytes(b[:4]) == b'PRB1'; L, U, N, E, S = np.frombuffer(b[4:24], '<i4'); o = 24
    def take(n, t): nonlocal o; k = np.dtype(t).itemsize*n; r = np.frombuffer(b[o:o + k], t); o += k; return r
    il = take(L, '<i4'); st = take(S, '<i4'); tk = take(N, '<i4'); top = take(L*N*U, '<i4').reshape(L, N, U); h = {int(s): take(N*E, '<f2').reshape(N, E) for s in st}
    return il, tk, top, h
def onehot(t): y = np.zeros((len(t), 512), np.float32); np.put_along_axis(y, t, 1, 1); return y
def misses(top, slots, lam=0.97):
    """The experts missing at every step with today's kind of cache, and what is cached before it."""
    N = len(top); c = np.zeros(512); cached = np.zeros(512, bool); m, before = [], np.zeros((N, 512), bool)
    for t in range(N):
        before[t] = cached; s = top[t]; x = s[~cached[s]]; m.append(x); c *= lam; c[s] += 1
        if x.size:
            free = slots - cached.sum()
            if free < x.size: pr = np.where(cached, c, np.inf); pr[s] = np.inf; k = x.size - free; cached[np.argpartition(pr, k)[:k]] = False
            cached[x] = True
    return m, before
def judge(score, m, before, budget, warm=256):
    """Reads the best uncached guesses, at most `budget` per step: part of the misses foreseen, part of the reads useful."""
    hit = reads = tot = 0
    for t in range(warm, len(m)):
        v = np.where(before[t], -np.inf, score[t]); g = np.argpartition(-v, budget)[:budget]; g = g[v[g] > 0]; tot += m[t].size; reads += g.size; hit += np.isin(m[t], g).sum()
    return 100*hit/max(tot, 1), 100*hit/max(reads, 1)
if __name__ == '__main__':
    il, tk, top, h = load(sys.argv[1]); il2, tk2, top2, h2 = load(sys.argv[2]); slots = int(sys.argv[3]) if len(sys.argv) > 3 else 72; n = len(tk); print(f'trained on {n} tokens, tested on {len(tk2)}')
    W = {}; LY = range(6)
    for s in h:
        X = h[s][:-1].astype(np.float32); mu, sd = X.mean(0), X.std(0) + 1e-3; X = np.hstack([(X - mu)/sd, np.ones((n - 1, 1), np.float32)]); A = X.T @ X; A[np.diag_indices_from(A)] += 0.3*n
        Y = np.hstack([onehot(top[i][1:]) for i in LY]); w = np.linalg.solve(A, X.T @ Y); T = np.hstack([(h2[s].astype(np.float32) - mu)/sd, np.ones((len(tk2), 1), np.float32)]); W[s] = (T @ w).reshape(len(tk2), len(LY), 512)
    C = [collections.defaultdict(lambda: np.zeros(512, np.float32)) for _ in LY]
    for i in LY:
        for t in range(n): C[i][tk[t]][top[i][t]] += 1
    for i in LY:
        m, before = misses(top2[i], slots); N2 = len(tk2); print(f'expert layer {i + 1} (block {il2[i]}): {sum(x.size for x in m[256:])/(N2 - 256):.2f} misses per token   [foreseen % / useful % with 2, 4 and 6 reads]')
        tab = np.zeros((N2, 512), np.float32)
        for t in range(N2): v = C[i].get(tk2[t]); tab[t] = v/v.sum() if v is not None else 0
        rows = {'present token': np.vstack([np.zeros((1, 512), np.float32), onehot(top2[i][:-1])]), 'table of the token itself': tab}
        for s in W: rows['state of the last norm' if s == 99 else f'state before block {s}'] = np.vstack([np.zeros((1, 512), np.float32), W[s][:-1, i]])
        for k, v in rows.items(): print(f'   {k:28}' + '   '.join('%3.0f / %3.0f' % judge(v, m, before, b) for b in (2, 4, 6)))
