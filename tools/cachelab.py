#!/usr/bin/env python3
"""cachelab.py DUMP [SLOTS]: replays router scores (tools/routerdump.cpp) through cache policies. Prints misses per token over all layers.
The point: a cache can learn from the scores of all experts of a layer, not only from the ten that were selected."""
import sys, numpy as np
def load(p):
    b = open(p, 'rb').read(); assert b[:4] == b'RTR1'; L, E, N = np.frombuffer(b, '<i4', 3, 4); o = 16; il = np.frombuffer(b, '<i4', L, o); o += 4*L; tk = np.frombuffer(b, '<i4', N, o); o += 4*N
    B = np.frombuffer(b, '<f4', L*N*E, o).reshape(L, N, E); o += 4*L*N*E; rest = np.frombuffer(b, '<f4', -1, o); dup = rest.size//(L*N*E)
    P = rest.reshape(L, N//512, dup, 512, E)[:, :, 0].reshape(L, N, E); return il, tk, B, P
def run(B, P, slots, pol, lam=0.98, d=0.0, warm=256, K=10, **kw):
    """One layer. pol(state, t) gives the priority of all experts. Returns misses per token and the routing weight given up."""
    N, E = B.shape; cached = np.zeros(E, bool); c = np.zeros(E); miss = 0; lost = 0.0; last = np.full(E, -1.0); X = B - P if d else None; eps = 1e-6
    lg = np.log(np.clip(P, eps, 1 - eps)/np.clip(1 - P, eps, 1 - eps)) if d else None
    for t in range(N):
        b = B[t] if not d else 1/(1 + np.exp(-(lg[t] + d*cached))) + X[t]
        sel = np.argpartition(-b, K)[:K]
        if d and t >= warm: ex = np.argpartition(-B[t], K)[:K]; lost += 1 - P[t][sel].sum()/P[t][ex].sum()
        m = sel[~cached[sel]]; c = pol(c, B[t], P[t], sel, lam, **kw); last[sel] = t
        if t >= warm: miss += m.size
        if m.size:
            free = slots - cached.sum()
            if free < m.size:
                pr = np.where(cached, c, np.inf); pr[sel] = np.inf; k = m.size - free; ev = np.argpartition(pr, k)[:k]; cached[ev] = False
            cached[m] = True
    return miss/(N - warm), lost/(N - warm)
def count(c, b, p, sel, lam): c = c*lam; c[sel] += 1; return c
def lru(c, b, p, sel, lam): c = c - 1.0; c[sel] = 0; return c
def score(c, b, p, sel, lam, g=1.0, w=1.0, top=0):
    q = p/np.sort(p)[-10:].mean(); q = np.minimum(q, 1.5)**g*w; c = c*lam + q
    if top: c[sel] += top
    return c
def belady(B, slots, warm=256, K=10):
    N, E = B.shape; S = np.argpartition(-B, K, axis=1)[:, :K]; nxt = np.full((N, E), N*2); cur = np.full(E, N*2)
    for t in range(N - 1, -1, -1): nxt[t] = cur; cur = cur.copy(); cur[S[t]] = t
    cached = np.zeros(E, bool); miss = 0
    for t in range(N):
        sel = S[t]; m = sel[~cached[sel]]
        if t >= warm: miss += m.size
        if m.size:
            free = slots - cached.sum()
            if free < m.size: pr = np.where(cached, nxt[t], -1); pr[sel] = -1; k = m.size - free; ev = np.argpartition(-pr, k)[:k]; cached[ev] = False
            cached[m] = True
    return miss/(N - warm)
if __name__ == '__main__':
    il, tk, B, P = load(sys.argv[1]); S = int(sys.argv[2]) if len(sys.argv) > 2 else 73; L = len(il); tot = lambda f: sum(f(i) for i in range(L))
    print(f'{sys.argv[1].split("/")[-1]}: {L} layers, {len(tk)} tokens, {S} slots per layer; misses per token')
    print('  perfect (sees the future)      %6.1f' % tot(lambda i: belady(B[i], S)), flush=True)
    print('  least recently used            %6.1f' % tot(lambda i: run(B[i], P[i], S, lru)[0]), flush=True)
    for lam in (0.9, 0.97, 0.99): print(f'  selections only, decay {lam:<5}   %6.1f' % tot(lambda i: run(B[i], P[i], S, count, lam)[0]), flush=True)
    for lam in (0.8, 0.9, 0.95, 0.98):
        for g in (1.0, 2.0): print(f'  all scores^{g:.0f}, decay {lam:<5}      %6.1f' % tot(lambda i: run(B[i], P[i], S, score, lam, g=g)[0]), flush=True)
