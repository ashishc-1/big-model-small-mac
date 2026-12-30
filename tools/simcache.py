#!/usr/bin/env python3
"""Replay an expert-routing trace through cache policies and estimate reachable decode speed.
usage: simcache.py TRACE K N_EXPERTS EXPERT_MB CACHE_GB[,CACHE_GB..] [SSD_GBPS] [COMPUTE_MS]"""
import sys, array, heapq
from collections import defaultdict
def load(path, k):
    a = array.array('h'); a.frombytes(open(path, 'rb').read()); w = k + 3
    return [(a[i], a[i+1], a[i+2], a[i+3:i+w].tolist()) for i in range(0, len(a) - w + 1, w)]
def lrfu(recs, cap, half, layers, pooled):
    """Score = decayed use count. half=0 is plain LRU. pooled shares one budget over all layers."""
    d = 0.5 ** (1 / half) if half else 0; sc = {}; last = {}; res = defaultdict(set); clock = defaultdict(int)
    heaps = defaultdict(list); miss = gen = 0; per = cap if pooled else cap // layers; L0 = recs[0][2]; t = 0
    import math
    ld = math.log(d) if d else 0
    for p, g, l, ids in recs:
        if l == L0: t += 1; gen += g
        key = 0 if pooled else l; S = res[key]; H = heaps[key]; pin = {(l, e) for e in ids}
        for e in ids:
            x = (l, e)
            if half: # log-domain score so that no global decay pass is needed
                old = sc.get(x); v = -ld * t
                sc[x] = v if old is None else (max(old, v) + math.log1p(math.exp(-abs(old - v))))
            else: sc[x] = t
            if x not in S:
                miss += g
                S.add(x)
            heapq.heappush(H, (sc[x], x))
        held = []
        while len(S) > per and H:
            s, x = heapq.heappop(H)
            if x in S and sc[x] == s:
                if x in pin: held.append((s, x))  # in use by this layer, cannot be evicted now
                else: S.discard(x)
        for h in held: heapq.heappush(H, h)
    return miss / max(1, gen)
def belady(recs, cap):
    nxt = {}; use = [None] * len(recs); INF = 1 << 60
    for i in range(len(recs) - 1, -1, -1):
        l = recs[i][2]; use[i] = [nxt.get((l, e), INF) for e in recs[i][3]]
        for e in recs[i][3]: nxt[(l, e)] = i
    S = {}; H = []; miss = gen = 0; L0 = recs[0][2]
    for i, (p, g, l, ids) in enumerate(recs):
        if l == L0: gen += g
        for e, n in zip(ids, use[i]):
            x = (l, e)
            if x not in S: miss += g
            S[x] = n; heapq.heappush(H, (-n, x))
        while len(S) > cap:
            n, x = heapq.heappop(H)
            if S.get(x) == -n: del S[x]
    return miss / max(1, gen)
if __name__ == '__main__':
    path, k, ne, mb = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4])
    ssd = float(sys.argv[6]) if len(sys.argv) > 6 else 3.2; comp = float(sys.argv[7]) if len(sys.argv) > 7 else 25
    recs = load(path, k); layers = len({r[2] for r in recs}); need = layers * k; gen = sum(r[1] for r in recs if r[2] == recs[0][2])
    print(f'{gen} generated tokens, {layers} layers, {need} expert uses/token, {need*mb:.0f} MB/token uncached')
    for gb in map(float, sys.argv[5].split(',')):
        cap = int(gb * 1000 / mb); print(f'-- cache {gb:g} GB = {cap} experts ({100*cap/(layers*ne):.0f}% of all)')
        R = [('LRU per layer', lrfu(recs, cap, 0, layers, False)), ('LRFU32 per layer', lrfu(recs, cap, 32, layers, False)), ('LRFU32 pooled', lrfu(recs, cap, 32, layers, True)), ('LRFU128 pooled', lrfu(recs, cap, 128, layers, True)), ('perfect foresight', belady(recs, cap))]
        for n, m in R:
            io = m * mb / ssd
            print(f'   {n:18s} hit {100*(1-m/need):5.1f}%  {m*mb:6.0f} MB/tok  serial {1000/(comp+io):5.1f} tok/s  overlapped {1000/max(comp,io):5.1f}')
