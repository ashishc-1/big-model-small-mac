#!/usr/bin/env python3
"""Rewrite a GGUF shard with its BF16 hyper-connection matrices as Q8_0. All other tensors are copied byte for byte.
usage: hc_to_q8.py IN.gguf OUT.gguf"""
import struct, sys, os, re, numpy as np
src, dst = sys.argv[1:3]; f = open(src, 'rb'); rd = lambda s: struct.unpack('<' + s, f.read(struct.calcsize('<' + s)))
S = {0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}
def st(): n, = rd('Q'); return f.read(n)
def val(t):
    if t == 8: return st()
    if t == 9:
        a, n = rd('IQ')
        if a == 8: [st() for _ in range(n)]
        else: f.seek(n * struct.calcsize(S[a]), 1)
        return None
    return rd(S[t])[0]
magic, ver, nt, nk = rd('4sIQQ'); al = 32
for _ in range(nk):
    k = st(); t, = rd('I'); v = val(t)
    if k == b'general.alignment': al = v
kv_end = f.tell(); T = []
for _ in range(nt):
    n = st(); d, = rd('I'); ne = rd(f'{d}Q'); ty, off = rd('IQ'); T.append([n, ne, ty, off])
pad = lambda x: (x + al - 1) // al * al
base = pad(f.tell()); size = os.path.getsize(src); order = sorted(range(nt), key=lambda i: T[i][3])
old = {}
for a, b in zip(order, order[1:] + [None]): old[a] = (T[b][3] if b is not None else size - base) - T[a][3]
pick = re.compile(rb'\.hc_(attn|ffn)_(down|up)\.weight$')
def q8(raw, ne):
    x = (np.frombuffer(raw, '<u2').astype(np.uint32) << 16).view(np.float32).reshape(-1, 32)
    d = np.abs(x).max(1) / 127.0; inv = np.where(d > 0, 1 / np.where(d > 0, d, 1), 0)
    r = x * inv[:, None]; q = np.trunc(r + np.copysign(0.5, r)).astype(np.int8)
    d16 = d.astype(np.float16); out = np.empty(len(d), dtype=[('d', '<f2'), ('q', 'i1', 32)]); out['d'] = d16; out['q'] = q
    err = np.sqrt(((q * d16.astype(np.float32)[:, None] - x) ** 2).sum() / (x ** 2).sum()); return out.tobytes(), float(err)
new = {}; pos = 0; conv = []
for i in order:
    n, ne, ty, off = T[i]; c = ty == 30 and pick.search(n) and ne[0] % 32 == 0
    s = int(np.prod(ne)) // 32 * 34 if c else old[i]
    new[i] = (8 if c else ty, pos, s, bool(c)); pos = pad(pos + s)
f.seek(0); out = open(dst, 'wb'); out.write(f.read(kv_end))
for i, (n, ne, ty, off) in enumerate(T): out.write(struct.pack('<Q', len(n)) + n + struct.pack('<I', len(ne)) + struct.pack(f'<{len(ne)}Q', *ne) + struct.pack('<IQ', new[i][0], new[i][1]))
nb = pad(out.tell()); out.write(b'\0' * (nb - out.tell())); saved = 0
for i in order:
    ty, off, s, c = new[i]; out.write(b'\0' * (nb + off - out.tell())); f.seek(base + T[i][3])
    if c:
        nbytes = int(np.prod(T[i][1])) * 2; b, e = q8(f.read(nbytes), T[i][1]); assert len(b) == s; out.write(b); conv.append(e); saved += nbytes - s
    else:
        left = old[i]
        while left: b = f.read(min(left, 64 << 20)); out.write(b); left -= len(b)
out.write(b'\0' * (pad(out.tell() - nb) + nb - out.tell())); out.close()
print(f'{len(conv)} matrices to Q8_0, relative error mean {np.mean(conv):.5f} max {max(conv):.5f}, saved {saved/1e6:.0f} MB, {os.path.getsize(dst)/1e9:.2f} GB')
