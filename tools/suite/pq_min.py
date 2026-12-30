"""Minimal Parquet reader, standard library only.

Enough for the Hugging Face export of MMLU-Pro: flat columns and one list<string> column, PLAIN and dictionary
encodings, data pages v1 and v2, codecs UNCOMPRESSED / SNAPPY / GZIP. Anything else raises ValueError, it never guesses.
The file is treated as data: nothing in it is executed.

    rows = read_parquet(path)   ->  list of dicts
"""
import gzip
import struct


# ---------------------------------------------------------------- thrift compact protocol
class _Thrift:
    def __init__(self, buf, pos=0):
        self.b, self.p = buf, pos

    def varint(self):
        r = s = 0
        while True:
            c = self.b[self.p]; self.p += 1
            r |= (c & 0x7F) << s
            if not c & 0x80: return r
            s += 7

    def zigzag(self):
        v = self.varint()
        return (v >> 1) ^ -(v & 1)

    def value(self, t):
        if t == 1: return True
        if t == 2: return False
        if t == 3: v = self.b[self.p]; self.p += 1; return v
        if t in (4, 5, 6): return self.zigzag()
        if t == 7: v = struct.unpack_from('<d', self.b, self.p)[0]; self.p += 8; return v
        if t == 8: n = self.varint(); v = bytes(self.b[self.p:self.p + n]); self.p += n; return v
        if t in (9, 10):
            h = self.b[self.p]; self.p += 1
            n, et = h >> 4, h & 15
            if n == 15: n = self.varint()
            if et in (1, 2):  # booleans inside a list take one byte each
                out = [self.b[self.p + i] == 1 for i in range(n)]; self.p += n; return out
            return [self.value(et) for _ in range(n)]
        if t == 12: return self.struct()
        raise ValueError('thrift type %d not supported' % t)

    def struct(self):
        out, last = {}, 0
        while True:
            h = self.b[self.p]; self.p += 1
            if h == 0: return out
            d, t = h >> 4, h & 15
            fid = last + d if d else self.zigzag()
            last = fid
            out[fid] = self.value(t)


# ---------------------------------------------------------------- snappy (raw format)
def snappy_decompress(src):
    p = n = s = 0
    while True:
        c = src[p]; p += 1
        n |= (c & 0x7F) << s
        if not c & 0x80: break
        s += 7
    out = bytearray()
    L = len(src)
    while p < L:
        tag = src[p]; p += 1
        k = tag & 3
        if k == 0:
            ln = tag >> 2
            if ln >= 60:
                nb = ln - 59
                ln = int.from_bytes(src[p:p + nb], 'little'); p += nb
            ln += 1
            out += src[p:p + ln]; p += ln
            continue
        if k == 1:
            ln = ((tag >> 2) & 7) + 4
            off = ((tag >> 5) << 8) | src[p]; p += 1
        elif k == 2:
            ln = (tag >> 2) + 1
            off = src[p] | (src[p + 1] << 8); p += 2
        else:
            ln = (tag >> 2) + 1
            off = int.from_bytes(src[p:p + 4], 'little'); p += 4
        if off == 0 or off > len(out): raise ValueError('snappy: bad offset')
        start = len(out) - off
        if off >= ln:
            out += out[start:start + ln]
        else:  # overlapping copy repeats the last `off` bytes
            chunk = bytes(out[start:])
            out += (chunk * (ln // off + 1))[:ln]
    if len(out) != n: raise ValueError('snappy: length %d, header says %d' % (len(out), n))
    return bytes(out)


def _decompress(codec, data, usize):
    if codec == 0: return data
    if codec == 1: return snappy_decompress(data)
    if codec == 2: return gzip.decompress(data)
    raise ValueError('parquet codec %d not supported (only uncompressed, snappy, gzip)' % codec)


# ---------------------------------------------------------------- RLE / bit-packed hybrid
def _hybrid(buf, pos, end, bw, count):
    out = []
    nbytes = (bw + 7) // 8
    mask = (1 << bw) - 1
    while len(out) < count and pos < end:
        h = s = 0
        while True:
            c = buf[pos]; pos += 1
            h |= (c & 0x7F) << s
            if not c & 0x80: break
            s += 7
        if h & 1:
            groups = h >> 1
            nb = groups * bw
            v = int.from_bytes(buf[pos:pos + nb], 'little'); pos += nb
            for _ in range(groups * 8):
                out.append(v & mask); v >>= bw
        else:
            val = int.from_bytes(buf[pos:pos + nbytes], 'little'); pos += nbytes
            out.extend([val] * (h >> 1))
    if len(out) < count: raise ValueError('level/index stream too short')
    del out[count:]
    return out


def _plain(ptype, buf, pos, n):
    out = []
    if ptype == 6:  # BYTE_ARRAY
        for _ in range(n):
            ln = struct.unpack_from('<I', buf, pos)[0]; pos += 4
            out.append(bytes(buf[pos:pos + ln])); pos += ln
    elif ptype == 2: out = list(struct.unpack_from('<%dq' % n, buf, pos))
    elif ptype == 1: out = list(struct.unpack_from('<%di' % n, buf, pos))
    elif ptype == 5: out = list(struct.unpack_from('<%dd' % n, buf, pos))
    elif ptype == 4: out = list(struct.unpack_from('<%df' % n, buf, pos))
    elif ptype == 0:
        v = int.from_bytes(buf[pos:pos + (n + 7) // 8], 'little')
        out = [bool(v >> i & 1) for i in range(n)]
    else: raise ValueError('parquet physical type %d not supported' % ptype)
    return out


def _column(f, cm, max_def, max_rep, is_utf8):
    """Returns (values without nulls, definition levels, repetition levels) for one column chunk."""
    ptype, codec, total = cm[1], cm[4], cm[5]
    start = cm[9] if cm.get(11) in (None, 0) else min(cm[9], cm[11])
    f.seek(start)
    raw = f.read(cm[7])
    pos, dictionary, vals, defs, reps = 0, None, [], [], []
    seen = 0
    while seen < total:
        t = _Thrift(raw, pos)
        ph = t.struct(); pos = t.p
        ptype_page, usize, csize = ph[1], ph[2], ph[3]
        body = raw[pos:pos + csize]; pos += csize
        if ptype_page == 2:  # dictionary page
            d = _decompress(codec, body, usize)
            if ph[7][2] not in (0, 2): raise ValueError('dictionary encoding %d' % ph[7][2])
            dictionary = _plain(ptype, d, 0, ph[7][1])
            continue
        if ptype_page == 0:  # data page v1: [rep levels][def levels][values], all inside the compressed body
            d = _decompress(codec, body, usize)
            n, enc = ph[5][1], ph[5][2]
            q = 0
            if max_rep:
                ln = struct.unpack_from('<I', d, q)[0]; q += 4
                r = _hybrid(d, q, q + ln, max_rep.bit_length(), n); q += ln
            else: r = [0] * n
            if max_def:
                ln = struct.unpack_from('<I', d, q)[0]; q += 4
                dl = _hybrid(d, q, q + ln, max_def.bit_length(), n); q += ln
            else: dl = [max_def] * n
        elif ptype_page == 3:  # data page v2: levels are never compressed
            h = ph[8]
            n, enc, dlen, rlen = h[1], h[4], h[5], h[6]
            r = _hybrid(body, 0, rlen, max_rep.bit_length(), n) if max_rep else [0] * n
            dl = _hybrid(body, rlen, rlen + dlen, max_def.bit_length(), n) if max_def else [max_def] * n
            rest = body[rlen + dlen:]
            d = _decompress(codec, rest, usize - rlen - dlen) if h.get(7, True) else rest
            q = 0
        else:
            raise ValueError('parquet page type %d not supported' % ptype_page)
        nn = sum(1 for x in dl if x == max_def)
        if enc == 0:
            v = _plain(ptype, d, q, nn)
        elif enc in (2, 8):
            if dictionary is None: raise ValueError('dictionary page missing')
            bw = d[q]; q += 1
            v = [dictionary[i] for i in _hybrid(d, q, len(d), bw, nn)] if bw else [dictionary[0]] * nn
        else:
            raise ValueError('parquet value encoding %d not supported' % enc)
        vals += v; defs += dl; reps += r; seen += n
    if is_utf8: vals = [x.decode('utf-8') for x in vals]
    return vals, defs, reps


def read_parquet(path):
    with open(path, 'rb') as f:
        f.seek(-8, 2)
        tail = f.read(8)
        if tail[4:] != b'PAR1': raise ValueError('not a parquet file')
        flen = struct.unpack('<I', tail[:4])[0]
        f.seek(-8 - flen, 2)
        meta = _Thrift(f.read(flen)).struct()
        schema = meta[2]
        # walk the schema tree: leaf path -> (max_def, max_rep, physical type, utf8?)
        leaves, it = {}, iter(schema[1:])

        def walk(node, path, d, r):
            rep = node.get(3, 0)
            if rep == 1: d += 1
            if rep == 2: d += 1; r += 1
            name = node[4].decode()
            p = path + (name,)
            if node.get(5):
                for _ in range(node[5]): walk(next(it), p, d, r)
            else:
                leaves[p] = (d, r, node.get(1), node.get(6) == 0 or (node.get(10) or {}).get(1) is not None)
        for _ in range(schema[0].get(5, 0)): walk(next(it), (), 0, 0)
        nrows = meta[3]
        cols = {}
        for rg in meta[4]:
            for cc in rg[1]:
                cm = cc[3]
                p = tuple(x.decode() for x in cm[3])
                if p not in leaves: raise ValueError('column %r not in schema' % (p,))
                max_def, max_rep, ptype, utf8 = leaves[p]
                if max_rep > 1: raise ValueError('nested lists not supported')
                vals, defs, reps = _column(f, cm, max_def, max_rep, utf8)
                out = cols.setdefault(p[0], [])
                vi = 0
                if max_rep == 0:
                    for dl in defs:
                        if dl == max_def: out.append(vals[vi]); vi += 1
                        else: out.append(None)
                else:
                    for dl, rl in zip(defs, reps):
                        if rl == 0:
                            out.append(None if dl == 0 else [])
                            if dl < max_def - 1: continue  # null or empty list
                        if dl == max_def: out[-1].append(vals[vi]); vi += 1
                        else: out[-1].append(None)
                if vi != len(vals): raise ValueError('column %r: %d values left over' % (p, len(vals) - vi))
    for k, v in cols.items():
        if len(v) != nrows: raise ValueError('column %s has %d rows, file says %d' % (k, len(v), nrows))
    names = list(cols)
    return [dict(zip(names, t)) for t in zip(*(cols[k] for k in names))]


if __name__ == '__main__':
    import collections, sys
    rows = read_parquet(sys.argv[1])
    print(len(rows), 'rows;', list(rows[0]))
    for k in rows[0]:
        if isinstance(rows[0][k], str) and len(set(r[k] for r in rows)) < 40:
            print(k, dict(collections.Counter(r[k] for r in rows)))
