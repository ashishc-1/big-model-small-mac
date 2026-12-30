#!/usr/bin/env python3
"""Resumable ranged downloader that never lets free disk space fall below a floor."""
import os, subprocess, sys, threading, time, json
FLOOR = 8e9; CHUNK = 512 << 20; WORKERS = 4
def free(p):
    s = os.statvfs(p); return s.f_bavail * s.f_frsize
def fetch(url, size, out):
    state = out + '.parts'
    done = set(json.load(open(state))) if os.path.exists(state) else set()
    if os.path.exists(out) and not os.path.exists(state) and os.path.getsize(out) == size: return True
    fd = os.open(out, os.O_RDWR | os.O_CREAT)
    todo = [o for o in range(0, size, CHUNK) if o not in done]; lock = threading.Lock(); bad = []
    def work():
        while not bad:
            with lock:
                if not todo: return
                off = todo.pop(0)
            end = min(size, off + CHUNK) - 1; waited = 0
            while free(os.path.dirname(out)) < FLOOR + WORKERS * CHUNK:
                if waited == 0: print(f'LOWDISK free={free(os.path.dirname(out))/1e9:.1f}GB, waiting for macOS to purge', flush=True)
                time.sleep(15); waited += 15
                if waited >= 600: bad.append('disk'); return
            for attempt in range(8):
                p = subprocess.Popen(['curl', '-fsSL', '-r', f'{off}-{end}', url], stdout=subprocess.PIPE)
                pos = off
                while True:
                    b = p.stdout.read(4 << 20)
                    if not b: break
                    os.pwrite(fd, b, pos); pos += len(b)
                if p.wait() == 0 and pos == end + 1: break
                time.sleep(3 * (attempt + 1))
            else: bad.append(off); return
            with lock:
                done.add(off); json.dump(sorted(done), open(state, 'w'))
    T = [threading.Thread(target=work) for _ in range(WORKERS)]
    [t.start() for t in T]; [t.join() for t in T]; os.close(fd)
    if bad: print('FAILED', out, bad, flush=True); return False
    os.remove(state); return True
if __name__ == '__main__':
    d = sys.argv[1]; ok = True
    for line in open(os.path.join(d, 'FILES')):
        sha, size, name, url = line.split()
        t = time.time(); r = fetch(url, int(size), os.path.join(d, name)); ok &= r
        print(('OK ' if r else 'FAIL ') + name, f'{time.time()-t:.0f}s free={free(d)/1e9:.1f}GB', flush=True)
        if not r: sys.exit(1)
