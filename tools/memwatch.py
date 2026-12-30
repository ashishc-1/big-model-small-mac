#!/usr/bin/env python3
"""memwatch.py [SECONDS]: system memory now, or the worst values seen over SECONDS.
Wired memory is what the GPU and the kernel lock. The "footprint" of a process misses most of what a GPU model wires."""
import re, signal, subprocess, sys, time


def snap():
    t = subprocess.check_output(['vm_stat'], text=True)
    page = int(re.search(r'page size of (\d+)', t)[1])
    get = lambda k: int(re.search(re.escape(k) + r':\s+(\d+)', t)[1]) * page / 1e9
    return {'wired': get('Pages wired down'), 'free': get('Pages free'), 'apps': get('Anonymous pages'), 'files': get('File-backed pages'),
            'compressor': get('Pages occupied by compressor'), 'out': get('Swapouts'), 'in': get('Swapins')}


if __name__ == '__main__':
    a = snap()
    if len(sys.argv) < 2:
        print(' '.join(f'{k} {v:.1f}' for k, v in a.items() if k not in ('out', 'in')), 'GB')
        sys.exit()
    # background jobs of a shell script start with SIGINT ignored, and Python then never raises KeyboardInterrupt
    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    w = dict(a); end = time.time() + float(sys.argv[1])
    try:
        while time.time() < end:
            time.sleep(1.5); b = snap()
            w['wired'] = max(w['wired'], b['wired']); w['compressor'] = max(w['compressor'], b['compressor']); w['free'] = min(w['free'], b['free'])
    except KeyboardInterrupt:
        pass
    b = snap()
    print(f"peak wired {w['wired']:.1f} GB, least free {w['free']:.1f} GB, peak compressor {w['compressor']:.1f} GB, swapped out {1000*(b['out']-a['out']):.0f} MB, in {1000*(b['in']-a['in']):.0f} MB")
