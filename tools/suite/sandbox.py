"""Runs untrusted Python (model output) under macOS sandbox-exec with time, memory and output limits.

The profile denies all network access, all file writes, reading anything under /Users, and creating processes.
The memory limit is enforced by a watchdog that polls the process footprint, because macOS does not accept
RLIMIT_AS / RLIMIT_DATA. A program that allocates very fast can pass the limit by what it touches in one poll interval.
"""
import ctypes
import os
import resource
import secrets
import shutil
import subprocess
import tempfile
import time

PROFILE = ('(version 1)(allow default)(deny network*)(deny file-write*)'
           '(deny file-read* (subpath "/Users"))(deny process-fork)')
PYTHON = '/usr/bin/python3'
SANDBOX_EXEC = '/usr/bin/sandbox-exec'


class _RUsage(ctypes.Structure):  # struct rusage_info_v0
    _fields_ = [('ri_uuid', ctypes.c_uint8 * 16), ('ri_user_time', ctypes.c_uint64), ('ri_system_time', ctypes.c_uint64),
                ('ri_pkg_idle_wkups', ctypes.c_uint64), ('ri_interrupt_wkups', ctypes.c_uint64),
                ('ri_pageins', ctypes.c_uint64), ('ri_wired_size', ctypes.c_uint64),
                ('ri_resident_size', ctypes.c_uint64), ('ri_phys_footprint', ctypes.c_uint64),
                ('ri_proc_start_abstime', ctypes.c_uint64), ('ri_proc_exit_abstime', ctypes.c_uint64)]


_libproc = None


def footprint(pid):
    """Physical footprint of a process in bytes, or None."""
    global _libproc
    if _libproc is None: _libproc = ctypes.CDLL('/usr/lib/libproc.dylib')
    r = _RUsage()
    if _libproc.proc_pid_rusage(pid, 0, ctypes.byref(r)) != 0: return None
    return max(r.ri_phys_footprint, r.ri_resident_size)


def _tmp_base():
    """A temp dir outside /Users (the sandboxed program must be able to read its own file)."""
    for d in (tempfile.gettempdir(), '/private/tmp'):
        if not os.path.realpath(d).startswith('/Users'): return d
    raise RuntimeError('no temp dir outside /Users')


def run_python(program, timeout=10.0, mem_mb=512, out_bytes=1 << 20):
    """Runs `program` (source text). Returns a dict:
    status: 'ok' (exit 0) | 'fail' (non-zero exit) | 'timeout' | 'memory' | 'output' (too much output)
    returncode, stdout (tail), stderr (tail), seconds, peak_mb."""
    d = tempfile.mkdtemp(prefix='bench_sbx_', dir=_tmp_base())
    try:
        src = os.path.join(d, 'prog.py')
        with open(src, 'w') as f: f.write(program)
        fo, fe = open(os.path.join(d, 'out'), 'wb'), open(os.path.join(d, 'err'), 'wb')

        def limits():
            cpu = int(timeout) + 2
            resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu))
            resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
            resource.setrlimit(resource.RLIMIT_FSIZE, (out_bytes, out_bytes))  # caps what goes into the two inherited files
        t0 = time.time()
        p = subprocess.Popen([SANDBOX_EXEC, '-p', PROFILE, PYTHON, '-I', '-S', '-B', src], stdin=subprocess.DEVNULL,
                             stdout=fo, stderr=fe, cwd=d, env={}, preexec_fn=limits, close_fds=True)
        status, peak = None, 0
        while p.poll() is None:
            m = footprint(p.pid)
            if m:
                peak = max(peak, m)
                if m > mem_mb << 20: status = 'memory'; p.kill(); break
            if time.time() - t0 > timeout: status = 'timeout'; p.kill(); break
            time.sleep(0.004)
        p.wait()
        fo.close(); fe.close()
        sec = time.time() - t0
        with open(os.path.join(d, 'out'), 'rb') as f: out = f.read().decode('utf-8', 'replace')
        with open(os.path.join(d, 'err'), 'rb') as f: err = f.read().decode('utf-8', 'replace')
        if status is None:
            if p.returncode == 0: status = 'ok'
            elif p.returncode == -24: status = 'timeout'  # SIGXCPU
            elif p.returncode == -25: status = 'output'   # SIGXFSZ
            else: status = 'fail'
        return dict(status=status, returncode=p.returncode, stdout=out[-4000:], stderr=err[-4000:],
                    seconds=round(sec, 3), peak_mb=round(peak / 2 ** 20, 1))
    finally:
        shutil.rmtree(d, ignore_errors=True)


def run_tests(program):
    """Runs a test program and requires a clean exit plus a marker line that only this call knows.
    Returns (passed, result dict)."""
    marker = 'PASS-' + secrets.token_hex(8)
    r = run_python(program + '\n\nprint(%r)\n' % marker)
    passed = r['status'] == 'ok' and r['stdout'].rstrip().endswith(marker)
    return passed, r
