#!/usr/bin/env python3
"""run.py LABEL PORT [effort]: asks every question once, checks answers exactly, runs code in a sandbox without network or file writes."""
import json, os, re, subprocess, sys, tempfile, time, urllib.request
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from questions import A, C
lab, port = sys.argv[1], sys.argv[2]; think = len(sys.argv) > 3 and sys.argv[3] == 'think'; R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
def ask(q, n):
    b = {'messages': [{'role': 'user', 'content': q}], 'max_tokens': n, 'temperature': 0.6, 'top_p': 0.95, 'seed': 7, 'chat_template_kwargs': {'enable_thinking': think}}
    r = json.load(urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{port}/v1/chat/completions', json.dumps(b).encode(), {'Content-Type': 'application/json'}), timeout=600)); return r['choices'][0]['message'].get('content') or '', r['choices'][0]['finish_reason'], r['timings']
def run_code(t, tests):
    m = re.findall(r'```(?:python)?\n(.*?)```', t, re.S)
    if not m: return False, 'no code'
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, 't.py'); open(f, 'w').write(max(m, key=len) + '\n' + tests + '\nprint("PASS")\n')
        prof = '(version 1)(allow default)(deny network*)(deny file-write*)(deny file-read* (subpath "/Users"))(allow file-read* (subpath "/Library"))'
        try: r = subprocess.run(['sandbox-exec', '-p', prof, '/usr/bin/python3', '-I', '-S', f], capture_output=True, text=True, timeout=10, cwd=d, env={})
        except subprocess.TimeoutExpired: return False, 'timeout'
        return 'PASS' in r.stdout, (r.stderr.strip().split('\n') or [''])[-1][:110]
F = f'{R}/results/quiz_{lab}.json'; out = json.load(open(F)) if os.environ.get('RESUME') and os.path.exists(F) else []; seen = {o['q'] for o in out}; n = ms = 0; t0 = time.time()
for kind, L in (('answer', A), ('code', C)):
    for q, a in L:
        if q[:70] in seen: continue
        p = q + '\nWork it out briefly, then end with one last line in exactly this form: ANSWER: <answer>' if kind == 'answer' else 'Write a Python function ' + q + ' Reply with one Python code block and no explanation.'
        t, fin, tm = ask(p, 4000 if think else 1500); n += tm['predicted_n']; ms += tm['predicted_ms']
        if kind == 'answer': g = re.findall(r'ANSWER:\s*(.+)', t); got = re.sub(r'[*$`\\ ]+$', '', g[-1].strip().strip('*$` ').rstrip('.')) if g else '(none)'; ok = got.lower() == a.lower()
        else: ok, got = run_code(t, a); a = 'tests pass'
        out.append(dict(kind=kind, q=q[:70], want=a, got=got, ok=ok, finish=fin, text=t)); json.dump(out, open(F, 'w'), indent=1)
        if not ok: print(f'  miss [{fin}] {q[:64]} | want {a} | got {got}', flush=True)
s = lambda k: f"{sum(o['ok'] for o in out if o['kind'] == k)}/{sum(o['kind'] == k for o in out)}"
print(f"{lab}: answers {s('answer')}, code {s('code')} | {n/max(ms, 1)*1000:.1f} tok/s over {n} tokens, {time.time()-t0:.0f}s", flush=True)
