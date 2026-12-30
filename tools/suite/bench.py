#!/usr/bin/env python3
"""Offline intelligence benchmark for comparing engine settings of one local model.

  bench.py plan                               sizes, expected time and statistical resolution of the tiers
  bench.py run LABEL [--tier quick|full]      asks every question once through a local OpenAI-compatible server
  bench.py report results/LABEL.jsonl         scores of one run
  bench.py compare A.jsonl B.jsonl            paired comparison (McNemar) of two runs, B minus A

Sets: GSM8K, MMLU-Pro, HumanEval, IFEval (data/SOURCES.json). Python 3.9 standard library only.
One request at a time. A run can be stopped at any point and continued with the same command.
"""
import argparse
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stats
import tasks

FORMAT = 1
# Sampling values of the official model card for the two modes (see the notes in the hand-over report).
CARD = {False: dict(temperature=0.7, top_p=0.8, top_k=20, min_p=0.0, presence_penalty=1.5),
        True: dict(temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0)}


# ---------------------------------------------------------------- result files
def read_results(path):
    """Returns (meta, [records]). A cut-off last line (crash in the middle of a write) is ignored."""
    meta, recs = None, []
    with open(path, 'rb') as f: data = f.read()
    for line in data.split(b'\n'):
        if not line.strip(): continue
        try: o = json.loads(line)
        except ValueError: continue
        if o.get('type') == 'meta': meta = o
        elif o.get('type') == 'q': recs.append(o)
    if meta is None: raise SystemExit('%s: no meta line, not a result file' % path)
    return meta, recs


def _repair_tail(path):
    """Cuts an incomplete last line so that appending continues on a clean line."""
    with open(path, 'rb+') as f:
        data = f.read()
        if data and not data.endswith(b'\n'):
            f.truncate(data.rfind(b'\n') + 1)


def _append(f, obj):
    f.write(json.dumps(obj, ensure_ascii=False) + '\n')
    f.flush()
    os.fsync(f.fileno())


# ---------------------------------------------------------------- server
def _opener():
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))  # never through a proxy


def _post(url, body, timeout):
    req = urllib.request.Request(url, json.dumps(body).encode(), {'Content-Type': 'application/json'})
    with _opener().open(req, timeout=timeout) as r:
        return json.loads(r.read().decode('utf-8'))


def _get(url, timeout=5):
    try:
        with _opener().open(url, timeout=timeout) as r: return json.loads(r.read().decode('utf-8'))
    except Exception:
        return None


def ask(base, body, timeout, retries, wait):
    """One chat completion. Retries on connection errors, timeouts and 5xx. Raises RuntimeError when it gives up."""
    last = None
    for attempt in range(retries + 1):
        if attempt: time.sleep(wait)
        try:
            r = _post(base + '/v1/chat/completions', body, timeout)
            ch = r['choices'][0]
            return r, ch
        except urllib.error.HTTPError as e:
            text = e.read().decode('utf-8', 'replace')[:500]
            last = 'HTTP %d: %s' % (e.code, text)
            if e.code < 500: break  # the request itself is wrong, repeating does not help
        except (urllib.error.URLError, OSError, ValueError, KeyError, IndexError) as e:
            last = '%s: %s' % (type(e).__name__, e)
        print('  request failed (%s)%s' % (last, ', trying again' if attempt < retries else ''), flush=True)
    raise RuntimeError(last)


# ---------------------------------------------------------------- run
def build_config(a):
    ids = tasks.tier_ids(a.tier, a.n)
    if a.sets: ids = {k: v for k, v in ids.items() if k in a.sets}
    think = a.think == 'on'
    sampling = dict(CARD[think]) if a.sampling == 'card' else dict(temperature=0.0)
    for k in ('temperature', 'top_p', 'top_k', 'presence_penalty'):
        if getattr(a, k) is not None: sampling[k] = getattr(a, k)
    max_tokens = {k: (a.max_tokens or tasks.MAX_TOKENS[k]) + (a.think_extra if think else 0) for k in ids}
    data = {s['path']: s['sha256'] for s in tasks.sources()['files'] if not s['path'].startswith('ifeval_reference_src')}
    return dict(tier=a.tier, ids=ids, think=think, seed=a.seed, sampling=sampling, max_tokens=max_tokens,
                extra=a.param, prompt_version=tasks.PROMPT_VERSION, data_sha256=data)


def request_body(cfg, name, text):
    body = dict(messages=[{'role': 'user', 'content': text}], max_tokens=cfg['max_tokens'][name], seed=cfg['seed'],
                stream=False, cache_prompt=False, chat_template_kwargs={'enable_thinking': cfg['think']})
    body.update(cfg['sampling'])
    body.update(cfg['extra'])
    return body


def cmd_run(a):
    if a.host not in ('127.0.0.1', 'localhost', '::1'): raise SystemExit('only a server on this machine is allowed')
    base = 'http://%s:%d' % ('[::1]' if a.host == '::1' else a.host, a.port)
    cfg = build_config(a)
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, a.label + '.jsonl')
    done = {}
    if os.path.exists(path) and os.path.getsize(path):
        _repair_tail(path)
        meta, recs = read_results(path)
        if meta['config'] != cfg:
            diff = [k for k in cfg if meta['config'].get(k) != cfg[k]]
            raise SystemExit('%s exists with other settings (%s). Use another label or delete the file.' % (path, ', '.join(diff)))
        done = {(r['set'], r['id']) for r in recs}
        print('continuing %s: %d answers already stored' % (path, len(done)), flush=True)
        f = open(path, 'a', encoding='utf-8')
    else:
        props = _get(base + '/props') or {}
        models = _get(base + '/v1/models') or {}
        server = dict(base=base, model=[m.get('id') for m in models.get('data', [])][:4],
                      build_info=props.get('build_info'), n_ctx=(props.get('default_generation_settings') or {}).get('n_ctx'))
        f = open(path, 'a', encoding='utf-8')
        _append(f, dict(type='meta', format=FORMAT, label=a.label, note=a.note, created=time.strftime('%Y-%m-%d %H:%M:%S'),
                        config=cfg, server=server))
    todo = [(s, i) for s in tasks.SETS if s in cfg['ids'] for i in cfg['ids'][s] if (s, i) not in done]
    total = sum(map(len, cfg['ids'].values()))
    print('%s: %d questions, %d to do, thinking %s, seed %d, sampling %s' % (
        a.label, total, len(todo), 'on' if cfg['think'] else 'off', cfg['seed'], cfg['sampling']), flush=True)
    t_start = time.time()
    for k, (name, qid) in enumerate(todo):
        item = tasks.load(name)[qid]
        text = tasks.prompt(name, item)
        body = request_body(cfg, name, text)
        t0 = time.time()
        try:
            resp, ch = ask(base, body, a.timeout, a.retries, a.retry_wait)
        except RuntimeError as e:
            print('stopped at %s %s: %s\nNothing is lost: run the same command again to continue.' % (name, qid, e), flush=True)
            f.close()
            return 3
        wall = time.time() - t0
        msg = ch.get('message') or {}
        content, fin = msg.get('content') or '', ch.get('finish_reason')
        g = tasks.grade(name, item, content, fin)
        rec = dict(type='q', set=name, id=qid, prompt=text, content=content, reasoning=msg.get('reasoning_content'),
                   finish_reason=fin, usage=resp.get('usage'), timings=resp.get('timings'), wall_s=round(wall, 3),
                   max_tokens=body['max_tokens'], grade=g, ts=time.strftime('%Y-%m-%d %H:%M:%S'))
        _append(f, rec)
        n, ms = _gen(rec)
        print('[%3d/%d] %-9s %-13s %-7s %5d tok %5.1f tok/s %s' % (
            len(done) + k + 1, total, name, qid, g['status'], n, n / ms * 1000 if ms else 0,
            '' if g['ok'] else '| ' + g['reason'][:90]), flush=True)
    f.close()
    print('finished in %.1f min' % ((time.time() - t_start) / 60), flush=True)
    meta, recs = read_results(path)
    print_report(meta, recs)
    return 0


# ---------------------------------------------------------------- report
def _gen(r):
    """(generated tokens, generation milliseconds) of a record, from the server timings if present."""
    t = r.get('timings') or {}
    if t.get('predicted_n') is not None and t.get('predicted_ms'):
        return t['predicted_n'], t['predicted_ms']
    u = r.get('usage') or {}
    return u.get('completion_tokens') or 0, (r.get('wall_s') or 0) * 1000


def _regrade(recs):
    changed = 0
    for r in recs:
        g = tasks.grade(r['set'], tasks.load(r['set'])[r['id']], r['content'], r['finish_reason'])
        if g['status'] != r['grade']['status']: changed += 1
        r['grade'] = g
    return changed


def _pct(k, n): return '%5.1f%%' % (100 * k / n) if n else '   n/a'


def summarize(recs):
    """Per-set and total counts of one run."""
    out = {}
    for name in list(tasks.SETS) + ['all']:
        rs = [r for r in recs if name == 'all' or r['set'] == name]
        if not rs: continue
        st = [r['grade']['status'] for r in rs]
        gen = [_gen(r) for r in rs]
        pt = [(r.get('timings') or {}) for r in rs]
        len_rs = [r for r in rs if r['grade'].get('lenient_ok') is not None]
        d = dict(n=len(rs), correct=st.count('correct'), wrong=st.count('wrong'), length=st.count('length'),
                 truncated_passed=sum(1 for r in rs if r['grade'].get('truncated') and r['grade']['ok']),
                 lenient=sum(1 for r in len_rs if r['grade']['lenient_ok']), lenient_n=len(len_rs),
                 tokens=sum(n for n, _ in gen), gen_ms=sum(ms for _, ms in gen),
                 prompt_tokens=sum(t.get('prompt_n') or 0 for t in pt), prompt_ms=sum(t.get('prompt_ms') or 0 for t in pt),
                 wall_s=sum(r.get('wall_s') or 0 for r in rs))
        if name == 'ifeval':
            d['inst_n'] = sum(len(r['grade']['strict']) for r in rs)
            d['inst_strict'] = sum(sum(r['grade']['strict']) for r in rs)
            d['inst_loose'] = sum(sum(r['grade']['loose']) for r in rs)
        out[name] = d
    return out


def print_report(meta, recs):
    cfg = meta['config']
    total = sum(map(len, cfg['ids'].values()))
    print('\n%s  (%s tier, thinking %s, seed %s, sampling %s)%s' % (
        meta['label'], cfg['tier'], 'on' if cfg['think'] else 'off', cfg['seed'], cfg['sampling'],
        '  note: ' + meta['note'] if meta.get('note') else ''))
    if len(recs) < total: print('INCOMPLETE: %d of %d questions answered' % (len(recs), total))
    s = summarize(recs)
    print('%-10s %4s %8s %6s %7s  %-22s %8s %8s %8s %7s' % (
        'set', 'n', 'correct', 'wrong', 'length', 'accuracy (95% interval)', 'lenient', 'tok/ans', 'tok/s', 'min'))
    for name, d in s.items():
        lo, hi = stats.wilson(d['correct'], d['n'])
        print('%-10s %4d %8d %6d %7d  %s (%4.1f-%5.1f)    %8s %8.0f %8.1f %7.1f' % (
            name, d['n'], d['correct'], d['wrong'], d['length'], _pct(d['correct'], d['n']), 100 * lo, 100 * hi,
            _pct(d['lenient'], d['lenient_n']) if d['lenient_n'] else '-', d['tokens'] / d['n'],
            d['tokens'] / d['gen_ms'] * 1000 if d['gen_ms'] else 0, d['wall_s'] / 60))
    a = s.get('all')
    if a:
        sets = [d for k, d in s.items() if k != 'all']
        print('mean of the set accuracies: %.1f%%   prompt processing: %.0f tok/s over %d tokens' % (
            100 * sum(d['correct'] / d['n'] for d in sets) / len(sets),
            a['prompt_tokens'] / a['prompt_ms'] * 1000 if a['prompt_ms'] else 0, a['prompt_tokens']))
        if a['truncated_passed']: print('%d answers hit the output limit but still passed (counted as correct)' % a['truncated_passed'])
    if 'ifeval' in s:
        d = s['ifeval']
        print('ifeval: prompt-level strict %s, loose %s; instruction-level strict %s, loose %s (%d instructions)' % (
            _pct(d['correct'], d['n']), _pct(d['lenient'], d['n']), _pct(d['inst_strict'], d['inst_n']),
            _pct(d['inst_loose'], d['inst_n']), d['inst_n']))
    print("'length' = hit the output limit without a passing answer; these are not counted as wrong, and not as correct.\n"
          "'lenient' = looser answer extraction (gsm8k: last number in the text, mmlu_pro: 'answer is X', ifeval: loose mode).")
    for r in recs:
        if not r['grade']['ok']:
            print('  %-6s %-9s %-13s %s' % (r['grade']['status'], r['set'], r['id'], r['grade']['reason'][:110]))


def cmd_report(a):
    meta, recs = read_results(a.file)
    if a.regrade:
        n = _regrade(recs)
        print('regraded with grader %s: %d verdicts changed' % (tasks.GRADER_VERSION, n))
    print_report(meta, recs)
    return 0


# ---------------------------------------------------------------- compare
def paired(ra, rb, key=lambda r: r['grade']['ok']):
    """Counts over the questions present in both runs: (both, a_only, b_only, neither)."""
    both = a_only = b_only = neither = 0
    for k in ra:
        if k not in rb: continue
        x, y = bool(key(ra[k])), bool(key(rb[k]))
        if x and y: both += 1
        elif x: a_only += 1
        elif y: b_only += 1
        else: neither += 1
    return both, a_only, b_only, neither


def _row(name, c, la=None, lb=None):
    both, ao, bo, nei = c
    n = both + ao + bo + nei
    if n == 0: return '%-10s    0' % name
    d, lo, hi = stats.paired_diff_ci(both, ao, bo, nei)
    p = stats.mcnemar_exact(ao, bo)
    tail = '' if la is None else ' %6d %6d' % (la, lb)
    return '%-10s %4d %7s %7s %6d %7d %7d %8d  %+6.1f (%+6.1f to %+5.1f) %9.4f%s' % (
        name, n, _pct(both + ao, n), _pct(both + bo, n), both, ao, bo, nei, 100 * d, 100 * lo, 100 * hi, p, tail)


def compare(meta_a, recs_a, meta_b, recs_b):
    """Returns a dict with everything the compare command prints."""
    ra = {(r['set'], r['id']): r for r in recs_a}
    rb = {(r['set'], r['id']): r for r in recs_b}
    common = [k for k in ra if k in rb]
    out = dict(n_common=len(common), only_a=len(ra) - len(common), only_b=len(rb) - len(common), sets={}, changed=[])
    ca, cb = meta_a['config'], meta_b['config']
    out['config_differences'] = [k for k in ('think', 'seed', 'sampling', 'max_tokens', 'extra', 'prompt_version', 'data_sha256')
                                 if ca.get(k) != cb.get(k)]
    for name in list(tasks.SETS) + ['all']:
        sa = {k: v for k, v in ra.items() if k in rb and (name == 'all' or k[0] == name)}
        sb = {k: rb[k] for k in sa}
        if not sa: continue
        c = paired(sa, sb)
        nolen = {k for k in sa if sa[k]['grade']['status'] != 'length' and sb[k]['grade']['status'] != 'length'}
        c2 = paired({k: sa[k] for k in nolen}, sb)
        lk = [k for k in sa if sa[k]['grade'].get('lenient_ok') is not None]
        c3 = paired({k: sa[k] for k in lk}, sb, key=lambda r: r['grade']['lenient_ok'])
        d, lo, hi = stats.paired_diff_ci(*c)
        out['sets'][name] = dict(counts=c, diff=d, low=lo, high=hi, p=stats.mcnemar_exact(c[1], c[2]),
                                 length_a=sum(v['grade']['status'] == 'length' for v in sa.values()),
                                 length_b=sum(v['grade']['status'] == 'length' for v in sb.values()),
                                 counts_no_length=c2, counts_lenient=c3)
    for k in common:
        ga, gb = ra[k]['grade'], rb[k]['grade']
        if ga['ok'] != gb['ok'] or ga['status'] != gb['status']:
            out['changed'].append(dict(set=k[0], id=k[1], a=ga['status'], b=gb['status'],
                                       a_reason=ga['reason'], b_reason=gb['reason']))
    return out


def cmd_compare(a):
    ma, ra = read_results(a.a)
    mb, rb = read_results(a.b)
    if not a.no_regrade:
        na, nb = _regrade(ra), _regrade(rb)
        if na or nb: print('note: regrading changed %d verdicts in A and %d in B (grader %s)' % (na, nb, tasks.GRADER_VERSION))
    c = compare(ma, ra, mb, rb)
    print('A = %s%s\nB = %s%s' % (ma['label'], '  (' + ma['note'] + ')' if ma.get('note') else '',
                                 mb['label'], '  (' + mb['note'] + ')' if mb.get('note') else ''))
    if c['config_differences']:
        print('WARNING: the runs differ in benchmark settings: %s. The comparison is only fair if that is intended.'
              % ', '.join(c['config_differences']))
    if c['only_a'] or c['only_b']:
        print('WARNING: %d questions only in A and %d only in B are ignored (incomplete run or other tier).' % (c['only_a'], c['only_b']))
    head = '%-10s %4s %7s %7s %6s %7s %7s %8s  %-28s %9s' % (
        'set', 'n', 'A', 'B', 'both', 'A only', 'B only', 'neither', 'B-A points (95% interval)', 'McNemar p')
    print('\nCorrect answers, all paired questions' + '\n' + head + ' %6s %6s' % ('A len', 'B len'))
    for name, d in c['sets'].items(): print(_row(name, d['counts'], d['length_a'], d['length_b']))
    print('\nSame, without the questions where A or B hit the output limit\n' + head)
    for name, d in c['sets'].items(): print(_row(name, d['counts_no_length']))
    print('\nLenient answer extraction (gsm8k, mmlu_pro, ifeval loose)\n' + head)
    for name, d in c['sets'].items():
        if name != 'humaneval' and sum(d['counts_lenient']): print(_row(name, d['counts_lenient']))
    al = c['sets'].get('all')
    if al:
        both, ao, bo, nei = al['counts']
        verdict = ('B is %s than A (p = %.4f)' % ('worse' if al['diff'] < 0 else 'better', al['p']) if al['p'] < 0.05
                   else 'no significant difference (p = %.4f); the interval shows what cannot be excluded' % al['p'])
        print('\nOverall: B - A = %+.1f points, 95%% interval %+.1f to %+.1f, %d questions changed side (%d lost, %d gained): %s.'
              % (100 * al['diff'], 100 * al['low'], 100 * al['high'], ao + bo, ao, bo, verdict))
        print('The per-set p values are for orientation only (four tests); the row "all" is the main test.')
    for lab, m, r in (('A', ma, ra), ('B', mb, rb)):
        s = summarize(r).get('all')
        if s: print('%s speed: %.1f tok/s generation over %d tokens, %.1f min wall' % (
            lab, s['tokens'] / s['gen_ms'] * 1000 if s['gen_ms'] else 0, s['tokens'], s['wall_s'] / 60))
    print('\nQuestions that changed (%d):' % len(c['changed']))
    for x in c['changed']:
        print('  %-9s %-13s %-7s -> %-7s | A: %s | B: %s' % (x['set'], x['id'], x['a'], x['b'], x['a_reason'][:60] or 'ok', x['b_reason'][:60] or 'ok'))
    if a.json:
        with open(a.json, 'w') as f: json.dump(c, f, indent=1)
    return 0


# ---------------------------------------------------------------- plan
def cmd_plan(a):
    print('Subsets: seed %d, frozen in subsets.json. quick is a prefix of full.' % tasks.SEED)
    for tier in ('quick', 'full'):
        n = tasks.TIERS[tier]
        tot = 0
        print('\n%s tier' % tier)
        for s in tasks.SETS:
            p, o = tasks.EST_TOKENS[s]
            sec = n[s] * (o / a.tok_s + p / a.prompt_tok_s + 0.5)
            tot += sec
            print('  %-10s %4d questions  about %4.1f min  (guess: %d prompt + %d output tokens each, limit %d)' % (
                s, n[s], sec / 60, p, o, tasks.MAX_TOKENS[s]))
        print('  %-10s %4d questions  about %4.1f min at %.0f tok/s, thinking off' % ('all', sum(n.values()), tot / 60, a.tok_s))
    print('\nSmallest true accuracy difference that the paired test (exact McNemar, two-sided 5%) finds 4 times out of 5.\n'
          'It depends on how many questions change side between the two runs at all (discordant share);\n'
          '"-" = not detectable even if every changed question changes in the same direction.')
    rates = (0.03, 0.05, 0.10, 0.15, 0.20, 0.30)
    print('  %-18s %5s  ' % ('', 'n') + ' '.join('%6.0f%%' % (100 * r) for r in rates) + '   <- discordant share')
    for tier in ('quick', 'full'):
        n = dict(tasks.TIERS[tier]); n['all'] = sum(n.values())
        for s in list(tasks.SETS) + ['all']:
            cells = []
            for r in rates:
                d = stats.min_detectable_diff(n[s], r)
                cells.append('%6s ' % ('-' if d is None else '%.1f' % (100 * d)))
            print('  %-18s %5d  ' % (tier + ' ' + s, n[s]) + ' '.join(cells))
    print('Values are percentage points.')
    return 0


def _kv(s):
    k, _, v = s.partition('=')
    try: return k, json.loads(v)
    except ValueError: return k, v


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('plan'); p.add_argument('--tok-s', type=float, default=20.0); p.add_argument('--prompt-tok-s', type=float, default=104.0)
    p = sub.add_parser('run')
    p.add_argument('label'); p.add_argument('--tier', choices=sorted(tasks.TIERS), default='full')
    p.add_argument('--port', type=int, default=8080); p.add_argument('--host', default='127.0.0.1')
    p.add_argument('--think', choices=('on', 'off'), default='off')
    p.add_argument('--think-extra', type=int, default=4096, help='tokens added to every output limit when thinking is on')
    p.add_argument('--seed', type=int, default=7)
    p.add_argument('--sampling', choices=('greedy', 'card'), default='greedy',
                   help='greedy = temperature 0 (default, least noise between runs); card = the model card values for the chosen mode')
    p.add_argument('--temperature', type=float); p.add_argument('--top-p', dest='top_p', type=float)
    p.add_argument('--top-k', dest='top_k', type=int); p.add_argument('--presence-penalty', dest='presence_penalty', type=float)
    p.add_argument('--max-tokens', type=int, help='one output limit for all sets instead of the per-set limits')
    p.add_argument('--sets', type=lambda s: s.split(','), help='comma separated subset of ' + ','.join(tasks.SETS))
    p.add_argument('--n', type=lambda s: {k: int(v) for k, v in (x.split('=') for x in s.split(','))}, default={},
                   help='other question counts, e.g. gsm8k=200,mmlu_pro=140')
    p.add_argument('--param', action='append', type=_kv, default=[], help='extra request field, e.g. --param reasoning_effort=low')
    p.add_argument('--note', default='', help='free text stored with the run, e.g. the engine settings')
    p.add_argument('--out', default=os.path.join(tasks.HERE, 'results'))
    p.add_argument('--timeout', type=float, default=1800.0); p.add_argument('--retries', type=int, default=2)
    p.add_argument('--retry-wait', type=float, default=10.0)
    p = sub.add_parser('report'); p.add_argument('file'); p.add_argument('--regrade', action='store_true')
    p = sub.add_parser('compare'); p.add_argument('a'); p.add_argument('b')
    p.add_argument('--no-regrade', action='store_true', help='use the stored verdicts instead of grading both files again')
    p.add_argument('--json', help='also write the comparison to this file')
    a = ap.parse_args(argv)
    if a.cmd == 'run': a.param = dict(a.param)
    return {'plan': cmd_plan, 'run': cmd_run, 'report': cmd_report, 'compare': cmd_compare}[a.cmd](a)


if __name__ == '__main__':
    sys.exit(main())
