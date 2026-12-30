"""The four test sets: loading (with sha256 check), seeded subsets, prompts and strict graders. Standard library only.

Everything read from data/ is treated as data. Model code (HumanEval) only ever runs inside sandbox.run_tests.
"""
import gzip
import hashlib
import json
import os
import random
import re
import textwrap
from fractions import Fraction

import ifeval_checks
import pq_min
import sandbox

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, 'data')
SETS = ('gsm8k', 'mmlu_pro', 'humaneval', 'ifeval')
SEED = 20261229
PROMPT_VERSION = 'p1'
GRADER_VERSION = 'g1'
TIERS = {
    'quick': {'gsm8k': 20, 'mmlu_pro': 14, 'humaneval': 14, 'ifeval': 8},
    'full': {'gsm8k': 100, 'mmlu_pro': 70, 'humaneval': 70, 'ifeval': 40},
}
# Output limit per answer without thinking. With thinking on, the runner adds --think-extra to each.
MAX_TOKENS = {'gsm8k': 768, 'mmlu_pro': 1024, 'humaneval': 1024, 'ifeval': 1536}
# Planning guesses (prompt tokens, output tokens) per question without thinking. Not measured on the model:
# `bench.py report` prints the real numbers after a run.
EST_TOKENS = {'gsm8k': (110, 220), 'mmlu_pro': (240, 350), 'humaneval': (180, 230), 'ifeval': (70, 450)}
IFEVAL_MAX_REQUIRED_WORDS = 600  # prompts that demand more words than this cannot fit the output limit and are left out
LETTERS = 'ABCDEFGHIJ'


# ---------------------------------------------------------------- loading
def sources():
    with open(os.path.join(DATA, 'SOURCES.json')) as f: return json.load(f)


def _verified(name):
    """Path of a data file after checking its sha256 against data/SOURCES.json."""
    for s in sources()['files']:
        if s['path'] == name:
            p = os.path.join(DATA, name)
            with open(p, 'rb') as f: h = hashlib.sha256(f.read()).hexdigest()
            if h != s['sha256']: raise RuntimeError('%s: sha256 %s differs from SOURCES.json %s' % (name, h, s['sha256']))
            return p
    raise KeyError(name)


_cache = {}


def _jsonl(path):
    with open(path, encoding='utf-8') as f: return [json.loads(l) for l in f if l.strip()]


def load(name):
    """Returns {id: item} for one set. Ids are strings."""
    if name in _cache: return _cache[name]
    if name == 'gsm8k':
        rows = _jsonl(_verified('gsm8k/test.jsonl'))
        out = {str(i): {'question': r['question'], 'gold': r['answer'].split('####')[-1].strip().replace(',', '')}
               for i, r in enumerate(rows)}
    elif name == 'humaneval':
        with gzip.open(_verified('humaneval/HumanEval.jsonl.gz'), 'rt', encoding='utf-8') as f:
            out = {r['task_id']: r for r in map(json.loads, f)}
    elif name == 'ifeval':
        rows = _jsonl(_verified('ifeval/input_data.jsonl'))
        out = {str(r['key']): r for r in rows}
    elif name == 'mmlu_pro':
        out = {str(r['question_id']): r for r in pq_min.read_parquet(_verified('mmlu_pro/test-00000-of-00001.parquet'))}
    else:
        raise KeyError(name)
    _cache[name] = out
    return out


def ifeval_in_pool(item):
    if not ifeval_checks.supported(item): return False
    for iid, kw in zip(item['instruction_id_list'], item['kwargs']):
        if iid == 'length_constraints:number_words' and kw['relation'] == 'at least' and kw['num_words'] > IFEVAL_MAX_REQUIRED_WORDS:
            return False
    return True


def build_order(name, keep=400):
    """The seeded order of one set. A tier takes the first n ids, so the quick tier is a prefix of the full tier."""
    items = load(name)
    rng = random.Random('%d:%s' % (SEED, name))
    if name == 'mmlu_pro':  # stratified: one question of each of the 14 categories in turn
        cats = {}
        for i in sorted(items, key=int): cats.setdefault(items[i]['category'], []).append(i)
        for c in sorted(cats): rng.shuffle(cats[c])
        order = [cats[c][k] for k in range(min(map(len, cats.values()))) for c in sorted(cats)]
    else:
        ids = [i for i in items if name != 'ifeval' or ifeval_in_pool(items[i])]
        ids.sort(key=lambda s: int(s.split('/')[-1]))
        rng.shuffle(ids)
        order = ids
    return order[:keep]


def subsets():
    """The frozen subsets (subsets.json). Results always refer to this file, not to the sampling code."""
    with open(os.path.join(HERE, 'subsets.json')) as f: return json.load(f)


def tier_ids(tier, counts=None):
    """{set: [ids]} for a tier name, with optional per-set count overrides."""
    s = subsets()
    n = dict(TIERS[tier]); n.update(counts or {})
    for k in n:
        if n[k] > len(s['order'][k]): raise ValueError('%s has only %d questions in subsets.json' % (k, len(s['order'][k])))
    return {k: s['order'][k][:n[k]] for k in SETS if n.get(k)}


# ---------------------------------------------------------------- prompts
def prompt(name, item):
    if name == 'gsm8k':
        return (item['question'].strip() + '\n\nWork it out step by step, briefly. Then end with one last line in '
                'exactly this form:\nANSWER: <number>')
    if name == 'mmlu_pro':
        opts = '\n'.join('%s. %s' % (LETTERS[i], o.strip()) for i, o in enumerate(item['options']))
        return ('The following is a multiple choice question about %s.\n\nQuestion: %s\nOptions:\n%s\n\n'
                'Reason briefly, then end with one last line in exactly this form:\nANSWER: <letter>'
                % (item['category'], item['question'].strip(), opts))
    if name == 'humaneval':
        return ('Complete the following Python function. Reply with one Python code block that contains the whole '
                'function, with any imports and helper functions it needs, and no explanation.\n\n```python\n%s\n```'
                % item['prompt'].rstrip('\n'))
    if name == 'ifeval':
        return item['prompt']
    raise KeyError(name)


def answer_text(content):
    """The visible answer: drops a leading <think> block if the server did not split it off."""
    content = content or ''
    if '</think>' in content: return content.rsplit('</think>', 1)[1].lstrip()
    if content.lstrip().startswith('<think>'): return ''
    return content


# ---------------------------------------------------------------- graders
def _answer_tail(text):
    """Text after the last 'ANSWER:' (any case, markdown emphasis ignored), or None."""
    clean = text.replace('*', '').replace('`', '')
    m = list(re.finditer(r'(?i)\banswer[ \t]*:[ \t]*([^\n]*)', clean))
    if not m: return None
    tail = m[-1].group(1).strip()
    if not tail:  # value on the next line
        rest = clean[m[-1].end():].strip().split('\n')
        tail = rest[0].strip() if rest else ''
    return tail


def _numbers(s):
    s = s.replace('\u2212', '-')
    s = re.sub(r'(?<=\d),(?=\d{3}(?!\d))', '', s)  # thousands separators
    return [Fraction(x) for x in re.findall(r'(?<![\w.])-?\d+(?:\.\d+)?', s)]


def grade_gsm8k(item, text):
    gold = Fraction(item['gold'])
    allnum = _numbers(text)
    lenient = bool(allnum) and allnum[-1] == gold
    tail = _answer_tail(text)
    if tail is None: return dict(ok=False, reason='no ANSWER line', lenient_ok=lenient, got=None)
    nums = set(_numbers(tail))
    if len(nums) != 1:
        return dict(ok=False, reason='ANSWER line has %d different numbers' % len(nums), lenient_ok=lenient, got=tail[:80])
    got = nums.pop()
    return dict(ok=got == gold, reason='' if got == gold else 'got %s, want %s' % (got, item['gold']), lenient_ok=lenient, got=str(got))


def grade_mmlu_pro(item, text):
    n = len(item['options'])
    gold = item['answer']
    clean = text.replace('*', '').replace('`', '')
    lm = re.findall(r'(?i)\banswer(?:[ \t]+is)?[ \t]*:?[ \t]*\(?([A-J])\b', clean)
    lenient = bool(lm) and lm[-1] == gold
    tail = _answer_tail(text)
    if tail is None: return dict(ok=False, reason='no ANSWER line', lenient_ok=lenient, got=None)
    letter = re.sub(r'\\boxed|\\text|[\s$\\{}()\[\].]', '', tail)
    if len(letter) != 1 or letter not in LETTERS[:n]:
        return dict(ok=False, reason='ANSWER line is not one option letter', lenient_ok=lenient, got=tail[:80])
    return dict(ok=letter == gold, reason='' if letter == gold else 'got %s, want %s' % (letter, gold), lenient_ok=lenient, got=letter)


def extract_code(text, entry_point):
    """The code of a chat answer: the last fenced block that defines the function, else the longest block,
    else the text after an unclosed fence, else the whole text."""
    blocks = [b for _, b in re.findall(r'```[ \t]*([\w+-]*)[ \t]*\n(.*?)```', text, re.S)]
    if blocks:
        with_def = [b for b in blocks if re.search(r'^[ \t]*def\s+%s\s*\(' % re.escape(entry_point), b, re.M)]
        return with_def[-1] if with_def else max(blocks, key=len)
    m = re.search(r'```[ \t]*[\w+-]*[ \t]*\n', text)
    return text[m.end():] if m else text


def humaneval_program(item, text):
    """prompt + answer + official test. The prompt goes first so that its imports and helper functions exist; a full
    function in the answer then replaces the stub. An answer without the def line is taken as the function body."""
    code = textwrap.dedent(extract_code(text, item['entry_point'])).strip('\n')
    if re.search(r'^def\s+%s\s*\(' % re.escape(item['entry_point']), code, re.M):
        body = item['prompt'] + '\n\n' + code
    else:
        first = next((l for l in code.split('\n') if l.strip()), '')
        if not first.startswith((' ', '\t')): code = textwrap.indent(code, '    ')
        body = item['prompt'] + code
    return body + '\n\n' + item['test'] + '\n\ncheck(%s)\n' % item['entry_point']


def grade_humaneval(item, text):
    if not text.strip(): return dict(ok=False, reason='empty answer', lenient_ok=None)
    passed, r = sandbox.run_tests(humaneval_program(item, text))
    reason = '' if passed else (r['status'] + ': ' + (r['stderr'].strip().split('\n') or [''])[-1])[:160]
    return dict(ok=passed, reason=reason, lenient_ok=None, sandbox=dict(status=r['status'], seconds=r['seconds'], peak_mb=r['peak_mb']))


def grade_ifeval(item, text):
    e = ifeval_checks.evaluate(item, text)
    ok = all(e['strict'])
    failed = [i for i, f in zip(item['instruction_id_list'], e['strict']) if not f]
    return dict(ok=ok, reason='' if ok else 'not followed: ' + ', '.join(failed), lenient_ok=all(e['loose']),
                strict=e['strict'], loose=e['loose'])


GRADERS = {'gsm8k': grade_gsm8k, 'mmlu_pro': grade_mmlu_pro, 'humaneval': grade_humaneval, 'ifeval': grade_ifeval}


def grade(name, item, content, finish_reason):
    """Grades one answer. status: 'correct', 'wrong', or 'length' (hit the output limit and did not pass).
    An answer that hit the limit but still passes counts as correct and is flagged truncated."""
    g = GRADERS[name](item, answer_text(content))
    truncated = finish_reason == 'length'
    g['truncated'] = truncated
    g['status'] = 'correct' if g['ok'] else ('length' if truncated else 'wrong')
    if finish_reason not in ('stop', 'length') and not g['ok']:
        g['reason'] = ('finish_reason %r; ' % finish_reason + g['reason']).strip('; ')
    g['grader'] = GRADER_VERSION
    return g
