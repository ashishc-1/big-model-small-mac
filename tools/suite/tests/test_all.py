#!/usr/bin/env python3
"""Tests of the graders, the sandbox, the statistics, the runner (against tests/fake_server.py) and the compare tool.
No model and no GPU are needed.   python3 tests/test_all.py        (about a minute; -v for names)
"""
import contextlib
import io
import json
import os
import random
import shutil
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import bench
import ifeval_checks as ic
import sandbox
import stats
import tasks
from fake_server import FakeServer


class Stats(unittest.TestCase):
    def test_mcnemar(self):
        self.assertEqual(stats.mcnemar_exact(0, 0), 1.0)
        self.assertEqual(stats.mcnemar_exact(5, 5), 1.0)
        self.assertAlmostEqual(stats.mcnemar_exact(0, 6), 2 / 64)
        self.assertAlmostEqual(stats.mcnemar_exact(10, 2), 2 * (1 + 12 + 66) / 4096)  # 0.0386
        self.assertAlmostEqual(stats.mcnemar_exact(2, 10), stats.mcnemar_exact(10, 2))

    def test_wilson(self):
        lo, hi = stats.wilson(5, 10)
        self.assertAlmostEqual(lo, 0.2366, places=4); self.assertAlmostEqual(hi, 0.7634, places=4)
        self.assertEqual(stats.wilson(0, 10)[0], 0.0)

    def test_paired_interval(self):
        d, lo, hi = stats.paired_diff_ci(60, 5, 15, 20)
        self.assertAlmostEqual(d, 0.10); self.assertTrue(lo < d < hi and lo > 0)
        d2, lo2, hi2 = stats.paired_diff_ci(60, 15, 5, 20)  # swapping A and B mirrors the interval
        self.assertAlmostEqual(d2, -d); self.assertAlmostEqual(lo2, -hi); self.assertAlmostEqual(hi2, -lo)
        d, lo, hi = stats.paired_diff_ci(50, 0, 0, 50)  # no discordant pair: still a non-zero width
        self.assertTrue(lo < 0 < hi)
        # large sample: close to the usual Wald interval
        b, c, n = 300, 200, 5000
        d, lo, hi = stats.paired_diff_ci(3000, c, b, n - 3000 - b - c)
        se = ((b + c) - (b - c) ** 2 / n) ** 0.5 / n
        self.assertAlmostEqual(lo, d - 1.96 * se, places=3); self.assertAlmostEqual(hi, d + 1.96 * se, places=3)

    def test_paired_interval_coverage(self):
        rng, n, hit, sims = random.Random(1), 120, 0, 1500
        probs = [0.70, 0.04, 0.10, 0.16]  # both, a_only, b_only, neither -> true diff +0.06
        for _ in range(sims):
            c = [0, 0, 0, 0]
            for _ in range(n): c[rng.choices(range(4), probs)[0]] += 1
            _, lo, hi = stats.paired_diff_ci(*c)
            hit += lo <= 0.06 <= hi
        self.assertTrue(0.93 <= hit / sims <= 0.985, hit / sims)

    def test_power(self):
        self.assertLess(stats.mcnemar_power(280, 0.10, 0.0), 0.05 + 1e-9)  # size of the exact test
        self.assertGreater(stats.mcnemar_power(280, 0.10, 0.08), stats.mcnemar_power(280, 0.10, 0.04))
        d = stats.min_detectable_diff(280, 0.10)
        self.assertTrue(0.04 < d < 0.07)
        self.assertGreaterEqual(stats.mcnemar_power(280, 0.10, d), 0.8)
        self.assertIsNone(stats.min_detectable_diff(20, 0.10))
        # simulation check of the exact power
        rng, rej, sims = random.Random(2), 0, 3000
        for _ in range(sims):
            b = c = 0
            for _ in range(100):
                u = rng.random()
                if u < 0.15: b += 1          # A only (lost in B)
                elif u < 0.20: c += 1        # B only
            rej += stats.mcnemar_exact(b, c) <= 0.05
        self.assertAlmostEqual(rej / sims, stats.mcnemar_power(100, 0.20, 0.10), delta=0.03)


class Data(unittest.TestCase):
    def test_files_and_sizes(self):
        self.assertEqual(len(tasks.load('gsm8k')), 1319)
        self.assertEqual(len(tasks.load('humaneval')), 164)
        self.assertEqual(len(tasks.load('ifeval')), 541)
        self.assertEqual(len(tasks.load('mmlu_pro')), 12032)

    def test_sha256_is_checked(self):
        s = tasks.sources()
        for f in s['files']:
            self.assertEqual(len(f['sha256']), 64); self.assertTrue(f['url'].startswith('https://')); self.assertTrue(f['license'])

    def test_mmlu_pro_parquet(self):
        m = tasks.load('mmlu_pro')
        self.assertEqual(len({r['category'] for r in m.values()}), 14)
        for r in m.values():
            self.assertTrue(3 <= len(r['options']) <= 10)
            self.assertEqual(tasks.LETTERS[r['answer_index']], r['answer'])
            self.assertTrue(all(isinstance(o, str) and o for o in r['options']))

    def test_subsets_frozen(self):
        s = tasks.subsets()
        for name in tasks.SETS:
            self.assertEqual(tasks.build_order(name), s['order'][name], name)
            self.assertEqual(len(set(s['order'][name])), len(s['order'][name]))
        q, f = tasks.tier_ids('quick'), tasks.tier_ids('full')
        for name in tasks.SETS:
            self.assertEqual(f[name][:len(q[name])], q[name])
            self.assertEqual(len(f[name]), tasks.TIERS['full'][name])
        m = tasks.load('mmlu_pro')
        self.assertEqual(len({m[i]['category'] for i in q['mmlu_pro']}), 14)
        i = tasks.load('ifeval')
        self.assertTrue(all(tasks.ifeval_in_pool(i[k]) for k in s['order']['ifeval']))


class Gsm8k(unittest.TestCase):
    def g(self, text, gold='18'): return tasks.grade_gsm8k({'gold': gold}, text)

    def test_correct(self):
        for t in ('6 + 12 = 18\nANSWER: 18', '**ANSWER:** $18.00', 'ANSWER: 18 dollars', 'ANSWER: \\boxed{18}',
                  'answer: 18.', 'So.\nANSWER:\n18', 'ANSWER: 17\nwait, no.\nANSWER: 18', 'ANSWER: 18 (that is 18 eggs)'):
            self.assertTrue(self.g(t)['ok'], t)
        self.assertTrue(self.g('ANSWER: 1,234', '1234')['ok'])
        self.assertTrue(self.g('ANSWER: \u221212', '-12')['ok'])

    def test_wrong(self):
        for t in ('ANSWER: 19', 'ANSWER: 180', 'ANSWER: -18', 'ANSWER: 18.5', 'ANSWER: 18 or 19', 'ANSWER: 9 + 9 = 18',
                  'The total is 18.', '', 'ANSWER: eighteen', 'ANSWER: 18\nANSWER: 20', 'ANSWER: 1,8'):
            self.assertFalse(self.g(t)['ok'], t)
        self.assertTrue(self.g('The total is 18.')['lenient_ok'])   # lenient sees it, strict does not
        self.assertFalse(self.g('The total is 19.')['lenient_ok'])

    def test_every_gold(self):
        for qid, item in tasks.load('gsm8k').items():
            self.assertTrue(tasks.grade_gsm8k(item, 'x\nANSWER: %s' % item['gold'])['ok'], qid)
            self.assertFalse(tasks.grade_gsm8k(item, 'x\nANSWER: %d' % (int(item['gold']) + 1))['ok'], qid)

    def test_length_is_not_wrong(self):
        item = {'gold': '18'}
        self.assertEqual(tasks.grade('gsm8k', item, 'First, 6 + 12', 'length')['status'], 'length')
        self.assertEqual(tasks.grade('gsm8k', item, 'ANSWER: 19', 'stop')['status'], 'wrong')
        g = tasks.grade('gsm8k', item, 'ANSWER: 18\nand so', 'length')
        self.assertEqual((g['status'], g['truncated']), ('correct', True))
        self.assertEqual(tasks.grade('gsm8k', item, '<think>18?</think>\nANSWER: 18', 'stop')['status'], 'correct')
        self.assertEqual(tasks.grade('gsm8k', item, '<think>ANSWER: 18', 'length')['status'], 'length')


class MmluPro(unittest.TestCase):
    item = {'options': ['w', 'x', 'y', 'z'], 'answer': 'C', 'answer_index': 2, 'category': 'other', 'question': 'q'}

    def test_correct(self):
        for t in ('ANSWER: C', 'Because.\n**ANSWER: C**', 'ANSWER: (C)', 'answer: C.', 'ANSWER: \\boxed{C}', 'ANSWER: A\nno\nANSWER: C'):
            self.assertTrue(tasks.grade_mmlu_pro(self.item, t)['ok'], t)

    def test_wrong(self):
        for t in ('ANSWER: B', 'ANSWER: C or D', 'ANSWER: C. y', 'The answer is C', 'ANSWER: E', 'ANSWER: c', '', 'ANSWER: C\nANSWER: D'):
            self.assertFalse(tasks.grade_mmlu_pro(self.item, t)['ok'], t)
        self.assertTrue(tasks.grade_mmlu_pro(self.item, 'The answer is C')['lenient_ok'])
        self.assertTrue(tasks.grade_mmlu_pro(self.item, 'ANSWER: C. y')['lenient_ok'])

    def test_every_gold_in_tier(self):
        m = tasks.load('mmlu_pro')
        for qid in tasks.subsets()['order']['mmlu_pro']:
            it = m[qid]
            self.assertTrue(tasks.grade_mmlu_pro(it, 'ANSWER: ' + it['answer'])['ok'])
            other = tasks.LETTERS[(it['answer_index'] + 1) % len(it['options'])]
            self.assertFalse(tasks.grade_mmlu_pro(it, 'ANSWER: ' + other)['ok'])
            self.assertIn('\n%s. ' % it['answer'], tasks.prompt('mmlu_pro', it))


class Sandbox(unittest.TestCase):
    def test_ok_and_fail(self):
        self.assertEqual(sandbox.run_python('print(1 + 1)')['stdout'].strip(), '2')
        self.assertEqual(sandbox.run_python('raise SystemExit(3)')['status'], 'fail')
        self.assertFalse(sandbox.run_tests('import sys\nsys.exit(0)')[0])   # exits cleanly before the marker
        self.assertTrue(sandbox.run_tests('x = 1')[0])

    def test_no_network(self):
        r = sandbox.run_python('import socket\nsocket.create_connection(("127.0.0.1", 9), timeout=2)')
        self.assertEqual(r['status'], 'fail'); self.assertIn('PermissionError', r['stderr'])
        r = sandbox.run_python('import socket\nsocket.getaddrinfo("example.com", 80)\nsocket.create_connection(("93.184.216.34", 80), timeout=2)')
        self.assertEqual(r['status'], 'fail')

    def test_no_write(self):
        for path in ('x.txt', '/private/tmp/bench_sbx_should_not_exist', os.path.join(tempfile.gettempdir(), 'bench_sbx_no')):
            r = sandbox.run_python('open(%r, "w").write("x")' % path)
            self.assertEqual(r['status'], 'fail', path); self.assertIn('PermissionError', r['stderr'])
            self.assertFalse(os.path.exists(path))
        r = sandbox.run_python('import os\nos.remove(__file__)')
        self.assertEqual(r['status'], 'fail')

    def test_no_users(self):
        for code in ('import os\nprint(os.listdir("/Users"))', 'print(open(%r).read()[:10])' % os.path.abspath(__file__)
                     if os.path.abspath(__file__).startswith('/Users') else 'import os\nprint(os.listdir(os.path.expanduser("~")))'):
            r = sandbox.run_python(code)
            self.assertEqual(r['status'], 'fail', code)

    def test_no_processes(self):
        r = sandbox.run_python('import subprocess\nprint(subprocess.run(["/bin/echo", "hi"], capture_output=True).stdout)')
        self.assertEqual(r['status'], 'fail')
        r = sandbox.run_python('import os\nos.fork()')
        self.assertEqual(r['status'], 'fail')

    def test_time_limit(self):
        r = sandbox.run_python('while True: pass', timeout=1.5)
        self.assertEqual(r['status'], 'timeout'); self.assertLess(r['seconds'], 4)
        r = sandbox.run_python('import time\ntime.sleep(30)', timeout=1.0)
        self.assertEqual(r['status'], 'timeout')

    def test_memory_limit(self):
        r = sandbox.run_python('x = []\nwhile True: x.append(b"y" * (20 << 20))', timeout=20, mem_mb=200)
        self.assertEqual(r['status'], 'memory'); self.assertLess(r['peak_mb'], 400)

    def test_output_limit(self):
        r = sandbox.run_python('while True: print("x" * 1000)', timeout=10, out_bytes=1 << 16)
        self.assertIn(r['status'], ('output', 'fail')); self.assertNotEqual(r['status'], 'ok')


class HumanEval(unittest.TestCase):
    def test_canonical_all_pass(self):
        """Every canonical solution passes, given as a full function in a code block, as a bare body, and as plain text."""
        for i, (tid, it) in enumerate(tasks.load('humaneval').items()):
            full = 'Here is the function.\n\n```python\n%s%s\n```\n' % (it['prompt'], it['canonical_solution'])
            self.assertTrue(tasks.grade_humaneval(it, full)['ok'], tid)
            if i % 4 == 0:
                self.assertTrue(tasks.grade_humaneval(it, '```python\n%s\n```' % it['canonical_solution'])['ok'], tid + ' body')
                self.assertTrue(tasks.grade_humaneval(it, it['prompt'] + it['canonical_solution'])['ok'], tid + ' plain')

    def test_stub_all_fail(self):
        """A function that returns nothing fails every task."""
        for tid, it in tasks.load('humaneval').items():
            g = tasks.grade_humaneval(it, '```python\n    pass\n```')
            self.assertFalse(g['ok'], tid)

    def test_known_wrong(self):
        it = tasks.load('humaneval')['HumanEval/0']
        wrong = it['prompt'] + '    numbers = sorted(numbers)\n    return any(b - a <= threshold for a, b in zip(numbers, numbers[1:]))\n'
        right = it['prompt'] + '    numbers = sorted(numbers)\n    return any(b - a < threshold for a, b in zip(numbers, numbers[1:]))\n'
        self.assertTrue(tasks.grade_humaneval(it, '```python\n%s```' % right)['ok'])
        g = tasks.grade_humaneval(it, '```python\n%s```' % wrong.replace('<= threshold', '< threshold / 100'))
        self.assertFalse(g['ok']); self.assertIn('AssertionError', g['reason'])
        self.assertFalse(tasks.grade_humaneval(it, '```python\ndef has_close_elements(numbers, threshold):\n    return True\n```')['ok'])
        self.assertFalse(tasks.grade_humaneval(it, '```python\ndef has_close_elements(numbers, threshold)\n    return\n```')['ok'])  # syntax error
        self.assertFalse(tasks.grade_humaneval(it, '')['ok'])

    def test_extraction(self):
        it = tasks.load('humaneval')['HumanEval/0']
        sol = it['prompt'] + it['canonical_solution']
        two = 'Solution:\n```python\n%s\n```\nExample:\n```python\nprint(has_close_elements([1.0, 2.0], 0.5))  # a long line that is longer than nothing at all\n```' % sol
        self.assertIn('for idx, elem in enumerate', tasks.extract_code(two, 'has_close_elements'))
        self.assertTrue(tasks.grade_humaneval(it, two)['ok'])
        cut = '```python\n' + sol[:len(sol) - 40]   # stopped by the output limit inside the block
        g = tasks.grade('humaneval', it, cut, 'length')
        self.assertEqual(g['status'], 'length')
        self.assertEqual(tasks.grade('humaneval', it, '```python\n%s\n```' % sol, 'stop')['status'], 'correct')
        # a full function without the typing import still runs, because the prompt comes first
        own = '```python\ndef has_close_elements(numbers: List[float], threshold: float) -> bool:\n    return any(abs(a - b) < threshold for i, a in enumerate(numbers) for b in numbers[i + 1:])\n```'
        self.assertTrue(tasks.grade_humaneval(it, own)['ok'])

    def test_model_code_cannot_touch_the_machine(self):
        it = tasks.load('humaneval')['HumanEval/0']
        marker = '/private/tmp/bench_he_should_not_exist'
        bad = '```python\ndef has_close_elements(numbers, threshold):\n    open(%r, "w").write("x")\n    return False\n```' % marker
        self.assertFalse(tasks.grade_humaneval(it, bad)['ok']); self.assertFalse(os.path.exists(marker))


class IFEval(unittest.TestCase):
    CASES = [  # instruction id, arguments, a response that follows it, a response that does not
        ('keywords:existence', {'keywords': ['apple', 'river']}, 'An Apple by the river.', 'An apple.'),
        ('keywords:frequency', {'keyword': 'cat', 'frequency': 2, 'relation': 'at least'}, 'cat and Cat', 'one cat'),
        ('keywords:frequency', {'keyword': 'cat', 'frequency': 2, 'relation': 'less than'}, 'one cat', 'cat and Cat'),
        ('keywords:forbidden_words', {'forbidden_words': ['bad']}, 'badly done', 'This is BAD.'),
        ('keywords:letter_frequency', {'letter': 'e', 'let_frequency': 3, 'let_relation': 'at least'}, 'EeE', 'ee'),
        ('keywords:letter_frequency', {'letter': 'e', 'let_frequency': 3, 'let_relation': 'less than'}, 'ee', 'eee'),
        ('length_constraints:number_paragraphs', {'num_paragraphs': 2}, 'one\n***\ntwo', 'one\n***\ntwo\n***\nthree'),
        ('length_constraints:number_paragraphs', {'num_paragraphs': 2}, '***\none\n***\ntwo\n***', 'one\n***\n***\ntwo'),
        ('length_constraints:number_words', {'num_words': 5, 'relation': 'at least'}, 'a b c d e', 'a b c d'),
        ('length_constraints:number_words', {'num_words': 5, 'relation': 'less than'}, "it's fine", 'a b c d e'),
        ('length_constraints:nth_paragraph_first_word', {'num_paragraphs': 2, 'nth_paragraph': 2, 'first_word': 'Hello'},
         'First one.\n\n"Hello, world."', 'First one.\n\nGoodbye.'),
        ('length_constraints:nth_paragraph_first_word', {'num_paragraphs': 2, 'nth_paragraph': 2, 'first_word': 'hello'},
         'A\n\nhello there', 'A\n\nhello\n\nC'),
        ('detectable_content:number_placeholders', {'num_placeholders': 2}, '[name] at [address]', '[name] only'),
        ('detectable_content:postscript', {'postscript_marker': 'P.S.'}, 'Text\nP.S. bye', 'Text. PS bye'),
        ('detectable_content:postscript', {'postscript_marker': 'P.P.S'}, 'Text\nP.P.S more', 'Text\nP.S. more'),
        ('detectable_format:number_bullet_lists', {'num_bullets': 2}, '* one\n* two', '* one\n* two\n* three'),
        ('detectable_format:number_bullet_lists', {'num_bullets': 2}, 'List:\n- a\n- b', '**bold** line\n* one'),
        ('detectable_format:constrained_response', {}, 'Well. My answer is yes.', 'Yes.'),
        ('detectable_format:number_highlighted_sections', {'num_highlights': 2}, '*one* and *two*', '*one* and * *'),
        ('detectable_format:number_highlighted_sections', {'num_highlights': 2}, '**one** then **two**', '**one**\nplain'),
        ('detectable_format:multiple_sections', {'section_spliter': 'Section', 'num_sections': 2}, 'Section 1\nfoo\nSection 2\nbar', 'Section 1\nfoo'),
        ('detectable_format:json_format', {}, '```json\n{"a": [1, 2]}\n```', 'Here: {"a": 1}'),
        ('detectable_format:json_format', {}, '{"a": 1}', '```\n{"a": 1,}\n```'),
        ('detectable_format:title', {}, '<<My Title>>\ntext', '<< >>\ntext'),
        ('combination:two_responses', {}, 'one ****** two', 'one ****** one'),
        ('combination:two_responses', {}, '******\none\n******\ntwo', 'one ****** ****** two'),
        ('combination:repeat_prompt', {'prompt_to_repeat': 'Say hi'}, 'say hi\nHi!', 'Sure! Say hi'),
        ('startend:end_checker', {'end_phrase': 'Any other questions?'}, 'Done. Any other questions?', 'Any other questions? Bye'),
        ('startend:quotation', {}, '"hello"', 'hello"'),
        ('punctuation:no_comma', {}, 'no commas here', 'a, b'),
    ]

    def test_every_check(self):
        seen = set()
        for iid, kw, good, bad in self.CASES:
            item = {'instruction_id_list': [iid], 'kwargs': [kw]}
            self.assertEqual(ic.evaluate(item, good)['strict'], [True], (iid, good))
            self.assertEqual(ic.evaluate(item, bad)['strict'], [False], (iid, bad))
            seen.add(iid)
        self.assertEqual(seen, set(ic.CHECKS))   # every ported check has a correct and a wrong case

    def test_empty_response_fails(self):
        item = {'instruction_id_list': ['punctuation:no_comma'], 'kwargs': [{}]}
        self.assertEqual(ic.evaluate(item, '  \n')['strict'], [False])

    def test_loose(self):
        item = {'instruction_id_list': ['startend:quotation', 'punctuation:no_comma'], 'kwargs': [{}, {}]}
        e = ic.evaluate(item, 'Here you go:\n"quoted text"')
        self.assertEqual(e['strict'], [False, True]); self.assertEqual(e['loose'], [True, True])
        item = {'instruction_id_list': ['detectable_format:title'], 'kwargs': [{}]}
        self.assertEqual(ic.evaluate(item, 'no title')['loose'], [False])

    def test_grade_combines_instructions(self):
        item = {'instruction_id_list': ['startend:quotation', 'punctuation:no_comma'], 'kwargs': [{}, {}]}
        self.assertTrue(tasks.grade_ifeval(item, '"all good"')['ok'])
        g = tasks.grade_ifeval(item, '"one, two"')
        self.assertFalse(g['ok']); self.assertIn('no_comma', g['reason']); self.assertEqual(g['strict'], [True, False])

    def test_left_out(self):
        rows = tasks.load('ifeval')
        types = {i for r in rows.values() for i in r['instruction_id_list']}
        self.assertEqual(types - set(ic.CHECKS), set(ic.UNSUPPORTED))
        pool = [k for k, r in rows.items() if tasks.ifeval_in_pool(r)]
        self.assertEqual(len(pool), 382)
        for k in pool:  # every pooled prompt can be graded without an error
            ic.evaluate(rows[k], 'Some text.\n\n* point\n\nP.S. end')
            ic.evaluate(rows[k], rows[k]['prompt'])
        self.assertFalse(ic.supported(rows['1129']))  # letter "!" makes the reference draw a random letter

    def test_data_null_arguments(self):
        item = {'instruction_id_list': ['detectable_format:title'], 'kwargs': [{'num_words': None, 'relation': None}]}
        self.assertEqual(ic.evaluate(item, '<<t>>')['strict'], [True])


# ---------------------------------------------------------------- runner against the fake server
def make_oracle(ids, wrong=(), cut=(), think=False):
    """A responder that knows the right answers. `wrong`: (set, id) pairs answered wrongly; `cut`: pairs cut off."""
    table = {}
    for name, lst in ids.items():
        data = tasks.load(name)
        for qid in lst: table[tasks.prompt(name, data[qid])] = (name, qid, data[qid])

    def respond(body):
        name, qid, it = table[body['messages'][0]['content']]
        if name == 'gsm8k': text = 'Working.\nANSWER: %s' % (it['gold'] if (name, qid) not in wrong else int(it['gold']) + 1)
        elif name == 'mmlu_pro': text = 'ANSWER: %s' % (it['answer'] if (name, qid) not in wrong else tasks.LETTERS[(it['answer_index'] + 1) % len(it['options'])])
        elif name == 'humaneval': text = '```python\n%s%s\n```' % (it['prompt'], it['canonical_solution'] if (name, qid) not in wrong else '    pass\n')
        else: text = '"%s"' % it['prompt'].replace(',', '') if (name, qid) not in wrong else ''
        if (name, qid) in cut: return dict(content=text[:len(text) // 3].split('ANSWER')[0], finish_reason='length')
        return dict(content=text, finish_reason='stop', reasoning_content='thinking...' if think else None)
    return respond


def run_cli(*args):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = bench.main(list(args))
    return code, buf.getvalue()


def strip_times(recs):
    out = []
    for r in recs:
        r = {k: v for k, v in r.items() if k not in ('wall_s', 'ts')}
        r['grade'] = {k: v for k, v in r['grade'].items() if k != 'sandbox'}
        out.append(r)
    return out


class Runner(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ids = tasks.tier_ids('quick')
        cls.total = sum(map(len, cls.ids.values()))
        cls.tmp = tempfile.mkdtemp(prefix='bench_test_')

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_full_quick_run(self):
        srv = FakeServer(make_oracle(self.ids))
        try:
            code, out = run_cli('run', 'oracle', '--tier', 'quick', '--port', str(srv.port), '--out', self.tmp, '--note', 'fake')
        finally: srv.stop()
        self.assertEqual(code, 0, out)
        meta, recs = bench.read_results(os.path.join(self.tmp, 'oracle.jsonl'))
        self.assertEqual(len(recs), self.total); self.assertEqual(len(srv.requests), self.total)
        self.assertEqual(meta['server']['model'], ['fake-model'])
        for r in recs:
            if r['set'] != 'ifeval': self.assertEqual(r['grade']['status'], 'correct', (r['set'], r['id'], r['grade']))
            self.assertEqual(r['finish_reason'], 'stop'); self.assertTrue(r['content']); self.assertEqual(r['timings']['prompt_n'], 10)
            self.assertEqual(r['usage']['prompt_tokens'], 10)
        # the request carries the fixed seed, the temperature, the limit and the thinking switch, and nothing is streamed
        b = srv.requests[0]
        self.assertEqual((b['seed'], b['temperature'], b['stream'], b['cache_prompt']), (7, 0.0, False, False))
        self.assertEqual(b['chat_template_kwargs'], {'enable_thinking': False})
        self.assertEqual(b['max_tokens'], tasks.MAX_TOKENS['gsm8k'])
        self.assertEqual(len(b['messages']), 1)
        self.assertEqual([r['set'] for r in recs], [s for s in tasks.SETS for _ in self.ids[s]])   # fixed order
        self.assertIn('gsm8k', out); self.assertIn('accuracy', out)
        code, out = run_cli('report', os.path.join(self.tmp, 'oracle.jsonl'), '--regrade')
        self.assertEqual(code, 0); self.assertIn('0 verdicts changed', out)

    def test_thinking_and_sampling_options(self):
        srv = FakeServer(make_oracle(self.ids, think=True))
        try:
            code, out = run_cli('run', 'think', '--tier', 'quick', '--sets', 'gsm8k', '--n', 'gsm8k=3', '--think', 'on', '--sampling', 'card',
                                '--seed', '11', '--param', 'reasoning_effort=low', '--port', str(srv.port), '--out', self.tmp)
        finally: srv.stop()
        self.assertEqual(code, 0, out)
        b = srv.requests[0]
        self.assertEqual(b['chat_template_kwargs'], {'enable_thinking': True})
        self.assertEqual((b['seed'], b['temperature'], b['top_p'], b['top_k'], b['reasoning_effort']), (11, 1.0, 0.95, 20, 'low'))
        self.assertEqual(b['max_tokens'], tasks.MAX_TOKENS['gsm8k'] + 4096)
        meta, recs = bench.read_results(os.path.join(self.tmp, 'think.jsonl'))
        self.assertEqual(len(recs), 3); self.assertEqual(recs[0]['reasoning'], 'thinking...')

    def test_resume_after_every_question(self):
        """The server dies after k answers; the same command continues, and the result equals an uninterrupted run."""
        ref = FakeServer(make_oracle(self.ids, wrong={('gsm8k', self.ids['gsm8k'][1])}))
        try: code, _ = run_cli('run', 'ref', '--tier', 'quick', '--port', str(ref.port), '--out', self.tmp)
        finally: ref.stop()
        self.assertEqual(code, 0)
        path = os.path.join(self.tmp, 'resumed.jsonl')
        answered = 0
        for k in (1, 6, 23, 10, 10 ** 6):
            srv = FakeServer(make_oracle(self.ids, wrong={('gsm8k', self.ids['gsm8k'][1])}))
            srv.fail_after = k
            try: code, out = run_cli('run', 'resumed', '--tier', 'quick', '--port', str(srv.port), '--out', self.tmp, '--retries', '1', '--retry-wait', '0')
            finally: srv.stop()
            answered += len(srv.requests)
            _, recs = bench.read_results(path)
            self.assertEqual(len(recs), answered)             # every answer is on disk when the run stops
            if k < 10 ** 6:
                self.assertEqual(code, 3); self.assertIn('run the same command again', out)
        self.assertEqual(code, 0)
        self.assertEqual(answered, self.total)                 # no question was asked twice
        _, a = bench.read_results(os.path.join(self.tmp, 'ref.jsonl'))
        _, b = bench.read_results(path)
        self.assertEqual(strip_times(a), strip_times(b))

    def test_cut_off_line_and_changed_settings(self):
        srv = FakeServer(make_oracle(self.ids))
        try:
            args = ['run', 'cut', '--tier', 'quick', '--sets', 'gsm8k', '--port', str(srv.port), '--out', self.tmp]
            self.assertEqual(run_cli(*args)[0], 0)
            path = os.path.join(self.tmp, 'cut.jsonl')
            with open(path, 'rb') as f: data = f.read()
            with open(path, 'wb') as f: f.write(data[:len(data) - 150])      # a crash in the middle of writing the last record
            n0 = len(srv.requests)
            code, out = run_cli(*args)
            self.assertEqual(code, 0); self.assertEqual(len(srv.requests), n0 + 1)   # only the lost answer is asked again
            _, recs = bench.read_results(path)
            self.assertEqual([r['id'] for r in recs], self.ids['gsm8k'])
            with open(path, encoding='utf-8') as f:
                for line in f: json.loads(line)
            with self.assertRaises(SystemExit) as e: run_cli(*(args + ['--seed', '8']))    # other settings, same label
            self.assertIn('other settings', str(e.exception))
        finally: srv.stop()

    def test_retry_and_refusals(self):
        srv = FakeServer(make_oracle(self.ids)); srv.fail_once = {2}
        try:
            code, out = run_cli('run', 'retry', '--tier', 'quick', '--sets', 'gsm8k', '--n', 'gsm8k=4', '--port', str(srv.port),
                                '--out', self.tmp, '--retry-wait', '0')
        finally: srv.stop()
        self.assertEqual(code, 0); self.assertIn('trying again', out)
        self.assertEqual(len(bench.read_results(os.path.join(self.tmp, 'retry.jsonl'))[1]), 4)
        with self.assertRaises(SystemExit): run_cli('run', 'x', '--host', 'example.com', '--out', self.tmp)
        code, out = run_cli('run', 'noserver', '--tier', 'quick', '--port', '9', '--out', self.tmp, '--retries', '0')
        self.assertEqual(code, 3)

    def test_length_wrong_and_compare(self):
        g, m, h, i = (self.ids[s] for s in tasks.SETS)
        wrong_b = {('gsm8k', g[0]), ('gsm8k', g[1]), ('gsm8k', g[2]), ('humaneval', h[0]), ('mmlu_pro', m[3]), ('ifeval', i[0])}
        cut_b = {('mmlu_pro', m[0]), ('gsm8k', g[5])}
        wrong_a = {('humaneval', h[1]), ('gsm8k', g[0])}
        for label, wrong, cut in (('A', wrong_a, set()), ('B', wrong_b, cut_b)):
            srv = FakeServer(make_oracle(self.ids, wrong, cut))
            try: self.assertEqual(run_cli('run', label, '--tier', 'quick', '--port', str(srv.port), '--out', self.tmp)[0], 0)
            finally: srv.stop()
        pa, pb = os.path.join(self.tmp, 'A.jsonl'), os.path.join(self.tmp, 'B.jsonl')
        ma, ra = bench.read_results(pa); mb, rb = bench.read_results(pb)
        sb = bench.summarize(rb)
        self.assertEqual((sb['gsm8k']['wrong'], sb['gsm8k']['length']), (3, 1))      # cut-off answers are not counted as wrong
        self.assertEqual((sb['mmlu_pro']['wrong'], sb['mmlu_pro']['length']), (1, 1))
        self.assertEqual(sb['humaneval']['wrong'], 1)
        c = bench.compare(ma, ra, mb, rb)
        both, a_only, b_only, neither = c['sets']['gsm8k']['counts']
        self.assertEqual((a_only, b_only, neither), (3, 0, 1)); self.assertEqual(both, len(g) - 4)
        self.assertEqual(c['sets']['humaneval']['counts'][1:], (1, 1, 0))
        self.assertEqual(c['sets']['mmlu_pro']['counts'][1:], (2, 0, 0))
        self.assertEqual((c['sets']['mmlu_pro']['length_a'], c['sets']['mmlu_pro']['length_b']), (0, 1))
        self.assertEqual(c['sets']['mmlu_pro']['counts_no_length'][1:], (1, 0, 0))
        ia = sum(r['grade']['ok'] for r in ra if r['set'] == 'ifeval'); ib = sum(r['grade']['ok'] for r in rb if r['set'] == 'ifeval')
        a_only_all = 3 + 1 + 2 + (ia - ib)
        self.assertEqual(c['sets']['all']['counts'][1:3], (a_only_all, 1))
        self.assertAlmostEqual(c['sets']['all']['p'], stats.mcnemar_exact(a_only_all, 1))
        self.assertAlmostEqual(c['sets']['all']['diff'], (1 - a_only_all) / self.total)
        changed = {(x['set'], x['id']) for x in c['changed']}
        self.assertEqual(changed, (wrong_b | cut_b | wrong_a) - {('gsm8k', g[0])} - ({('ifeval', i[0])} if ia == ib else set()))
        self.assertEqual(c['config_differences'], [])
        code, out = run_cli('compare', pa, pb, '--json', os.path.join(self.tmp, 'cmp.json'))
        self.assertEqual(code, 0)
        for s in ('McNemar p', 'Questions that changed', 'A len', 'length', 'B - A'): self.assertIn(s, out)
        self.assertIn('%s' % g[5], out)
        with open(os.path.join(self.tmp, 'cmp.json')) as f: self.assertEqual(json.load(f)['n_common'], self.total)
        code, out = run_cli('compare', pa, pa)
        self.assertIn('Questions that changed (0)', out); self.assertIn('no significant difference', out)

    def test_plan(self):
        code, out = run_cli('plan')
        self.assertEqual(code, 0); self.assertIn('full all', out); self.assertIn('280', out)

    def test_compare_warns_on_other_settings(self):
        srv = FakeServer(make_oracle(self.ids))
        try:
            for label, seed in (('s1', '1'), ('s2', '2')):
                run_cli('run', label, '--tier', 'quick', '--sets', 'gsm8k', '--n', 'gsm8k=5', '--seed', seed, '--port', str(srv.port), '--out', self.tmp)
        finally: srv.stop()
        code, out = run_cli('compare', os.path.join(self.tmp, 's1.jsonl'), os.path.join(self.tmp, 's2.jsonl'))
        self.assertIn('WARNING: the runs differ in benchmark settings: seed', out)


if __name__ == '__main__':
    unittest.main()
