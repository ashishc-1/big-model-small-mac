"""IFEval instruction checks, ported to the Python standard library.

Ported from google-research/instruction_following_eval (instructions.py, instructions_util.py, evaluation_lib.py,
Apache License 2.0, Copyright The Google Research Authors). The reference source that this was ported from is kept as
text in data/ifeval_reference_src/ and is never imported or run.

20 of the 25 instruction types of the data set are ported line for line. The other 5 need third-party packages and
are NOT implemented; prompts that contain one of them are left out of the benchmark subset:

  language:response_language          needs langdetect (statistical language detection)
  change_case:english_capital         needs langdetect (the check is isupper() AND detected language == "en")
  change_case:english_lowercase       needs langdetect (islower() AND detected language == "en")
  length_constraints:number_sentences needs nltk's trained punkt sentence tokenizer
  change_case:capital_word_frequency  needs nltk.word_tokenize (Treebank tokenizer + punkt)
"""
import collections
import json
import re

LESS, AT_LEAST = 'less than', 'at least'
UNSUPPORTED = ('language:response_language', 'change_case:english_capital', 'change_case:english_lowercase',
               'length_constraints:number_sentences', 'change_case:capital_word_frequency')


def _relation(n, relation, threshold):
    if relation == LESS: return n < threshold
    if relation == AT_LEAST: return n >= threshold
    raise ValueError('relation %r' % (relation,))


def _need(kw, *names):
    """The reference draws a random value when an argument is missing. A random check cannot be reproduced, so refuse."""
    for n in names:
        if kw.get(n) is None: raise ValueError('argument %r missing' % n)
    return [kw[n] for n in names]


def keywords_existence(v, kw):
    (keywords,) = _need(kw, 'keywords')
    return all(re.search(k, v, flags=re.IGNORECASE) for k in keywords)


def keywords_frequency(v, kw):
    keyword, frequency, relation = _need(kw, 'keyword', 'frequency', 'relation')
    return _relation(len(re.findall(keyword.strip(), v, flags=re.IGNORECASE)), relation, frequency)


def keywords_forbidden_words(v, kw):
    (words,) = _need(kw, 'forbidden_words')
    return not any(re.search(r'\b' + w + r'\b', v, flags=re.IGNORECASE) for w in words)


def keywords_letter_frequency(v, kw):
    letter, frequency, relation = _need(kw, 'letter', 'let_frequency', 'let_relation')
    if len(letter) != 1 or not ('a' <= letter.lower() <= 'z'): raise ValueError('letter %r' % letter)
    n = collections.Counter(v.lower())[letter.strip().lower()]
    if relation not in (LESS, AT_LEAST): raise ValueError('relation %r' % (relation,))
    return n < frequency if relation == LESS else n >= frequency


def length_number_paragraphs(v, kw):
    (num,) = _need(kw, 'num_paragraphs')
    paragraphs = re.split(r'\s?\*\*\*\s?', v)
    n = len(paragraphs)
    for i, p in enumerate(paragraphs):
        if not p.strip():
            if i == 0 or i == len(paragraphs) - 1: n -= 1
            else: return False
    return n == num


def count_words(text):
    """nltk.tokenize.RegexpTokenizer(r"\\w+") is re.findall(r"\\w+") with UNICODE | MULTILINE | DOTALL."""
    return len(re.findall(r'\w+', text))


def length_number_words(v, kw):
    num, relation = _need(kw, 'num_words', 'relation')
    return _relation(count_words(v), relation, num)


def length_nth_paragraph_first_word(v, kw):
    num, nth, first = _need(kw, 'num_paragraphs', 'nth_paragraph', 'first_word')
    if nth <= 0 or nth > num: raise ValueError('nth_paragraph out of range')  # the reference draws a random one here
    first = first.lower()
    paragraphs = re.split(r'\n\n', v)
    n = len(paragraphs)
    for p in paragraphs:
        if not p.strip(): n -= 1
    if nth <= n:
        paragraph = paragraphs[nth - 1].strip()
        if not paragraph: return False
    else:
        return False
    word = paragraph.split()[0].strip().lstrip("'").lstrip('"')
    got = ''
    for ch in word:
        if ch in {'.', ',', '?', '!', "'", '"'}: break
        got += ch.lower()
    return n == num and got == first


def content_number_placeholders(v, kw):
    (num,) = _need(kw, 'num_placeholders')
    return len(re.findall(r'\[.*?\]', v)) >= num


def content_postscript(v, kw):
    (marker,) = _need(kw, 'postscript_marker')
    marker = marker.strip()
    v = v.lower()
    if marker == 'P.P.S': pat = r'\s*p\.\s?p\.\s?s.*$'
    elif marker == 'P.S.': pat = r'\s*p\.\s?s\..*$'
    else: pat = r'\s*' + marker.lower() + r'.*$'
    return bool(re.findall(pat, v, flags=re.MULTILINE))


def format_number_bullet_lists(v, kw):
    (num,) = _need(kw, 'num_bullets')
    a = re.findall(r'^\s*\*[^\*].*$', v, flags=re.MULTILINE)
    b = re.findall(r'^\s*-.*$', v, flags=re.MULTILINE)
    return len(a) + len(b) == num


def format_constrained_response(v, kw):
    v = v.strip()
    return any(o in v for o in ('My answer is yes.', 'My answer is no.', 'My answer is maybe.'))


def format_number_highlighted_sections(v, kw):
    (num,) = _need(kw, 'num_highlights')
    n = 0
    for h in re.findall(r'\*[^\n\*]*\*', v):
        if h.strip('*').strip(): n += 1
    for h in re.findall(r'\*\*[^\n\*]*\*\*', v):
        if h.removeprefix('**').removesuffix('**').strip(): n += 1
    return n >= num


def format_multiple_sections(v, kw):
    splitter, num = _need(kw, 'section_spliter', 'num_sections')
    sections = re.split(r'\s?' + splitter.strip() + r'\s?\d+\s?', v)
    return len(sections) - 1 >= num


def format_json(v, kw):
    v = (v.strip().removeprefix('```json').removeprefix('```Json').removeprefix('```JSON').removeprefix('```')
         .removesuffix('```').strip())
    try: json.loads(v)
    except ValueError: return False
    return True


def format_title(v, kw):
    return any(t.lstrip('<').rstrip('>').strip() for t in re.findall(r'<<[^\n]+>>', v))


def combination_two_responses(v, kw):
    valid = []
    parts = v.split('******')
    for i, r in enumerate(parts):
        if not r.strip():
            if i != 0 and i != len(parts) - 1: return False
        else:
            valid.append(r)
    return len(valid) == 2 and valid[0].strip() != valid[1].strip()


def combination_repeat_prompt(v, kw):
    (p,) = _need(kw, 'prompt_to_repeat')
    return v.strip().lower().startswith(p.strip().lower())


def startend_end_checker(v, kw):
    (end,) = _need(kw, 'end_phrase')
    return v.strip().strip('"').lower().endswith(end.strip().lower())


def startend_quotation(v, kw):
    v = v.strip()
    return len(v) > 1 and v[0] == '"' and v[-1] == '"'


def punctuation_no_comma(v, kw):
    return not re.search(r'\,', v)


CHECKS = {
    'keywords:existence': keywords_existence,
    'keywords:frequency': keywords_frequency,
    'keywords:forbidden_words': keywords_forbidden_words,
    'keywords:letter_frequency': keywords_letter_frequency,
    'length_constraints:number_paragraphs': length_number_paragraphs,
    'length_constraints:number_words': length_number_words,
    'length_constraints:nth_paragraph_first_word': length_nth_paragraph_first_word,
    'detectable_content:number_placeholders': content_number_placeholders,
    'detectable_content:postscript': content_postscript,
    'detectable_format:number_bullet_lists': format_number_bullet_lists,
    'detectable_format:constrained_response': format_constrained_response,
    'detectable_format:number_highlighted_sections': format_number_highlighted_sections,
    'detectable_format:multiple_sections': format_multiple_sections,
    'detectable_format:json_format': format_json,
    'detectable_format:title': format_title,
    'combination:two_responses': combination_two_responses,
    'combination:repeat_prompt': combination_repeat_prompt,
    'startend:end_checker': startend_end_checker,
    'startend:quotation': startend_quotation,
    'punctuation:no_comma': punctuation_no_comma,
}


def supported(item):
    """True if every instruction of this data set row can be checked exactly (ported type, all arguments present)."""
    try:
        for iid, kw in zip(item['instruction_id_list'], item['kwargs']):
            if iid not in CHECKS: return False
            CHECKS[iid]('probe text', {k: v for k, v in kw.items() if v is not None})
    except ValueError:
        return False
    return True


def _variants(response):
    """The 8 relaxed forms of evaluation_lib.test_instruction_following_loose."""
    r = response.split('\n')
    first, last, both = '\n'.join(r[1:]).strip(), '\n'.join(r[:-1]).strip(), '\n'.join(r[1:-1]).strip()
    return [response, response.replace('*', ''), first, last, both,
            first.replace('*', ''), last.replace('*', ''), both.replace('*', '')]


def evaluate(item, response):
    """Returns {'strict': [bool per instruction], 'loose': [bool per instruction]} like the reference evaluation."""
    strict, loose = [], []
    variants = _variants(response)
    for iid, kw in zip(item['instruction_id_list'], item['kwargs']):
        kw = {k: v for k, v in kw.items() if v is not None}
        check = CHECKS[iid]
        strict.append(bool(response.strip() and check(response, kw)))
        loose.append(any(bool(r.strip() and check(r, kw)) for r in variants))
    return {'strict': strict, 'loose': loose}
