from __future__ import annotations
import os

import ast, contextlib, re, io, kk_score
from types import SimpleNamespace
import json, pathlib
class Grade:
    def __init__(self,reward,correct,answer_key):self.correct=correct
def last_tag(text: str, tag: str = 'answer') -> str | None:
    hits = re.findall(rf'<{tag}>(.*?)</{tag}>', text, re.S)
    return hits[-1].strip() if hits else None

def last_boxed_int(text: str) -> int | None:
    hits = re.findall(r'\\boxed\{\s*([+-]?\d[\d,]*)\s*\}', text)
    return int(hits[-1].replace(',', '')) if hits else None

def typed_literal(value):
    """Python equality conflates True with 1 and lists with tuples; compare types recursively."""
    if type(value) is dict:
        return (dict, frozenset((typed_literal(k), typed_literal(v)) for k, v in value.items()))
    if type(value) in (set, frozenset):
        return (type(value), frozenset(map(typed_literal, value)))
    if type(value) in (list, tuple):
        return (type(value), tuple(map(typed_literal, value)))
    return (type(value), value)

def extract_literal(text: str):
    s = last_tag(text)
    s = (s if s is not None else text).strip()
    if s.startswith('```'):
        s = s.strip('`')
        s = s[len('python'):] if s.startswith('python') else s
        s = s.strip()
    elif len(s) > 1 and s[0] == s[-1] == '`':
        s = s[1:-1].strip()
    return ast.literal_eval(s)

def grade_knights(self, task, response, prefix='<think>'):
    with contextlib.redirect_stdout(io.StringIO()):
        score = kk_score.compute_score('Assistant: ' + prefix + response, {'solution_text_format': task.gold})
        names = list(kk_score.parse_solution_text_format(task.gold))
        answer, _ = kk_score.extract_solution('Assistant: ' + prefix + response)
        parsed = kk_score.parse_model_answer(answer, names) if answer else None
    key = tuple(sorted(parsed.items())) if parsed else None
    return Grade(float(score), score == 3, key)

def grade_erdos(self, task, response):
    s = last_tag(response)
    s = s if s is not None else response.strip()
    value = int(s) if re.fullmatch(r'[+-]?\d+', s) else None
    ok = value is not None and value == int(task.gold)
    return Grade(float(ok), ok, value)

def grade_crux(self, task, response):
    try:
        value = typed_literal(extract_literal(response))
    except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
        return Grade(0.0, False, None)
    ok = value == typed_literal(ast.literal_eval(task.gold))
    return Grade(float(ok), ok, value)

def grade_omega6(self, task: Task, response: str) -> Grade:
    value = last_boxed_int(response)
    ok = value is not None and value == int(task.gold)
    return Grade(reward=float(ok), correct=ok, answer_key=value)

class Panel:
    def __init__(self,b):
        data=json.loads((pathlib.Path(os.environ['OCTO_PANELS'])/(b+'.json')).read_text())
        self.families=data['families']
        self.sets=data['sets']
        self.grade=lambda task,text:globals()['grade_'+b](self,task,text)
    def holdout(self,split):
        return [SimpleNamespace(**t) for t in self.sets[split]]
    def solver_prompt(self,t):return t.prompt
