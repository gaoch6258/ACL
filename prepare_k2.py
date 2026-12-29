"""Build a NEW Knights-only variant from the Octo baseline runner sources."""
from pathlib import Path
import argparse, shutil


def sub(p, before, after):
    s = p.read_text()
    if s.count(before) != 1:
        raise ValueError((str(p), before))
    p.write_text(s.replace(before, after))


def apply(root, arm):
    shutil.copyfile(Path(__file__).with_name("knights_k2.py"), root/"knights_k2.py")
    p = root/"contracts.py"
    s = p.read_text()
    p.write_text(s[:s.index("def knight_prompt(q):")] + """def knight_prompt(q):
    from knights_k2 import prompt
    return prompt(q)

""" + s[s.index("def identity("):])
    r = root/"runtime.py"
    # Only a flat mapping in AZR proposal prompts. Do not stop an induction answer before </answer>.
    flat = '''        for i, p in enumerate(prompts):
            if p.endswith('{"A":"') and not p.endswith('<answer>{"A":"'):
                params[i]=SamplingParams(n=n,temperature=params[i].temperature,seed=params[i].seed,
                    max_tokens=params[i].max_tokens,stop=['}'],include_stop_str_in_output=True,stop_token_ids=[128001])
''' if arm=="azr" else ''
    sub(r,'        sched=self.llm.llm_engine.scheduler',flat+'''        import knights_k2 as k2
        k2.sampling(self.tok,prompts,params,SamplingParams)
        sched=self.llm.llm_engine.scheduler''')
    sub(r,"        info=dict(tag=tag,",'''        k2.unpack(self.tok,prompts,rows)
        info=dict(k2=k2.audit(self.tok,prompts,rows),tag=tag,''')
    for name in ['lora_online.py'] + (['soc_ppo.py'] if arm=='soc' else ['ppo.py'] if arm=='o30' else []):
        ps = root/name
        sub(ps,"role=x['role'].split('-')[0]", "allowed_ids=k2.allowed(self.tokenizer,x['prompt']),role=x['role'].split('-')[0]")
        sub(ps,"from runtime import fmt","from runtime import fmt\nimport knights_k2 as k2")
    if arm=='o30':
        # CP produces unstructured questions. Require a roster before sampling any labels.
        sub(root/'arms.py','Use distinct English first names.', 'Use distinct English first names. Start with a line listing everyone, for example Speakers: Alina, Ben, Clara. Then give the statements on new lines.')
        sub(root/'arms.py',"        valid.append((i,q.strip(),",'''        if b=='knights':
            from knights_k2 import players
            try:players(q.strip())
            except ValueError:continue
        valid.append((i,q.strip(),''')
    else:
        sub(root/'online.py','    config=dict(method=m,bench=b,','''    if b!='knights' or 'k2' not in str(OUT).lower():
        raise ValueError('K2 needs a dedicated Octo Knights output directory')
    config=dict(protocol="octo-knights-k2",method=m,bench=b,''')


if __name__ == '__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('arm',choices=['azr','soc'])
    ap.add_argument('source',type=Path)
    ap.add_argument('destination',type=Path)
    a=ap.parse_args()
    if a.destination.exists() or a.source.resolve() in a.destination.resolve().parents:
        raise ValueError("Use a fresh sibling directory")
    shutil.copytree(a.source,a.destination,ignore=shutil.ignore_patterns('__pycache__','*.pyc','sha.json'))
    apply(a.destination,a.arm)
