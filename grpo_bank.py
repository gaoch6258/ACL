"""Fixed question order, identical across sizes. No evaluation split participates."""
from pathlib import Path
import hashlib, random
from collections import Counter
from rsi.envs.omega import HOLDOUT_FOLDERS
BUDGET=30000
COUNTS=dict(knights=4500,crux=8562,erdos=5936,omega6=6000)

def blind_bank(path,bench):
    from rsi.core.types import Task
    import json
    if bench not in ('crux','erdos'):raise ValueError(bench)
    bank=[]
    for line in path.read_text().splitlines():
        row=json.loads(line)
        q=row['question']
        if bench=='erdos':
            q=q.replace('You need to format your answer as a float number.', 'The answer is a whole number.')
        bank.append(Task(q,None,row['id'],meta={'id':row['id']}))
    return bank

def build(bench,root):
    from field_base import BaseKnights
    from set_env import create,SIZES
    folders=set(HOLDOUT_FOLDERS.values()) if bench=='omega6' else {bench}
    hashes={}
    for row in Path('grpo.sha256').read_text().splitlines():
        digest,key=row.split()
        if key.split('/')[1] in folders:
            p=root/key
            if hashlib.sha256(p.read_bytes()).hexdigest()!=digest:raise ValueError(key)
            hashes[key]=digest
    assert len(hashes)==(18 if bench=='omega6' else 2)
    base=root/'data'
    if bench!='omega6':base/=bench
    env=BaseKnights(data_dir=base) if bench=='knights' else create(bench,base)
    assert all(len(env.holdout(k))==v for k,v in SIZES[bench].items())
    bank=blind_bank(base/'train.jsonl',bench)
    assert len(bank)==len(set(t.key for t in bank))==COUNTS[bench]
    return env,bank,hashes

def schedule(bank,mixed):
    q=0
    while q<BUDGET:
        epoch=q//len(bank)
        rng=random.Random(17+epoch)
        if mixed:
            parts={}
            for t in bank:parts.setdefault(t.meta['family'],[]).append(t)
            assert len(parts)==6 and all(len(v)==1000 for v in parts.values())
            for v in parts.values():rng.shuffle(v)
            families=list(parts)
            order=[]
            for j in range(0,1000,8):
                rng.shuffle(families)
                for f in families:order.extend(parts[f][j:j+8])
        else:
            order=bank.copy()
            rng.shuffle(order)
        for start in range(0,len(bank),32):
            batch=order[start:start+min(32,BUDGET-q)]
            assert len(batch)>0
            yield epoch,q,batch
            q+=len(batch)
            if q==BUDGET:return

if __name__=='__main__':
    import sys
    for b in (sys.argv[2:] or COUNTS):
        env,bank,_=build(b,Path(sys.argv[1]))
        rows=list(schedule(bank,b=='omega6'))
        assert sum(len(a) for _,_,a in rows)==BUDGET
        hits=Counter(t.key for _,_,a in rows for t in a)
        assert len(hits)==len(bank) and max(hits.values())-min(hits.values())<=1
        if b=='omega6':assert set(Counter(t.meta['family'] for _,_,a in rows for t in a).values())=={5000}
        print(b,len(bank),len(rows),rows[-1][1],len(rows[-1][-1]),max(len(str(env.solver_prompt(t))) for t in bank))
