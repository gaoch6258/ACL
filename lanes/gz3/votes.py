import re
from collections import Counter
from runtime import Engine, CAP, OUT, save
from propose import first, parse

def answer(t):
    boxes=re.findall(r'\\boxed\{([^{}]+)\}',t)
    return boxes[-1].strip() if boxes else ''

def solved(e,m,b,p,g,label='screen'):
    todo=[]
    for i,proposal in enumerate(g):
        q=parse(m,proposal['y'],b)
        if not q or proposal['stop']=='length':
            continue
        prompt=e.chat(q+r'\nGive a concise solution and put only your final answer inside \boxed{...}.'.replace(r'\n','\n'))
        if m=='rzero':
            from contracts import knight_prompt
            if b=='knights':prompt=knight_prompt(q)
            if b=='omega6':prompt=e.chat(q+'\n\nPresent the answer in LaTex format: '+r'\boxed{Your answer}')
        todo.append(dict(i=i,q=q,prompt=prompt))
    if not todo: return []
    n={'rzero':10,'grsp':16,'sqlm':8}[m] if label!='update' else 8
    out=e.gen(f'{m}-{b}-{label}',[t['prompt'] for t in todo],n,CAP[b])
    for t,rows in zip(todo,out):
        from contracts import response
        choices=[response(b,r['y']) if m=='rzero' else answer(r['y']) for r in rows]
        votes=Counter(x for x in choices if x)
        top=votes.most_common(1)
        val,h=top[0] if top else ('',0)
        t.update(ans=rows,h=h,vote=val,valid=sum(votes.values()),choices=choices)
    print(m,b,label,'hits',[t['h'] for t in todo],flush=True)
    return todo

def collect(e,m):
    for b,(p,gs) in first(e,m).items():
        tasks=solved(e,m,b,p,gs)
        save(OUT/'screen'/f'{m}-{b}.json',dict(prompt=p,g=gs,tasks=tasks))
if __name__=='__main__':
    e=Engine()
    for m in ('sqlm','rzero','grsp'):
        collect(e,m)
