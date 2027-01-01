import os,json,gzip
from runtime import OUT,save,CAP
def evaluation(e,b,step,q,used):
    from heldout import Panel
    env=Panel(b)
    e.epoch='eval/'
    target=OUT/'eval'
    target.mkdir(exist_ok=True)
    for sp in (['test_in','test_out'] if b=='omega6' else ['test']):
        tasks=env.holdout(sp)
        assert len(tasks)==dict(knights=500,crux=800,erdos=296,omega6=600 if sp=='test_in' else 300)[b]
        ps=[env.solver_prompt(t) for t in tasks]
        prefix=''
        if b=='knights' and os.getenv('GB_Q23'):
            from contracts import knight_input,PREFILL
            ps=list(map(knight_input,ps))
            prefix=PREFILL
        rows=e.gen(sp,[p if isinstance(p,str) else e.chat(p) for p in ps],1,CAP[b],True)
        proof=e.meter[-1]
        if proof['limit']!=24 or proof['preemptions']!=0 or proof['restored']!=proof['before'] or proof['groups']!=len(tasks):
            raise RuntimeError('invalid online24 scheduling')
        save(target/f'{step:06}-{sp}.online24.json',proof)
        items=[]
        with gzip.open(target/f'{step:06}-{sp}.answers.jsonl.gz','wt') as f:
            for t,(a,) in zip(tasks,rows):
                hit=bool(env.grade(t,prefix+a['y']).correct)
                items.append((t.key,hit,a['stop']=='length'))
                f.write(json.dumps(dict(id=t.key,correct=hit,truncated=items[-1][2],output=a['y'],assistant_prefill=prefix))+'\n')
        save(target/f'{step:06}-{sp}.json',items)
        with open(OUT/'evals.jsonl','a') as f:
            for fam in (['']+list(env.families) if b=='omega6' else ['']):
                subset=[z for z in items if not fam or z[0].startswith(fam+':')]
                rec=dict(round=step,questions=q,solver_queries=used,split=fam+'_'+sp if fam else sp,total=len(subset),
                         correct=sum(z[1] for z in subset),truncated=sum(z[2] for z in subset))
                f.write(json.dumps(rec)+'\n')
                print('HELDOUT',rec)

def used(row):
    d=row['detail']
    v,p,n=d['valid'],d['pool_valid'],len(d['results'])
    for key,expected in [('judge-0',v*row.get('teacher_votes',10)),('vote-0',9*p),('execute-0',8*n)]:
        assert sum(z['groups'] for z in row['cost'] if z['tag'].split('/')[-1]==key)==expected
    return v+p+n
