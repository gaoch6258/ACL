"""Stratified holdout and temporal statistics. No raw data are printed."""
import sys,json,math,re
from pathlib import Path
from collections import Counter,defaultdict
ROOT=Path(sys.argv[1])
def emit(k,v):
    print('TRACE3 '+json.dumps([k,v],separators=(',',':')),flush=True)
def ina(b,v):
    d=ROOT/('ina-set-'+('63490558' if b in ('omega6','fill') else '62920116'))/'runs'
    if b in ['trip','fill'] and v=='I':d=d/'p0'
    return d/b/('independent' if v=='I' else 'window')/'formal'
def ev(b,v,q):
    d=ina(b,v)/'assess'/f'q{q:06}'
    if b=='trip' and v=='I' and not d.exists():
        d=ROOT/'ina-set-62920116'/'runs'/'trip'/'independent'/'formal'/'assess'/f'q{q:06}'
    files=[next((d/x/'eval').glob('*-test.json')) for x in ('ABC' if q else 'A')]
    data=[{k:(int(c),int(t)) for k,c,t in json.loads(p.read_bytes())} for p in files]
    return data if q else data*3
def direct(b,q):
    d=ROOT/'direct60-63490558'/'runs'/b
    r=min((json.loads(s) for s in (d/'evals.jsonl').read_text().splitlines() if s.strip() and json.loads(s)['split']=='test'),key=lambda z:abs(z['questions']-q))
    p=d/'eval'/('%06d-test.json'%r['round'])
    return r['questions'],[{k:(int(c),int(t)) for k,c,t in json.loads(p.read_bytes())}]
def test(b):
    t={}
    if b=='trip':
        for line in (ROOT/'ina-set-62920116'/'src'/'data'/'trip.test').read_text().splitlines():
            x=json.loads(line);t[x[0]]=int(re.search(r'Visit all (\d+)',x[1])[1])
    def group(k):
        if b=='knights':return int(k[0])
        if b=='erdos':return ['diameter','triangles','connected_component_number'].index(k.split('-')[0])
        if b=='trip':return t[k]
        return 0
    a,bq={'knights':[[0,9240,13320,18480],[0,9261,13365,18441]],'trip':[[0,8220,11280,22560],[0,8235,11313]],'erdos':[[0,10260],[0,10287]],'crux':[[0,5160,15360,30000],[0,5157,15363,29997]]}[b]
    base=None
    for v,qs in [('I',a),('W',bq),('D',[a[-1]])]:
        if v=='D' and b=='trip':continue
        out=[]
        for q in qs:
            try:
                if v=='D':q,aa=direct(b,q)
                else:aa=ev(b,v,q)
            except (StopIteration,FileNotFoundError,KeyError) as exc:
                out.append([q,-1]);continue
            if base is None:base=set(aa[0])
            if any(set(x)!=base for x in aa):
                out.append([q,-2]);continue
            table=defaultdict(Counter)
            for k in base:
                y=table[group(k)]
                for j,x in enumerate(aa):
                    y.update(n=1,correct=x[k][0],cut=x[k][1]);y[j]+=x[k][0]
            out.append([q,{k:[y[j] for j in ('n','correct','cut',0,1,2)] for k,y in table.items()}])
        emit(b+'_'+v,out)
def band(b,v,n):
    d=ina(b,v)
    prev=set();acc=[defaultdict(Counter) for _ in range(3)]
    span=min(60,n//3//6*6)
    for r in range(1,n+1):
        z=json.loads((d/'rounds'/f'round-{r:06}.json').read_bytes())
        s=0 if r<=span else (2 if r>n-span else 1)
        now=set()
        for g in z['sets']:
            for x in g['items']:
                o=x['obj'];k=x['key'];h=x['hits'];mix=0<h<8
                if b=='crux':tag=['code_o','code_i','code_f'].index(z['mode']);size=len(o['ops']);aux=int(type(o['input'])==list and type(o['input'][0])==int)
                elif b=='knights':tag=len(o);size=sum(type(a)==list for a in o);aux=int(any(type(a)==list and any(type(t)==list for t in a) for a in o))
                elif b=='erdos':tag=0 if o['query']=='diameter' else 1 if o['query']=='triangles' else 2;size=o['n'];aux=len(o['edges'])
                elif b=='trip':tag=len(o[0]);size=len(o[3]);aux=len(o[2])
                elif b=='fill':tag=next((i for i,x0 in enumerate(['Concat','GetAll','GetToken','SubStr','ToCase','Trim','GetFirst']) if x0 in o[0]),7);size=len(o[0]);aux=sum(map(len,o[1]))/4
                else:tag=['gcd','factors','det','rank','linear2','polygon'].index(o[0]);size=0;aux=0
                y=acc[s][tag]
                y.update(n=1,mix=mix,zero=h==0,full=h==8,repeat=k in prev,size=size,aux=aux,cp=x['copy'],q=h*(8-h)/16,cut=x['truncated'],newmix=mix and k not in prev,repmix=mix and k in prev)
                now.add(k)
        prev.update(now)
    emit(b+'_'+v,[{k:[x[j] for j in 'n mix zero full repeat size aux cp q cut newmix repmix'.split()] for k,x in a.items()} for a in acc])
for spec in sys.argv[2:]:
    if ':' not in spec:test(spec)
    else:
        b,v,n=spec.split(':');band(b,v,int(n))
