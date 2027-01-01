"""Knights: exact training answer gate. Counters live for one round, per role."""
import re
def labels(task):
    if isinstance(task,str):
        bits=['K' if x=='knight' else 'N' for x in re.findall(r'\bis a (knight|knave)\b',task)]
        assert len(bits)>=2
        return [''.join(bits)]
    out=[str(y) for _,y in task['pairs']] if 'pairs' in task else [task['y']]
    assert out and all(2<=len(y)<=10 and not set(y)-set('KN') for y in out)
    return out

def allow(counts, role, task):
    ys=labels(task)
    prefix='ka01_'+str(role)+'_'
    def add(k,n=1): counts[prefix+k]=counts.get(prefix+k,0)+n
    add('legal')
    homo=any(len(set(y))==1 for y in ys)
    if homo and 10*(counts.get(prefix+'homogeneous',0)+1)>counts.get(prefix+'accepted',0)+1:
        add('quota_rejected')
        return False
    add('accepted')
    add('homogeneous',int(homo))
    add('all_knave',int(any(set(y)=={'N'} for y in ys)))
    add('all_knight',int(any(set(y)=={'K'} for y in ys)))
    add('knaves',sum(y.count('N') for y in ys))
    add('persons',sum(map(len,ys)))
    add('n'+str(len(ys[0])))
    return True
