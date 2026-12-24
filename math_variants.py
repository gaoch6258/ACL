"""Training-only exact algebraic edits. No sampled completion or test instance."""
from functools import lru_cache

@lru_cache(None)
def primes():
    from sympy import primerange
    return tuple(primerange(2,542))

def factor_code(d,n):
    choices=list(primes())
    out=[]
    for j in range(n):
        # Two free prime indices. Keep additional terms small enough for verification.
        width=min(len(choices),100 if j<2 else 12)
        out.append(choices.pop((d[1+2*j]*10+d[2+2*j])%width))
    return out

def transform(kind,data,prior):
    if kind not in ("det","rank") or not isinstance(data,list) or not data or data[0]!="edit":
        return data
    _,src,ops=data
    if type(src)==int:
        if not 0<=src<len(prior) or prior[src]["obj"][0]!=kind:
            raise ValueError("matrix parent")
        src=prior[src]["obj"][1]
    from rsi.envs.omega import _matrix
    limit=200 if kind=="det" else 1000
    m=[row[:] for row in _matrix(src,2,6,limit,square=kind=="det")]
    if type(ops)!=list or not 1<=len(ops)<=8:raise ValueError("operation count")
    for axis,i,j,k in ops:
        if axis not in ("r","c","entry") or not all(type(t)==int for t in [i,j,k]) or not 1<=abs(k)<=9:
            raise ValueError("bad elementary operation")
        if axis=="entry":
            if not 0<=i<len(m) or not 0<=j<len(m[0]):raise ValueError("entry")
            m[i][j]+=k
        else:
            if axis=="c":m=list(map(list,zip(*m)))
            if not (0<=i<len(m) and 0<=j<len(m) and i!=j):raise ValueError("index")
            m[i]=[a+k*b for a,b in zip(m[i],m[j])]
            if axis=="c":m=list(map(list,zip(*m)))
    if m==src:raise ValueError("unchanged matrix")
    return _matrix(m,2,6,limit,square=kind=="det")
