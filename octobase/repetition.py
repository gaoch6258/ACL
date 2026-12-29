import math
from collections import Counter
def shares(qs):
    # Precompute sentence BLEU-4 distances once. Average-link agglomeration.
    from heapq import heapify,heappop,heappush
    n=len(qs);w=[q.split() for q in qs]
    feats=[[Counter(zip(*(s[j:] for j in range(k)))) for k in range(1,5)] for s in w]
    def dist(i,j):
        z=min(0,1-len(w[j])/len(w[i]))
        for k in range(4):
            count=sum((feats[i][k]&feats[j][k]).values())
            if k==0 and not count:return 1.
            z+=math.log((count or .1)/max(1,len(w[i])-k))*.25
        return 1-math.exp(z)
    pool={i:[i] for i in range(n)}
    mat={(i,j):dist(i,j) for i in range(n) for j in range(i+1,n)}
    h=[(v,i,j) for (i,j),v in mat.items()]
    heapify(h)
    m=n
    while h:
        gap,i,j=heappop(h)
        if gap>=.5:break
        if i not in pool or j not in pool:continue
        a,b=pool.pop(i),pool.pop(j)
        for k in pool:
            val=(len(a)*mat[tuple(sorted((i,k)))]+len(b)*mat[tuple(sorted((j,k)))])/(len(a)+len(b))
            mat[k,m]=val;heappush(h,(val,k,m))
        pool[m]=a+b;m+=1
    return {i:len(z)/n for z in pool.values() for i in z}
