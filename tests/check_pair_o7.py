from diagnostics.pair_o7 import shard,assemble,compact,NS
for n in (12,48):
    p=[NS(n=8,max_tokens=2048,seed=i) for i in range(n)]
    data=[[([i,j], 'stop' if j else 'length') for j in range(8)] for i in range(n)]
    a,b=shard(p,p)
    assert compact(assemble(a,b,[data[i] for i in a],[data[i] for i in b]))==data
    p[0].n=4
    try:shard(p,p)
    except AssertionError:pass
    else:raise AssertionError()
print('group integrity and order OK')
