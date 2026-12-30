from gridplan import design

def test():
    rows=[dict(key=f'{b}-{h}-{j}',copy=False,overlap=False,band=b,hits=h,
           q16=h*(8-h),gain48=j-16) for b in 'LSWD' for h in range(9) for j in range(33)]
    assert not design(rows[:100],1)
    assert not design([dict(a,gain48=0) for a in rows],1)
    more=[dict(rows[0],copy=True,key='bad'),dict(rows[0],overlap=True,key='bad2')]
    a=design(more+rows+rows,1)
    assert len(a)==35 and a==design(rows,1)
    for x in a.values():
        assert len(set(x['keys']))==48 and abs(x['target']-x['actual'])<.01
        assert ''.join(k[0] for k in x['keys'])==''.join(c*12 for c in 'LSWD')
        assert all(y['hits']==x['hits'] for y in a.values() if y['q16']==x['q16'])
if __name__=='__main__':test()
