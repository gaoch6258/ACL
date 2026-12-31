from verify_native import *
import ablation28,final_four,higher
def audit():
 import explore
 # Synthetic CPU requests only. GPU mask execution remains checked in formal runs.
 explore.draws=lambda p,g,*args:p.generate(g)
 for bench,bands in BANDS.items():
    for arm in ablation28.ARMS:
        m=Memory()
        e=BaseKnights(data_dir=None) if bench=="knights" else create(bench,None)
        rng=random.Random(51)
        e.grade=lambda task,s:SimpleNamespace(correct=rng.randrange(2),answer_key=rng.randrange(4))
        rows=[]
        for r in range(1,len(bands)+2):
            samples,z=cycle(Stream(),e,SimpleNamespace(world=1),r,lambda i:None,30000,m,arm)
            assert z["solver_samples"]==480 and z['unique']==60
            assert sum(s.role=="answer" for a in samples for s in a)==384
            z['h_D']=sum(z['future'])/12
            assert final_four.summary(z,bench,r)['update_b']
            rows.append(z)
        ablation28.verify(arm,rows)
        assert sum(higher.active(arm,i)[1] for i in range(1,501))==84
        print('PASS',bench,arm,len(rows))
if __name__=='__main__':audit()
