import json
from mask import remove_evidence
from design import plan
for p in ({'n':8,'edges':[[0,1]]},{'input':'x ]', 'ops':['sort']}):
    before='Earlier training examples: [{"correct_out_of_8":2}]\nYour attempts: '
    after='\nMore constraints.'
    for n in range(9):
        v={'problem':p,'correct_out_of_8':n,'your_answers_correctness_count':[['x',True,n]]}
        assert remove_evidence(before+json.dumps([v])+after)==before+json.dumps([{'problem':p}],separators=(',',':'))+after
for s in range(4501,4504):
    for i in range(16):
        assert len(plan(s,i))==12 and all(r!=k for _,r,k in plan(s,i))
print('mask + layout passed')
