from trace_repair import *
p='user '+BASE+'\ndef f(x): return x\nCall: f(1)'
for k in STEPS:
    assert variant(p,k).endswith(p[p.index('\n'):])
    assert '<answer>...</answer>' in variant(p,k)
a={k:dict(correct=50,truncated=3,malformed=3,direct=40) for k in ('original','short','state')}
assert choose(a)=='original'
a['short'].update(correct=53,direct=19)
a['state'].update(correct=60,direct=15,truncated=4)
assert choose(a)=='short'
a['short']['malformed']=7
assert choose(a)=='original'
print('TRAIN_ONLY_TEST_OK')
