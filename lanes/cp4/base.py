import sys
from online import evaluation
from runtime import Engine,OUT,save
b=sys.argv[1]
e=Engine()
evaluation(e,b,0,0)
save(OUT/'DONE',dict(questions=0,round=0))
