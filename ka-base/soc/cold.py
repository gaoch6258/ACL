"""Train-side interface. Domain grammar only. No examples, task synthesis or held-out data."""
from runtime import Engine, CAP
from propose import TOPIC

SPEC={
'knights':"""Give a JSON object with one key per speaker named A, B, C, ... in order. Every value is that person's statement as a Python Boolean expression string. A means A is a knight, not A means A is a knave. Use only names, not, and, or, ==, != and parentheses. All speakers must be assigned identities uniquely.""",
'erdos':"""Give JSON with fields n (vertex count), edges (complete list of pairs of distinct integers from 0 to n-1, no repeated edges), query ("triangles", "diameter" or "components"), and for triangles only, node (integer vertex). Diameter requires a connected graph.""",
'crux':"""Give JSON with two fields code (a Python source string defining def f(x):, pure, deterministic, no imports, no classes, no external state) and x (one actual JSON input). Escape all line breaks in strings as backslash-n. Use only literal inputs and outputs.""",
'omega6':"""Give JSON with field kind and the full raw mathematical input. For "gcd" use positive integers a,b. For "factors" give a positive integer n with at least two distinct prime divisors. For "det" (modulo 1000) or "rank" give an integer matrix m as arrays of rows. For "linear" give integer coefficient matrix m and RHS vector b with a unique integral solution. For "polygon" give colors as a string of R and B, and shift as integer clockwise displacement to count red landing on blue, or "max" for maximum, or "completions" for partial patterns with ?.""",
}
def schema(b):
    return TOPIC[b]+'\n'+SPEC[b]
def raw_request(b):
    return 'Create a nontrivial solvable task. '+schema(b)+' Return the full input JSON alone. No answer or explanation.'

def az_prompt(e,b,history=(),kind='deduction'):
    s='Design a fresh task for '+kind+'. '+raw_request(b)
    if history: s+='\nPrevious self-written tasks for inspiration. Make a different one.\n'+str(history)
    return e.chat(s)
def boot_skill(e,b):
    return e.chat('Your domain is '+TOPIC[b]+
        ' Describe a specific reusable technique for constructing and solving a family of such problems. '
        'Choose a structural idea of your own. Do not produce a problem or code. '
        'Output only one JSON object with five non-empty, concise string fields: name, description, construction, solve, validation.')
def cold(e):
    for tag,fn in [('seed',az_prompt),('skills',boot_skill)]:
        e.gen('domain-'+tag,[fn(e,b) for b in CAP],12,768)
if __name__=='__main__': cold(Engine())
