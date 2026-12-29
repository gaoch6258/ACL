"""Free structural proposals. The policy sees a language specification, never random menus."""

from .base import integer, payload
from .crux import Crux, OPS, PARAM, HEADER
from rsi.core.types import Root, InvalidProposal, Task


def check(ok, reason):
    if not ok:
        raise InvalidProposal(reason)


class Open:
    def root(self, rng):
        return Root(
            "Design a new, varied exercise a student can sometimes solve. Choose the structure and values yourself. "
            "Return only compact JSON, no explanation, no answer. " + self.spec,
            seed=rng.getrandbits(32),
        )

    def compile(self, root, text):
        check(len(text) <= 8000 and not root.choice, "format")
        try:
            return self.build(root, payload(text))
        except InvalidProposal:
            raise
        except (TypeError, ValueError, IndexError, KeyError, RecursionError) as exc:
            raise InvalidProposal("malformed proposal") from exc


# Aliases for all 97 fixed functions in c7291f01. Never interpolate a model string into source.
NAMES = """sort reverse scale even addindex rotate unique distance collatz stride diff prefix above addlen cummax modsort mod rotateby
sum len max count oddsum argmin nunique freq indexed join letters
upper reverse remove swapcase sort title alpha center zfill double capitalize rotate strip promote stride joinwords
split splitby chars longwords partition len count find digits rfind nunique
sort upper revwords contains bylen reverse suffix unique short
join joinby initials csv lengths freq index len total nunique
sort double aboveone addkey upper sortedvalues values orderedvalues sortedkeys keys evenkeys sum len max
scale mod7 half squareminus str bin range triple""".split()
assert len(OPS) == len(NAMES) == 97
TABLE = {
    (src, name): (dst, tmpl, arg) for name, (src, dst, tmpl, arg) in zip(NAMES, OPS)
}
assert len(TABLE) == 97
GRAMMAR = "\n".join(
    src
    + " -> "
    + dst
    + ": "
    + " ".join(
        name + ("(" + arg + ")" if arg else "")
        for (s, name), (d, _, arg) in TABLE.items()
        if s == src and dst == d
    )
    for src, dst in dict.fromkeys((s, d) for s, d, *_ in OPS)
)


def short(x):
    return (
        type(x) is str
        and 0 < len(x) <= 32
        and x.isascii()
        and x.isprintable()
        and "<" not in x
        and ">" not in x
    )


class FreeCrux(Open, Crux):
    spec = (
        """Write {"input":value,"ops":["name",...]} with 1-6 consecutive typed operations.
Choose input L=1-12 integers (-50..50), S=short ASCII string, W=1-12 short words or D=1-10 word:int object. I=integer intermediate.
Use exact operation names without parentheses. For (k) or (s) include top-level "k" (integer -10..10) OR "s" (short string), never both.
stride takes every other element. Follow output types. Vary the pipeline and inputs.\n"""
        + GRAMMAR
    )

    def build(self, root, obj):
        check(type(obj) is dict and set(obj) <= {"input", "ops", "k", "s"}, "object")
        x, ops = obj["input"], obj["ops"]
        check(type(ops) is list and 1 <= len(ops) <= 6, "steps")
        if type(x) is list and 1 <= len(x) <= 12:
            kind = "W" if all(map(short, x)) else "L"
            if kind == "L":
                for v in x:
                    integer(v, -50, 50)
        elif type(x) is dict and 1 <= len(x) <= 10 and all(map(short, x)):
            kind = "D"
            for v in x.values():
                integer(v, -50, 50)
        else:
            check(short(x), "input")
            kind = "S"
        params = [PARAM[kind]]
        args = [x]
        prev = params[0]
        lines = []
        for i, name in enumerate(ops):
            check((kind, name) in TABLE, "operation type")
            kind, template, arg = TABLE[kind, name]
            if arg and arg not in params:
                check(len(params) == 1, "argument type")
                val = obj[arg]
                if arg == "k":
                    integer(val, -10, 10)
                else:
                    check(short(val) and len(val) <= 8, "string arg")
                params.append(arg)
                args.append(val)
            dest = "abcdef"[i]
            lines.append("    " + dest + " = " + template.format(x=prev))
            prev = dest
        code = (
            "def f("
            + ", ".join(params)
            + "):\n"
            + "\n".join(lines)
            + "\n    return "
            + prev
        )
        key = code + "\nf(" + ", ".join(map(repr, args)) + ")"
        gold = None if getattr(self,"unlabeled_training",False) else self._execute(code, args)
        return Task(
            HEADER + key.replace("\nf(", "\nCall: f("),
            gold,
            key,
            meta={"steps": len(ops)},
        )
