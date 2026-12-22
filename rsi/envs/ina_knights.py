"""Free-form logical statements, compiled and solved by the Knights environment."""

from .ina_crux import Open, check
from .knights import Knights, lib_kk
from rsi.core.types import Task


class FreeKnights(Open, Knights):
    spec = """Create a unique-solution Knights and Knaves puzzle. Output an array of 3-7 statements, one per person in order.
Use 1-based signed integers: 2 means person 2 is a knight, -3 means person 3 is a knave.
A statement is a signed integer OR ["and",2,-3], ["or",1,3], ["if",2,1] or ["iff",-2,3] with your own operands.
You may nest up to three operators deep. Include a logical operator and reference only participants. Vary the dependencies."""

    def build(self, root, rows):
        check(type(rows) is list and 3 <= len(rows) <= 7, "speakers")

        def parse(x, depth=0):
            if type(x) is int:
                check(1 <= abs(x) <= len(rows), "person")
                return ("telling-truth" if x > 0 else "lying", abs(x) - 1)
            check(type(x) is list and len(x) == 3 and depth < 3, "logic")
            op = {
                "and": "and",
                "or": "or",
                "if": "->",
                "iff": "<=>",
                "->": "->",
                "<=>": "<=>",
            }[x[0]]
            return op, parse(x[1], depth + 1), parse(x[2], depth + 1)

        stmts = tuple(map(parse, rows))
        hits = lib_kk.find_solution(stmts)
        check(len(hits) == 1, "not unique")
        # Preserve the original formatter for shallow statements. Render nested operators with explicit scopes.
        flat = all(
            len(s) == 2 or all(len(child) == 2 for child in s[1:]) for s in stmts
        )
        fmt = lib_kk.KKProblemFormatter(
            root.seed,
            dict(
                statements=stmts if flat else (("telling-truth", 0),) * len(rows),
                solution=hits[0],
            ),
        ).format_problem()
        names = fmt["names"]
        question = fmt["quiz"]
        if not flat:

            def render(s):
                if len(s) == 2:
                    return lib_kk.format_statement(names, fmt["knight_knave"], s)
                op = {
                    "and": "and",
                    "or": "or",
                    "->": "implies",
                    "<=>": "if and only if",
                }[s[0]]
                return "(" + render(s[1]) + " " + op + " " + render(s[2]) + ")"

            question = (
                lib_kk.PREFIX.format(**fmt["knight_knave"])
                + "You meet "
                + ", ".join(names)
                + ". "
            )
            question += " ".join(
                name + ' says "' + render(s) + '."' for name, s in zip(names, stmts)
            )
            question += " " + lib_kk.POSTFIX.format(**fmt["knight_knave"])
        check(len(question) < 3000, "length")
        gold = "\n".join(
            f"({i + 1}) {name} is a {'knight' if bit else 'knave'}"
            for i, (name, bit) in enumerate(zip(names, hits[0]))
        )
        return Task(question, gold, str(stmts), meta=dict(n=len(rows)))
