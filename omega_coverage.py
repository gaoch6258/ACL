"""Training-only constraints for four proposals. No test rows or solver scores."""
from collections import Counter

# Three complementary requirements; fourth slot stays open. The same plan is
# used on both sides of an inspiration comparison, by all three agents.
SLOTS = {
    "gcd": ("short", "medium", "deep"),
    "factors": ("distinct", "repeated", "many"),
    "det": ("small", "middle", "large"),
    "linear2": ("two", "three", "four"),
    "polygon": ("fixed", "max", "count"),
    "rank": ("dependent_small", "dependent_large", "full"),
}
HINT = {
    "gcd": "Explore quotient chains of lengths 1-3, 4-6 and 7-15.",
    "factors": "Choose prime sizes independently. Combine small and larger primes, try repetition and at least four distinct factors.",
    "det": "Explore 2-3, 4 and 5-6 dimensional matrices. Try triangular or block matrices with nonzero determinant. Avoid trivial zero rows.",
    "linear2": "Explore systems of size 2, 3 and 4. Couple the variables and vary signs.",
    "rank": "Explore both full rank and rank deficiency. Design dependent square matrices of size "
            "3-4 or 5-6 by combining independent rows with signed coefficients. Avoid zero rows.",
    "polygon": 'Explore ["max",pattern], ["fixed",pattern,nonzero shift] and ["count",pattern with unknowns]. '
               'Vary symmetry, use both colors and try 2-5 unknowns for count. Append "BR" to reverse the color roles.',
}


def matches(band, obj, task):
    """Classify actual compiled content, regardless of model output syntax."""
    if band == "rank":
        n, m = len(obj), len(obj[0])
        if task.gold is None:
            # Structural independence constraint only, never solve for rank.
            import sympy
            a = sympy.Matrix(obj)
            if (a*a.T if n <= m else a.T*a).det() != 0:
                return "full"
            if n == m and n >= 3 and all(map(any,obj)) and all(map(any,zip(*obj))):
                return "dependent_small" if n <= 4 else "dependent_large"
            return None
        k = int(task.gold)
        if k == min(n, m):
            return "full"
        if n == m and n >= 3 and k >= 1 and all(map(any, obj)) and all(map(any, zip(*obj))):
            return "dependent_small" if n <= 4 else "dependent_large"
    elif band == "polygon":
        if obj[0] == "fixed" and obj[2] == 0 or obj[0] == "count" and "?" not in obj[1]:
            return None
        return obj[0]
    elif band == "gcd":
        return "short" if len(obj[1]) <= 3 else "medium" if len(obj[1]) <= 6 else "deep"
    elif band == "factors":
        return "many" if len(set(obj)) >= 4 else "distinct" if len(set(obj)) == len(obj) else "repeated"
    elif band == "det":
        return "small" if len(obj) < 4 else "middle" if len(obj) == 4 else "large"
    elif band == "linear2":
        return ("two", "three", "four")[len(obj[0])-2]


def language(band, slot):
    if band == "rank" and slot.startswith("dependent"):
        base = 3 if slot.endswith("small") else 5
        return 40, (f"Construct a dependent square matrix. First digit parity picks size {base} or {base+1}. "
                    "Second digit mod (size-1) plus one picks the number k of basis rows. Next two digits "
                    "rotate rows and columns. Write k basis rows then coefficients for each dependent row, "
                    "each digit minus 5 (coefficients clipped at -4). Each dependent row is a linear combination of the basis. Pad with zeros.")
    if band == "rank":
        return 38, ("Full rank. First two digits mod 5 plus 2 choose dimensions. Write entries in row order "
                    "(digit minus 5). Pad with zeros.")
    if band == "polygon":
        return 21, (f"Design a {slot} polygon. First two digits modulo 11 plus 4 give size n. "
                    "Next two select nonzero shift modulo n-1 plus one for fixed. Next n digits set colors "
                    "even red, odd blue. For count digit 19 mod min(6,n-2) plus one chooses unknown count. Highest color digits mark unknowns, rotate tie order by digit 20. Final odd digit asks blue onto red. Pad unused digits.")
    if band == "gcd":
        return 20, ("First four digits plus one set the gcd. Next digit selects quotient chain length in "
                    + {"short":"1-3","medium":"4-6","deep":"7-15"}[slot] +
                    ". Use digits modulo 3 plus one for quotients, increase the last by one. Pad with zeros.")
    if band == "factors":
        return 12, ("First digit parity adjusts length. Read two digits per prime as a zero-based index among remaining primes. "
                    "First two choices access the first 100 primes, later choices the first 12 remaining primes modulo 12. Pad unused places. "
                   + {"distinct":"Choose 2 or 3 primes.", "many":"Choose 4 or 5 primes.",
                      "repeated":"Choose 2 or 3 primes. Last digit selects which to repeat."}[slot])
    if band == "linear2":
        n = ("two", "three", "four").index(slot)+2
        return n*n+n, f"Size {n}. Write invertible coefficients row by row then solution. Each digit minus 5."
    return 41, ("Write a square matrix of size " + {"small":"2 or 3","middle":"4","large":"5 or 6"}[slot]
                + ". First digit parity chooses size if variable. Write entries row by row, digit minus 5. Pad to position 37. Digit 38 mod 3 selects raw, upper triangular or two diagonal blocks. Last three choose target row, source row and added multiple (digit minus 5). Equal indices skip.")


def decode(band, slot, text):
    if len(text) != language(band, slot)[0] or not text.isascii() or not text.isdigit():
        raise ValueError("coverage code")
    d = list(map(int, text))
    def matrix(start, rows, cols):
        return [[d[start+i*cols+j]-5 for j in range(cols)] for i in range(rows)]
    if band == "rank":
        if slot == "full":
            return matrix(2, 2+d[0]%5, 2+d[1]%5)
        n = (3 if slot.endswith("small") else 5)+d[0]%2
        k = 1+d[1]%(n-1)
        a = matrix(4, k, n)
        c = matrix(4+k*n, n-k, k)
        # Bound coefficients so every dot product is within the compiler's limits.
        a += [[sum(max(-4,w)*v for w,v in zip(row,col)) for col in zip(*a)] for row in c]
        return [[a[(i+d[2])%n][(j+d[3])%n] for j in range(n)] for i in range(n)]
    if band == "polygon":
        n = 4+int(text[:2])%11
        u=1+d[18]%min(n-2,6) if slot=="count" else 0
        unknown=set(sorted(range(n),key=lambda j:(-d[4+j],(j+d[19])%n))[:u])
        s=''.join('?' if j in unknown else 'RB'[v%2] for j,v in enumerate(d[4:4+n]))
        return [slot,s]+([1+int(text[2:4])%(n-1)] if slot=="fixed" else [])+(["BR"] if d[20]%2 else [])
    if band == "gcd":
        lo, width = {"short":(1,3), "medium":(4,3), "deep":(7,9)}[slot]
        qs = [1+v%3 for v in d[5:5+lo+d[4]%width]]
        qs[-1] += 1
        return [1+int(text[:4]),qs]
    if band == "factors":
        n = (4 if slot=="many" else 2)+d[0]%2
        from math_variants import factor_code
        out=factor_code(d,n)
        return out+([out[d[-1]%n]] if slot=="repeated" else [])
    if band == "linear2":
        n = ("two","three","four").index(slot)+2
        return [matrix(0,n,n),[x-5 for x in d[-n:]]]
    n = {"small":2+d[0]%2,"middle":4,"large":5+d[0]%2}[slot]
    a=matrix(1,n,n)
    mode=d[37]%3
    for i in range(n):
        for j in range(n):
            if (mode==1 and j<i) or (mode==2 and (j<n//2)!=(i<n//2)):a[i][j]=0
    i,j,k=d[38]%n,d[39]%n,d[40]-5
    if i!=j:a[i]=[x+k*y for x,y in zip(a[i],a[j])]
    return a


def summarize(band, rows):
    counts = Counter()
    for row in rows:
        x = row["obj"][1]
        label = matches(band, x, row["task"]) or "other"
        counts[label] += 1
        if row["task"].gold is not None and band=="factors":counts["answer_over_29"]+=int(int(row["task"].gold)>29)
        if row["task"].gold is not None and band=="det":counts["nonzero"]+=int(bool(int(row["task"].gold)))
        if band=="polygon":counts["reversed"]+=int(x[-1]=="BR")
        if row["task"].gold is not None and band == "rank":
            counts[f"shape{len(x)}x{len(x[0])}_rank{int(row['task'].gold)}"] += 1
        if band == "polygon":
            counts[f"{x[0]}_n{len(x[1])}_unknown{x[1].count('?')}"] += 1
    return dict(counts)
