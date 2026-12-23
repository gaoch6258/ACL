"""Alternative lossless spellings and a compact numerical language for missing slots.
No environment-generated instances or sampled candidate menus. All operands and
operators come from the policy and still pass the task compiler.
"""
import json
import re
from rsi.core.types import Choice
from rsi.envs.ina_crux import TABLE, check


def normalize(band, obj):
    if band in ("L","W","S","D") and type(obj) is dict:
        ops=obj["ops"]
        check(type(ops) is list,"steps")
        kind=band
        names=[]
        for token in ops:
            m=re.fullmatch(r'([a-z0-9]+)(?:\((.*)\))?',token.strip())
            check(m and (kind,m[1]) in TABLE,"operation type")
            name,arg=m.groups()
            kind,_,param=TABLE[kind,name]
            if arg and arg!=param:
                check(bool(param),"unexpected parameter")
                value=json.loads(arg)
                check(param not in obj or obj[param]==value,"parameter conflict")
                obj[param]=value
            names.append(name)
        obj["ops"]=names
    if band=="gcd" and type(obj) is list and len(obj)==2:
        a=obj[1]
        if (type(a) is list and 2<=len(a)<=15 and all(type(x) is int and 1<=x<=10**9 for x in a)
                and a[-1]==1):
            # [...,q,1] and [...,q+1] produce exactly the same integer pair.
            obj[1]=a[:-2]+[a[-2]+1]
    if band=="polygon" and type(obj) is list and len(obj)==1 and type(obj[0]) is list:
        obj=obj[0]
    return obj


def language(band):
    if type(band) is tuple:
        kind,lo,hi=band
        return 4+4*(hi-1), (f"Write an undirected {kind} graph. First two digits choose n in {lo}..{hi} "
            "by remainder plus lower bound. Next two choose the query vertex modulo n. For each i=1..n-1 "
            "write four digits: two for an earlier neighbor modulo i, two for a second neighbor modulo n "
            "(self means omit). For non-diameter tasks 60-99 may omit the first edge. Pad unused rows with zeros.")
    if type(band) is int:
        return 5*band, (f"Write {band} statements. Each has five digits: operator 0-2 AND 3-5 OR 6-7 IF "
            "8-9 IFF, then two operands each with a sign digit (odd=knave) and a zero-based person digit "
            f"modulo {band}. Require a unique solution.")
    if band in ("L","W","S","D"):
        names="\n".join(k+": "+", ".join(f"{i:02} {v}" for i,v in enumerate(ops(k))) for k in "LWSDI")
        return 40, (f"Write a type {band} program. First 24 digits encode input: six four-digit blocks. "
            "L uses signed numbers (first pair minus 50). W uses four letters per word "
            "(0 to 9 mean a to j). S joins these words with spaces. D uses two-letter keys plus numbers. "
            "Then one digit for step count (mod 6 plus 1), six two-digit operation codes in order, "
            "then three parameter digits (k modulo 21 minus 10 or s as letters). Decode codes modulo "
            "the current type's operation count. Use one parameter type throughout.\n"+names)
    return {
        "gcd":(10,"First 4 digits give a factor plus one, then six quotient digits plus one (last plus two)."),
        "factors":(6,"Each digit indexes a prime from 2,3,5,7,11,13,17,19,23,29. Use distinct primes."),
        "det":(37,"Choose order 2 to 6 (first digit mod 5 plus 2), then entries in row order, pad to 37."),
        "rank":(38,"First two digits choose rows and columns (mod 5 plus 2), then entries in row order, pad to 38."),
        "linear2":(21,"First digit mod 3 plus 2 gives n. Write n by n nonsingular coefficients then n solution digits. Pad to 21."),
        "polygon":(17,"Mode digit mod 3 means max,fixed,count. Next digit plus 4 gives length. Next two digits give shift modulo length. Remaining digits even red odd blue, 9 unknown in count.")
    }[band]


def ops(kind):
    return [name for src,name in TABLE if src==kind]


def compact_request(band,policy,n,temp):
    from rsi.policy.policy import Gen
    width,spec=language(band)
    msg=f"Create a fresh exercise of intermediate difficulty. {spec} Output exactly {width} digits. Vary your data."
    prompt=policy.render([dict(role="user",content=msg)])
    return Gen(prompt,n,width,Choice(tuple("0123456789"),width),temp)


def compact(band,s):
    check(s.isascii() and s.isdigit() and len(s)==language(band)[0],"numeric language")
    d=list(map(int,s))
    if type(band) is tuple:
        kind,lo,hi=band
        n=lo+int(s[:2])%(hi-lo+1)
        edges=set()
        for i in range(1,n):
            a,b=int(s[4*i:4*i+2]),int(s[4*i+2:4*i+4])%n
            if kind=="diameter" or a<60:
                edges.add((a%i,i))
            if b!=i:
                edges.add(tuple(sorted((i,b))))
        obj=dict(n=n,edges=list(map(list,sorted(edges))))
        if kind=="triangles":
            obj["node"]=int(s[2:4])%n
        return obj
    if type(band) is int:
        def person(i):
            return (-1 if d[i]%2 else 1)*(1+d[i+1]%band)
        return [
            [("and and and or or or if if iff iff".split())[d[i]],person(i+1),person(i+3)] for i in range(0,len(s),5)]
    if band in ("L","W","S","D"):
        letters="".join(chr(97+x) for x in d)
        words=[letters[i:i+4] for i in range(0,24,4)]
        numbers=[int(s[i:i+2])-50 for i in range(0,24,4)]
        table={letters[i:i+2]:int(s[i+2:i+4])-50 for i in range(0,24,4)}
        obj=dict(input=dict(L=numbers,S=" ".join(words),W=words,D=table)[band],ops=[])
        kind=band
        for i in range(25,25+2*(1+d[24]%6),2):
            names=ops(kind)
            name=names[int(s[i:i+2])%len(names)]
            kind,_,arg=TABLE[kind,name]
            obj["ops"].append(name)
            if arg:
                obj[arg]=int(s[-3:])%21-10 if arg=="k" else letters[-3:]
        return obj
    if band=="gcd":
        return [1+int(s[:4]),[1+x for x in d[4:-1]]+[2+d[-1]]]
    if band=="factors":
        return [(2,3,5,7,11,13,17,19,23,29)[x] for x in d]
    if band=="polygon":
        mode=("max","fixed","count")[d[0]%3]
        n=d[1]+4
        pattern="".join("?" if x==9 and mode=="count" else "RB"[x%2] for x in d[4:4+n])
        return [mode,pattern]+([int(s[2:4])%n] if mode=="fixed" else [])
    rows=2+d[0]%(3 if band=="linear2" else 5)
    cols=2+d[1]%5 if band=="rank" else rows
    offset=2 if band=="rank" else 1
    matrix=[d[offset+i*cols:offset+(i+1)*cols] for i in range(rows)]
    end=offset+rows*cols
    return [matrix,d[end:end+rows]] if band=="linear2" else matrix
