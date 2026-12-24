"""Frozen prompts and public checks. Each check has a distinct entry point."""

from typing import NamedTuple


class Task(NamedTuple):
    domain: str
    goal: str
    tests: dict[str, str]


TASKS = {
    "ledger": Task(
        "swe",
        "cents(s) parses a signed ASCII decimal string (optional + or -, mandatory integer digits, optional decimal point and 1 or 2 fractional digits) to exact integer cents. Reject whitespace and everything else with ValueError. "
        "split(n,k) returns k integer parts of n as a list, differing by at most 1; give larger absolute parts first, also for negative n. k<=0 raises ValueError. "
        "shares(rows,k) calls both functions to sum split amounts per position. rows is a one-shot iterable of strings. Empty input returns k zeroes.",
        {
            "cents": """assert cents('-1.02')==-102 and cents('+2.4')==240
reject(cents,'2.')
reject(cents,' 1')""",
            "split": """assert split(-8,3)==[-3,-3,-2] and split(2,3)==[1,1,0]
reject(split,0,0)""",
            "shares": """assert shares(iter(['1.01','-0.02']),3)==[33,33,33] and shares([],2)==[0,0]""",
        },
    ),
    "traffic": Task(
        "swe",
        "parse(s) parses a canonical nonnegative integer delay in milliseconds from an ASCII string ending in ms or s. Reject leading zeros except zero, signs, whitespace or decimals with ValueError. "
        "retry(attempt,base,cap) returns min(cap,base*2**attempt) for nonnegative integers. Must work for attempt=10**12 without materializing huge powers. "
        "schedule(start,delays,cap) consumes one-shot strings using parse and retry, returning a list of cumulative absolute deadlines starting from integer start, one per delay; attempt starts at zero.",
        {
            "parse": """assert parse('20ms')==20 and parse('2s')==2000
reject(parse,'00s')
reject(parse,'2.1s')""",
            "retry": """assert retry(0,7,9)==7 and retry(50,2,7)==7 and retry(7,0,4)==0""",
            "schedule": """assert schedule(3,iter(['10ms','2s','2ms']),100)==[13,113,121]""",
        },
    ),
    "routing": Task(
        "swe",
        "parts(path) returns tuple of nonempty URL path segments, drop '.' and resolve '..' without escaping root (ValueError on escape). Require leading slash. Reject ? and #. No decoding. "
        "match(pattern,segments) accepts two tuples, returns dict mapping named ':key' segments to values, repeated names require equal values, otherwise None for mismatch. "
        "route(path,patterns) calls parts on path and each pattern, calls match, returns (zero_based_index,bindings) of match with most literal segments (first on tie), else None. patterns may be an iterator.",
        {
            "parts": """assert parts('/a/./b/../c//')==('a','c')
reject(parts,'/../a')""",
            "match": """assert match((':x',':x'),('a','a'))=={'x':'a'} and match((':x',':x'),('a','b')) is None
assert match(('a',),('a',))=={}""",
            "route": """assert route('/a/b',iter(['/:x/:y','/a/:x','/:x/b']))==(1,{'x':'b'})""",
        },
    ),
    "ranking": Task(
        "ml",
        "blocks(rows) groups an iterable of (score, binary label) pairs by equal score, returns list of (score, positives, count) tuples sorted by descending score. "
        "ap(groups) uses these triples, returns non-interpolated average precision with whole ties entering together, 0.0 without positives. "
        "macro(stream) calls both functions per query on iterable of (query,score,label), returns mean AP over ALL queries including zero-positive, 0.0 for empty.",
        {
            "blocks": """assert blocks(iter([(2,1),(3,0),(2,0)]))==[(3,0,1),(2,1,2)]""",
            "ap": """assert abs(ap([(2,1,2),(1,1,1)])-7/12)<1e-10 and ap([(1,0,2)])==0""",
            "macro": """assert macro(iter([('a',1,1),('b',2,0),('a',1,0)]))==0.25""",
        },
    ),
    "calibration": Task(
        "ml",
        "bin_id(p,k) maps a float probability in [0,1] to equal-width 0-based bin among k>0, left-closed, p=1 in last. Reject invalid or nonfinite p and invalid k with ValueError. "
        "stats(rows) consumes triples (probability,label,positive weight), returns (total weight, weighted mean probability, weighted mean label), all zeros if empty. "
        "ece(rows,k) calls both functions for expected calibration error, weighted by bin mass, ignore empty bins, return 0 for empty. Inputs can be iterators.",
        {
            "bin_id": """assert bin_id(0.5,4)==2 and bin_id(1,4)==3
reject(bin_id,float('nan'),2)""",
            "stats": """assert stats(iter([(0.25,0,1),(0.75,1,3)]))==(4,0.625,0.75) and stats([])==(0,0,0)""",
            "ece": """assert abs(ece(iter([(0.5,1,1),(1,0,3)]),2)-0.625)<1e-10""",
        },
    ),
    "f1": Task(
        "ml",
        "counts(pairs) takes iterable of (true,predicted) hashable labels, returns dict label -> (tp,fp,fn) over union. "
        "fbeta(tp,fp,fn,beta) computes F-beta directly, returns 0.0 on zero denominator, rejects nonpositive beta via ValueError. "
        "aggregate(pairs,beta) uses both functions to return (micro F-beta, unweighted macro F-beta) as tuple, both zero for empty, support iterators.",
        {
            "counts": """assert counts(iter([('z','a'),('z','z')]))=={'a':(0,1,0),'z':(1,0,1)}""",
            "fbeta": """assert abs(fbeta(1,2,1,2)-5/11)<1e-10
reject(fbeta,0,0,0,0)""",
            "aggregate": """x,y=aggregate(iter([('z','a'),('z','z')]),1)
assert abs(x-0.5)<1e-10 and abs(y-1/3)<1e-10""",
        },
    ),
    "residues": Task(
        "math",
        "inverse(a,m) finds the canonical modular inverse with m>0, returns 0 for m=1, ValueError if undefined. "
        "merge(x,y) combines two (residue,positive modulus) congruences using inverse, returns (least nonnegative solution,lcm) even for noncoprime moduli or None if inconsistent. "
        "system(rows) folds merge over one-shot iterable, accepting negative residues, returns None on any inconsistency, (0,1) for empty.",
        {
            "inverse": """assert inverse(-3,7)==2 and inverse(3,1)==0
reject(inverse,2,4)""",
            "merge": """assert merge((2,6),(5,9))==(14,18) and merge((2,4),(1,6)) is None""",
            "system": """assert system(iter([(-1,4),(1,6)]))==(7,12) and system([])==(0,1)""",
        },
    ),
    "rational": Task(
        "math",
        "normal(n,d) normalizes integer fraction to coprime (num,den) with positive denominator, rejects d=0 via ValueError. "
        "nearest(n,d) uses normal, returns nearest integer ties to EVEN, exact for huge ints and negative denominators. "
        "balance(rows) calls both, returns normalized rational sum of each entry minus its nearest integer, for iterable of (numerator,denominator), (0,1) for empty.",
        {
            "normal": """assert normal(0,-8)==(0,1) and normal(-6,-9)==(2,3)
reject(normal,1,0)""",
            "nearest": """assert nearest(-3,2)==-2 and nearest(5,-2)==-2 and nearest(10**40+1,2)==5*10**39""",
            "balance": """assert balance(iter([(1,2),(3,2),(1,3)]))==(1,3)""",
        },
    ),
    "polynomial": Task(
        "math",
        "trim(cs,m) rejects m<=1 with ValueError, consumes coefficients in increasing degree mod m>1, returns tuple of reduced residues without trailing zeroes, zero as (). "
        "mul(a,b,m) calls trim and returns product in same format; a,b may be iterators. "
        "power(a,n,m) uses mul and trim to compute polynomial power for nonnegative n by squaring, n=0 yields (1,) even for zero. Reject negative n with ValueError.",
        {
            "trim": """assert trim(iter([-1,0,7]),7)==(6,) and trim([0],5)==()""",
            "mul": """assert mul(iter([1,1]),iter([1,-1]),5)==(1,0,4) and mul([],[],7)==()""",
            "power": """assert power(iter([1,1]),3,3)==(1,0,0,1) and power([],0,5)==(1,)
reject(power,[1],-1,2)""",
        },
    ),
}
