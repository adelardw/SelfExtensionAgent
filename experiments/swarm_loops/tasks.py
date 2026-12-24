"""Fresh modules, public interface examples and held-out oracle programs."""

from experiments.component_search.tasks import Task

NEW = {
    "tokens": Task(
        "swe",
        "fields(line) splits on unescaped | preserving empty fields and all spaces. Backslash quotes either a pipe or backslash and nothing else, reject unknown or dangling escapes with ValueError. pack(parts) is its inverse for a nonempty one-shot iterable of strings, reject empty iterable. select(lines,i) uses fields and pack to return one encoded row with field i of every input line in order, or empty string for no lines. Reject i<0 or a missing field even on the last line.",
        {
            "fields": r"""assert fields(r'a\|b||c')==['a|b','','c']
reject(fields,'a\\')""",
            "pack": r"""assert pack(iter(['a','|']))=='a|\\|'
reject(pack,[])""",
            "select": """assert select(iter(['a|b','d|c']),1)=='b|c'
reject(select,['a'],1)""",
        },
    ),
    "cache": Task(
        "swe",
        "decode(s) parses exactly 'R:name' or 'W:name' into (op,name). Names have 1..16 ASCII lower-case letters or digits. Reject anything else with ValueError. touch(state,key,cap) returns (tuple of keys most recent first,hit bool) for a unique most-recent-first sequence after accessing key. Remove least recent entries until within capacity. Zero capacity is allowed, negative rejected with ValueError. tally(rows,cap) uses both on a one-shot iterable of strings starting empty. Writes also refresh, but count only read hits and misses. Return (hits,misses,final_tuple). Reject negative cap even for empty.",
        {
            "decode": """assert decode('R:k2')==('R','k2')
reject(decode,'X:k')""",
            "touch": """assert touch(('b','c'),'c',2)==(('c','b'),True)
assert touch((),'x',0)==((),False)""",
            "tally": """assert tally(iter(['R:a','W:b','R:a']),2)==(1,1,('a','b'))""",
        },
    ),
    "weighted": Task(
        "ml",
        "compress(rows) consumes one-shot (value,weight) pairs of integers, sums weights per value, rejects any negative weight with ValueError, drops zeros, returns list of (value,total) sorted by value. quantile(groups,p,q) uses compressed nonempty groups, returns the first value with cumulative mass at least p/q of total, including the first at p=0. Use exact integer comparisons. Reject q<=0, p outside [0,q] or empty groups. summary(rows) calls both to return a tuple of 25th,50th,75th percentiles or None for zero mass.",
        {
            "compress": """assert compress(iter([(2,1),(1,0),(2,2)]))==[(2,3)]
reject(compress,[(1,-1)])""",
            "quantile": """assert quantile([(1,2),(4,2)],1,2)==1
reject(quantile,[],1,2)""",
            "summary": """assert summary(iter([(3,3),(1,1)]))==(1,3,3)
assert summary([]) is None""",
        },
    ),
    "folds": Task(
        "ml",
        "groups(rows) consumes one-shot sequence of group keys (strings), returns a list of (key, tuple of zero-based indices) sorted by decreasing size then first appearance. assign(items,k) maps these ordered pairs to a dict key -> fold index, greedily choosing smallest current sample load then smallest index, k>=2 else ValueError. split(rows,k) calls both to return a list of k (train_indices,test_indices) tuples, each member a sorted tuple. Groups must never leak between train and test. Allow empty folds and inputs.",
        {
            "groups": """assert groups(iter('abbc'))==[('b',(1,2)),('a',(0,)),('c',(3,))]""",
            "assign": """assert assign([('b',(1,2)),('a',(0,))],2)=={'b':0,'a':1}
reject(assign,[],1)""",
            "split": """assert split(iter('aba'),2)==[((1,),(0,2)),((0,2),(1,))]""",
        },
    ),
    "bezout": Task(
        "math",
        "bezout(a,b) for signed integers returns (g,x,y) with g=gcd(a,b)>=0 and ax+by=g. Return (0,0,0) on (0,0). solve(a,b,c) uses bezout and returns None if ax+by=c has no integer solution, else a pair with 0<=x<abs(b)/g when b!=0. For b=0 choose y=0 and x=0 if both coefficients are zero. count(rows) consumes a one-shot iterable of triples using solve and returns (number_solvable,sum_of_chosen_x).",
        {
            "bezout": """g,x,y=bezout(-12,8)
assert (g,-12*x+8*y)==(4,4)""",
            "solve": """assert solve(3,5,1)==(2,-1)
assert solve(2,4,3) is None""",
            "count": """assert count(iter([(3,5,1),(2,4,3)]))==(1,2)""",
        },
    ),
    "series": Task(
        "math",
        "diff(xs) consumes one-shot integers and returns tuple of consecutive differences. edge(xs) uses diff to return tuple containing the last element of each nonempty difference level, original first, () for empty. extend(xs,k) uses edge to return tuple of next k values of the unique polynomial of degree < length through consecutive samples, zero for empty. Reject k<0 with ValueError. Use exact integers, no floats.",
        {
            "diff": """assert diff(iter([2,4,8]))==(2,4)""",
            "edge": """assert edge(iter([1,4,9]))==(9,5,2)""",
            "extend": """assert extend(iter([1,4,9]),2)==(16,25)
reject(extend,[], -1)""",
        },
    ),
}
