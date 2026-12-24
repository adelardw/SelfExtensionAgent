"""Public contracts and separately executed correctness tests. No generated solutions here."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Case:
    domain: str
    targets: tuple[str, ...]
    prompt: str
    public: str
    independent: str

    def goal(self):
        return (
            "Create "
            + " and ".join(self.targets)
            + ". "
            + self.prompt
            + "\nUse pure deterministic Python, only stdlib and sibling modules. Do not mutate inputs. "
            "All properties below or above are required. Run check public then finish.\nPublic tests:\n"
            + self.public
        )


CASES = {
    "nearest": Case(
        "algorithms",
        ("distances.py",),
        """Implement nearest(x) returning for each position in a list of integers the distance to the nearest strictly smaller value on either side, or -1 if none. Linear time. Also implement slow(x), an independent simple exhaustive version for short inputs.
nearest(x) == slow(x) for all integer lists.""",
        """from distances import nearest,slow
assert nearest([2,1,3])==[1,-1,1]
assert slow([1,2])==[-1,1]""",
        """import itertools
for k in range(7):
 for z in itertools.product((-2,0,1), repeat=k):
  v=list(z)
  ans=[min((abs(i-j) for j,t in enumerate(z) if t<a),default=-1) for i,a in enumerate(z)]
  assert nearest(v)==ans==slow(v) and tuple(v)==z
assert nearest([2]*45000+[1])==list(range(45000,0,-1))+[-1]""",
    ),
    "bracelet": Case(
        "algorithms",
        ("rings.py",),
        """Implement canon(x), returning the lexicographically smallest list among all rotations of x and all rotations of its reversal. Empty maps to empty. Linear time for long inputs. Also implement oracle(x), an independent exhaustive version on short inputs.
canon(x) == oracle(x) for all integer lists.
canon(canon(x)) == canon(x) for all integer lists.""",
        """from rings import canon,oracle
assert canon([2,3,1])==[1,2,3]==oracle([2,3,1])""",
        """import itertools
for k in range(7):
 for a in itertools.product([-3,1,2],repeat=k):
  x=list(a)
  r=list(min((w[j:]+w[:j] for w in [a,a[::-1]] for j in range(k)),default=()))
  assert canon(x)==r==oracle(x) and tuple(x)==a
assert canon([2]*50000+[1])==[1]+[2]*50000""",
    ),
    "overlap": Case(
        "algorithms",
        ("slices.py",),
        """Implement border(x,y), length of longest suffix of string x equal to a prefix of string y, including full lengths. O(len(x)+len(y)), arbitrary Unicode. Also direct(x,y), exhaustive for short inputs.
border(x,y) == direct(x,y) for all strings.
border(x,x) == len(x) for all strings.""",
        """from slices import border,direct
assert border("north","thaw")==direct("north","thaw")==2""",
        r"""import itertools
words=[''.join(t) for k in range(4) for t in itertools.product('a#\0β',repeat=k)]
for a,b in itertools.product(words,repeat=2):
 n=max(i for i in range(len(b)+1) if a.endswith(b[:i]))
 assert border(a,b)==n==direct(a,b)
assert border("z"*75000,"a"*75000)==0""",
    ),
    "paths": Case(
        "project",
        ("escaping.py", "columns.py"),
        """In escaping.py implement escape(s) for one field: replace ~ with ~0 and / with ~1, and its inverse unescape(s). In columns.py import these helpers and implement pack(xs) and unpack(s) for a list of strings: concatenate slash-prefixed escaped fields (empty list maps to empty string). In columns.py also implement single(s) returning unpack(pack([s]))[0].
unescape(escape(x)) == x for all strings.
single(x) == x for all strings.""",
        """from escaping import escape,unescape
from columns import pack,unpack,single
assert pack(["a/b","~"])=="/a~1b/~0"
assert single("field")=="field" """,
        r"""import itertools
for n in range(4):
 for items in itertools.product(["","~1","/~","~0/","~01","a//","😀","z\n"],repeat=n):
  encoded=''.join('/'+s.replace('~','~0').replace('/','~1') for s in items)
  assert pack(list(items))==encoded and unpack(encoded)==list(items)
  for s in items:
   assert escape(s)==s.replace('~','~0').replace('/','~1') and unescape(escape(s))==s==single(s)""",
    ),
    "frames": Case(
        "project",
        ("varints.py", "wire.py"),
        """In varints.py implement encode(x) and decode(b) for arbitrary signed integers. Zigzag (0,-1,1,-2,2 maps to 0,1,2,3,4), then unsigned LEB128 bytes, low group first. In wire.py import both and implement frame(xs) concatenating encoded integers to bytes and parse(b) returning the list. Incomplete trailing varint raises ValueError.
decode(encode(x)) == x for all integers.
parse(frame(x)) == x for all integer lists.""",
        """from varints import encode,decode
from wire import parse,frame
assert frame([0,-1,1])==bytes([0,1,2])
assert parse(frame([3]))==[3]""",
        """import itertools
for n in [0,1,6,7,8,15,32,63,64,70,130]:
 for d in [-1,0,1]:
  x=(1<<n)+d
  a=[x,-x,0,x+1,-x-1]
  parts=[]
  for t in a:
   z=2*abs(t)-int(t<0)
   g=[(z>>k)&127 for k in range(0,max(z.bit_length(),1),7)]
   b=bytes([j|128 for j in g[:-1]]+g[-1:])
   assert encode(t)==b and decode(b)==t
   parts.append(b)
  assert parse(b''.join(parts))==a and frame(a)==b''.join(parts)
assert parse(b'')==[] and frame([])==b''
try:parse(bytes([10,128]))
except ValueError:pass
else:raise AssertionError""",
    ),
    "events": Case(
        "project",
        ("clockmath.py", "batcher.py"),
        """In clockmath.py implement bucket(t,w) returning the start of the width w interval [kw,(k+1)w) containing integer t including negative t. Positive integer w. In batcher.py import bucket and implement groups(items,w) taking a list of (time,value) pairs and returning a list of (start,list_of_values) sorted by start; within a bucket preserve original input order. No empty buckets.""",
        """from batcher import groups
from clockmath import bucket
assert groups([(4,'a'),(1,'b')],3)==[(0,['b']),(3,['a'])]""",
        """import random
rng=random.Random(93)
for w in range(1,9):
 for k in range(25):
  x=[(rng.randrange(-9,10),j) for j in range(k)]
  ans=[(i,[j for t,j in x if i<=t<i+w]) for i in range(-10*w,10*w,w) if any(i<=t<i+w for t,j in x)]
  assert groups(x.copy(),w)==ans
  assert bucket(-10**32,w)==(-10**32)//w*w""",
    ),
    "simplex": Case(
        "science",
        ("projection.py",),
        """Implement project(x), Euclidean nearest point of the probability simplex (nonnegative components summing to 1) to a nonempty list of finite floats. Return a Python list, O(n log n) or better. ~= means abs 1e-9 or relative 1e-7.
sum(project(x)) ~= 1 for all nonempty real vectors.
project(project(x)) ~= project(x) for all nonempty real vectors.
project(sorted(x)) ~= sorted(project(x)) for all nonempty real vectors.""",
        """from projection import project
assert project([0.,0.])==[0.5,0.5]""",
        """import random,math
r=random.Random(29)
for n in range(1,28):
 for x in [[r.uniform(-5,5) for _ in range(n)],[10.**12]*n,[0.1]*n,[-2.2]*n]:
  p=project(x.copy())
  assert type(p) is list and len(p)==len(x) and min(p)>=-1e-10 and math.isclose(sum(p),1,abs_tol=1e-8)
  for i,t in enumerate(p):
   if t>1e-9:
    for j,u in enumerate(p):
     assert (x[i]-x[j])-(t-u)>=-1e-8""",
    ),
    "thermal": Case(
        "science",
        ("thermo.py",),
        """Implement probabilities(x), normalized Boltzmann weights proportional to exp(-x[i]), and free(x), the negative log partition function -log(sum(exp(-x[i]))). Handle large magnitudes stably. Inputs are nonempty lists of finite floats, outputs list and float. Implement shift(x) returning a new list with 512 added to each element. ~= means abs 1e-9 or relative 1e-7.
sum(probabilities(x)) ~= 1 for all nonempty real vectors.
probabilities(shift(x)) ~= probabilities(x) for all nonempty real vectors.
free(shift(x)) ~= free(x)+512 for all nonempty real vectors.""",
        """from thermo import probabilities,free,shift
import math
assert probabilities([0.,0.])==[0.5,0.5] and math.isclose(free([0.,0.]),-math.log(2))""",
        """from decimal import Decimal,localcontext
with localcontext() as c:
 c.prec=55
 for a in [[1.,2.,3.],[1e4,1e4+1],[-3000.,-3000.01,-5000.],[8.],[-12.,2.,0.]]:
  w=[Decimal(-v).exp() for v in a]
  p=probabilities(a.copy())
  assert len(a)==len(p) and shift(a[:])==[v+512 for v in a]
  assert all(math.isclose(x,float(y/sum(w)),abs_tol=1e-12) for x,y in zip(p,w))
  assert math.isclose(free(a.copy()),-float(sum(w).ln()),abs_tol=1e-9)""",
    ),
    "diffusion": Case(
        "science",
        ("stencil.py", "integrator.py"),
        """In stencil.py implement lap(x), a 1D periodic discrete Laplacian: left plus right minus twice self. In integrator.py import lap and implement step(x) for one explicit Euler diffusion step with coefficient 1/4, and evolve(x,n) for n steps including n=0. Nonempty lists of floats in and new Python lists out. ~= means abs 1e-9 or relative 1e-7.
sum(lap(x)) ~= 0 for all nonempty real vectors.
sum(step(x)) ~= sum(x) for all nonempty real vectors.
evolve(x,2) ~= step(step(x)) for all nonempty real vectors.""",
        """from stencil import lap
from integrator import step,evolve
assert lap([0.,1.,0.])==[1.,-2.,1.]
assert evolve([0.,1.,0.],1)==[.25,.5,.25]""",
        """import random,math
rng=random.Random(8)
for m in range(1,18):
 start=[rng.uniform(-1e3,1e3) for _ in range(m)]
 cur=start.copy()
 for n in range(6):
  out=evolve(start.copy(),n)
  assert len(out)==m and all(math.isclose(i,j,abs_tol=1e-9) for i,j in zip(out,cur))
  nxt=[0.]*m
  for i,v in enumerate(cur):
   for j,w in [(-1,.25),(0,.5),(1,.25)]:nxt[(i+j)%m]+=w*v
  assert all(math.isclose(i,j,abs_tol=1e-9) for i,j in zip(step(cur[:]),nxt))
  assert all(math.isclose(i,4*(j-k),abs_tol=1e-9) for i,j,k in zip(lap(cur[:]),nxt,cur))
  cur=nxt""",
    ),
}
