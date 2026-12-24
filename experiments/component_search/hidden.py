"""Independent acceptance examples. Never imported during generation or search."""

TESTS = {
    "ledger": """assert cents('90.09')==9009 and cents('-0.01')==-1
assert cents('1'+'0'*55+'.10')==10**57+10
for v in ('1.006','+','0.1\\n','９','1e4','-.2','- 1'): reject(cents,v)
for n in range(-23,24):
 for k in range(1,8):
  x=split(n,k)
  assert len(x)==k and sum(x)==n and max(x)-min(x)<=1 and list(map(abs,x))==sorted(map(abs,x),reverse=True)
assert shares(iter(['0.01','0.01','-0.01','2.96']),3)==[100,99,98]""",
    "traffic": """for bad in ('01ms','3 s','2s\\n','+2s','2MS','١ms','1.0s','-0s','ms'): reject(parse,bad)
assert parse('0ms')==parse('0s')==0
for k in range(9):
 for a in range(11):
  for m in (0,11,101): assert retry(k,a,m)==min(a<<k,m)
assert retry(1500,2,7)==7 and retry(1500,0,9)==0
assert schedule(-1,iter(['0ms','2ms','3ms','1s']),8)==[-1,3,11,19]""",
    "routing": """assert parts('/..x/..././/q/%2F')==('..x','...','q','%2F')
for bad in ('abc','/a/b/../../../c','/a#b','/a?b',''): reject(parts,bad)
assert match(('a',),()) is None and match((),())=={}
assert route('/a/./b/../c',iter(['/:x/:x','/a/:v','/a/c/','/a/c']))==(2,{})
assert route('/a/a',['/:x/:x','/:x/:y'])==(0,{'x':'a'})
assert route('/',iter(['/a','/']))==(1,{}) and route('/a',[]) is None""",
    "ranking": """assert blocks(iter([]))==[] and ap([])==0
for seed in range(1,30):
 data=[((j*j+seed)%4,(j*seed+1)%3==0) for j in range(seed)]
 pos=[s for s,p in data if p]
 expected=sum(sum(x>=s for x in pos)/sum(x>=s for x,_ in data) for s in pos)/max(1,len(pos))
 assert abs(ap(blocks(iter(data)))-expected)<1e-10
 assert abs(macro(iter([(0,s,p) for s,p in data]+[(1,12,0)]))-expected/2)<1e-10
assert macro([])==0""",
    "calibration": """for x in (-0.001,1.001,float('inf'),float('-inf')): reject(bin_id,x,4)
reject(bin_id,0.5,0)
assert ece([],7)==0 and bin_id(0,2)==0
for k in (1,2,4,8):
 rows=[(j/16,j%2,1+j%4) for j in range(17)]
 groups=[[r for r in rows if min(k-1,int(r[0]*k))==i] for i in range(k)]
 expected=sum(abs(sum(w*(y-p) for p,y,w in group)) for group in groups)/sum(r[2] for r in rows)
 assert abs(ece(iter(rows),k)-expected)<1e-10""",
    "f1": """assert aggregate(iter([]),2)==(0,0)
reject(fbeta,0,1,1,-1)
for b in (0.25,1,3):
 for size in range(1,23):
  data=[(i%5,(i+2)%3) for i in range(size)]
  truth, pred=zip(*data)
  labels=set(truth+pred)
  vals=[(1+b*b)*data.count((x,x))/(pred.count(x)+b*b*truth.count(x)) for x in labels]
  m,a=aggregate(iter(data),b)
  assert abs(m-sum(x==y for x,y in data)/size)<1e-10 and abs(a-sum(vals)/len(vals))<1e-10""",
    "residues": """from math import lcm
reject(inverse,2,0)
for i in range(1,8):
 for j in range(1,9):
  for a in range(-5,5):
   rows=[(a,i),(2,j),(-2,4)]
   m=lcm(i,j,4)
   expected=next(((x,m) for x in range(m) if all((x-r)%d==0 for r,d in rows)),None)
   assert system(iter(rows))==expected""",
    "rational": """from fractions import Fraction
for d in (-8,-3,2,5,12):
 rows=[(a,d) for a in range(-17,15)]+[(10**80+7,d)]
 for a,b in rows: assert nearest(a,b)==round(Fraction(a,b))
 expected=sum(Fraction(a,b)-round(Fraction(a,b)) for a,b in rows)
 assert balance(iter(rows))==(expected.numerator,expected.denominator)
assert balance([])==(0,1)""",
    "polynomial": """for m in (2,4,7,10):
 for n in range(6):
  for a in ([],[0],[1,1],[0,2,0],[-1,2,1]):
   x=[1]
   for _ in range(n):
    v=[0]*(len(x)+len(a))
    for i,r in enumerate(x):
     for j,s in enumerate(a): v[i+j]=(v[i+j]+r*s)%m
    x=v
   while x and x[-1]==0: x.pop()
   assert power(iter(a),n,m)==tuple(x)
reject(trim,[],1)""",
}
