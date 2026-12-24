"""Frozen post-selection checks. Never included in generation."""

EXTRA = {
    "tokens": r"""for parts in ([''],['',''],['\\','|','\\|',' a ',''],['a','b','||']):
 encoded='|'.join(t.replace('\\','\\\\').replace('|','\\|') for t in parts)
 assert pack(iter(parts))==encoded and fields(encoded)==parts
for s in ('\\q','x\\0','|\\'): reject(fields,s)
assert select(iter([]),0)==''
reject(select,[], -1)
reject(select,['a|b','c'],1)
assert select(iter([r'a\|b|c',r'\\|d']),0)==r'a\|b|\\'""",
    "cache": r"""for s in ('R:','R:s\n','R:ä','W:A','R:'+'a'*17,'R:２','R:x:'): reject(decode,s)
assert decode('W:'+'b'*16)==('W','b'*16)
reject(touch,(),'a',-1)
reject(tally,[],-1)
for cap in range(5):
 log=['W:a','W:b','R:a','R:c','R:a','W:a','R:b','R:b']
 keys=[]
 hits=misses=0
 for op,_,name in log:
  if op=='R':
   if name in keys: hits+=1
   else: misses+=1
  keys=([name]+[v for v in keys if v!=name])[:cap]
 assert tally(iter(log),cap)==(hits,misses,tuple(keys))""",
    "weighted": """for n in range(1,20):
 data=[(i%4-2,i%5) for i in range(n)]
 full=sorted(v for v,w in data for _ in range(w))
 assert summary(iter(data))==(tuple(full[(len(full)*p-1)//4] for p in (1,2,3)) if full else None)
k=10**30
assert quantile([(1,k),(2,k+1)],1,2)==2
assert quantile([(1,3),(4,1)],0,7)==1
for p,q in ((-1,2),(2,1),(0,0)): reject(quantile,[(1,2)],p,q)
reject(compress,[(1,5),(1,-1)])""",
    "folds": """reject(split,[],1)
for data in ('','x','bacabcad','xxxaaazzzzzpppbb'):
 for k in (2,3,7):
  test=[[] for _ in range(k)]
  for key in sorted(set(data),key=lambda c:(-data.count(c),data.index(c))):
   min(test,key=len).extend(i for i,c in enumerate(data) if c==key)
  expected=[(tuple(i for i in range(len(data)) if i not in s),tuple(sorted(s))) for s in test]
  assert split(iter(data),k)==expected""",
    "bezout": """from math import gcd
assert bezout(0,0)==(0,0,0)
rows=[]
n=total=0
for a in range(-5,6):
 for b in range(-5,6):
  g,x,y=bezout(a,b)
  assert g==gcd(a,b)==a*x+b*y
  for c in range(-6,7):
   rows.append((a,b,c))
   r=solve(a,b,c)
   if (not g and c) or (g and c%g): assert r is None
   else:
    x,y=r
    assert a*x+b*y==c
    if b: assert 0<=x<abs(b)//g
    else: assert y==0 and (a or x==0)
    n+=1
    total+=x
assert count(iter(rows))==(n,total)""",
    "series": """assert edge(iter([]))==diff([])==()
assert extend([],3)==(0,0,0)
for d in range(6):
 f=lambda x: 10**40-3*(x+2)**d
 for n in (d+1,d+4):
  assert extend((f(i) for i in range(n)),8)==tuple(f(i) for i in range(n,n+8))
  assert len(edge(f(i) for i in range(n)))==n
  assert extend([2],0)==()""",
}
