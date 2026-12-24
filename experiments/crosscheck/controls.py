"""Sanity checks for graders only, never supplied to solvers."""

CONTROL = {
    "span": """def balanced_span(x):
 d={0:-1};s=best=0
 for i,v in enumerate(x):
  s+=(v>0)-(v<0)
  best=max(best,i-d.setdefault(s,i))
 return best
""",
    "inversions": """def weak_inversions(x):
 ranks={v:i+1 for i,v in enumerate(sorted(set(x)))}
 tree=[0]*(len(ranks)+1)
 total=0
 for x_i in reversed(x):
  i=ranks[x_i]
  while i:
   total+=tree[i]
   i-=i&-i
  i=ranks[x_i]
  while i<len(tree):
   tree[i]+=1
   i+=i&-i
 return total
""",
    "rotation": """def rotation_offset(x):
 n=len(x);i,j,k=0,1,0
 while i<n and j<n and k<n:
  a,b=x[(i+k)%n],x[(j+k)%n]
  if a==b:k+=1;continue
  if a>b:i=max(i+k+1,j+1)
  else:j=max(j+k+1,i+1)
  k=0
 return min(i,j)
""",
    "rectangle": """def positive_area(x):
 stack=[];best=0
 for j,v in enumerate(x+[0]):
  i=j;v=max(0,v)
  while stack and stack[-1][1]>v:
   i,h=stack.pop()
   best=max(best,(j-i)*h)
  stack.append((i,v))
 return best
""",
    "isotonic": """import numpy as np
def monotone_fit(x):
 q=[]
 for v in x:
  q.append((float(v),1))
  while len(q)>1 and q[-2][0]*q[-1][1]>q[-1][0]*q[-2][1]:
   a,b=q.pop();c,d=q.pop();q.append((a+c,b+d))
 return np.array([s/k for s,k in q for i in range(k)])
""",
    "jackknife": """import numpy as np
def jackknife_medians(x):
 n=len(x)
 if n==1:return np.zeros(1)
 order=np.argsort(x)
 z=x[order].astype(float)
 def at(k):return np.where(np.arange(n)<=k,z[k+1],z[k])
 a=np.empty(n)
 a[order]=.5*(at((n-2)//2)+at((n-1)//2))
 return a
""",
    "logmass": """import numpy as np
def excluded_logmass(x):
 if len(x)==1:return np.zeros(1)
 a=np.logaddexp.accumulate(np.r_[-np.inf,x])
 b=np.logaddexp.accumulate(np.r_[-np.inf,x[::-1]])[::-1]
 return np.logaddexp(a[:-1],b[1:])
""",
    "robust": """import numpy as np
def trimmed_residuals(x):
 k=len(x)//4
 a=np.sort(x)[k:len(x)-k]
 return (x-a.mean())/a.std() if a.std() else np.zeros(len(x))
""",
}
