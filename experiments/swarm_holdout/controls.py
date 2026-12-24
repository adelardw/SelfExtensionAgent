"""Known-good controls for the scorer. Never included in solver workspaces."""

CONTROL = {
    "frontier": """import networkx as nx
def rebuild(nodes,edges,changed):
 v=list(nodes); e=list(edges); a=set(changed)
 if not (a|{x for pair in e for x in pair})<=set(v):raise ValueError()
 G=nx.DiGraph()
 G.add_nodes_from(v)
 G.add_edges_from(e)
 for x in list(a):a.update(nx.descendants(G,x))
 try:return [sorted(w,key=v.index) for w in nx.topological_generations(G.subgraph(a))]
 except nx.NetworkXUnfeasible:raise ValueError()
""",
    "dense": """def canonical(x):return sorted(sorted(x),key=abs)
def offsets(x):
 r=[]
 for i,v in enumerate(canonical(x)):
  if r and r[-1][0]==abs(v):r[-1]=(abs(v),r[-1][1],i+1)
  else:r.append((abs(v),i,i+1))
 return r
""",
    "frames": """def pack(x):return ''.join(str(len(v))+':'+v for v in x)
def unpack(s):
 r=[]
 while s:
  a,sep,t=s.partition(':')
  n=int(a)
  if not sep or str(n)!=a or n<0 or n>len(t):raise ValueError()
  r.append(t[:n]);s=t[n:]
 return r
""",
    "reliability": """import numpy as np
def table(y,p,w,n):
 t=np.zeros((n,3))
 for i in range(n):
  b=np.minimum((np.array(p)*n).astype(int),n-1)==i
  u=np.array(w)*b
  if u.sum():t[i]=[u.sum(),np.average(p,weights=u),np.average(y,weights=u)]
 return t
def gap(y,p,w,n):
 t=table(y,p,w,n)
 if not t[:,0].sum():raise ValueError()
 return np.average(abs(t[:,1]-t[:,2]),weights=t[:,0])
""",
    "robust": """import numpy as np
def fit(X):
 q,m,r=np.nanpercentile(X,[25,50,75],axis=0)
 return np.nan_to_num(m),np.where(r>q,r-q,1)
def transform(X,Z):
 m,s=fit(X)
 return np.clip((np.where(np.isnan(Z),m,Z)-m)/s,-3,3)
""",
    "prototype": """import numpy as np
def centers(X,y):
 l=np.unique(y)
 return l,np.array([X[y==i].mean(0) for i in l])
def predict(X,y,Z):
 l,c=centers(X,y)
 return l[np.argmin([np.sum((Z-v)**2,axis=1) for v in c],axis=0)]
""",
    "mirror": "  simp [List.map_reverse]",
    "splice": "  rw [List.append_assoc, ← List.drop_drop, List.take_append_drop, List.take_append_drop]",
    "zipmap": """  induction xs generalizing ys with
  | nil => simp
  | cons x xs ih => cases ys <;> simp [ih]""",
}
