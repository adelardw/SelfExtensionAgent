CONTROL = {
    "ridge": """def zig_length(x):
 best=run=1
 d=0
 for a,b in zip(x,x[1:]):
  t=b-a
  run=run+1 if d*t<0 else 2 if t else 1
  d=t
  best=max(best,run)
 return best""",
    "pairs": """from collections import Counter
def inside_pairs(x):
 d=Counter()
 a=0
 for t in x:
  a+=d[t*2]
  d[t]+=1
 return a""",
    "nearest": """def most_frequent_prefix(x):
 seen={}
 count={}
 y=[]
 best=x[0]
 for i,v in enumerate(x):
  seen.setdefault(v,i)
  count[v]=count.get(v,0)+1
  best=max([best,v],key=lambda t:(count[t],-seen[t]))
  y.append(best)
 return y""",
    "weights": """import numpy as np
def mass_entropy(x):
 t=x-x.max()
 p=np.exp(t)
 return np.log(p.sum())-np.dot(t,p/p.sum())""",
    "loss": """import numpy as np
def smooth_penalty(x):
 return x*(x/(np.hypot(1.,x)+1.))""",
    "balance": """import numpy as np
def tile_weights(x):
 _,i,n=np.unique(x,return_inverse=True,return_counts=True)
 return 1/(len(n)*n[i])""",
    "bounds": "  omega",
    "morphism": "  simp [Function.comp_def]",
    "fusion": "  exact ⟨fun h => ⟨fun x => (h x).1,fun x => (h x).2⟩,fun h x => ⟨h.1 x,h.2 x⟩⟩",
}
