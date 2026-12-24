"""Test the graders before inference. No imports from this file in the runtime."""

import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory

from .checks import copy_deps, grade
from .tasks import CASES

CONTROL = {
    "components": """from sympy.utilities.iterables import strongly_connected_components
def blocks(vertices, edges):
 v=list(vertices);e=list(edges);d={k:i for i,k in enumerate(v)}
 if any(x not in d or y not in d for x,y in e):raise ValueError()
 return sorted([sorted(c,key=d.get) for c in strongly_connected_components((v,e))], key=lambda c:d[c[0]])
def layers(vertices,edges):
 e=list(edges);p=blocks(vertices,e);r=[];done=set()
 while p:
  w=[c for c in p if all(a in c or a in done for a,b in e if b in c)]
  assert w
  done.update(a for c in w for a in c);p=[c for c in p if c not in w];r.append(w)
 return r
""",
    "gather": """from pandas.core.indexers.utils import validate_indices
from pandas.api.extensions import take
import numpy as np
def compose(first,second,n):
 validate_indices(first,n);validate_indices(second,len(first))
 return np.array([-1 if v==-1 else first[v] for v in second],dtype=np.intp)
def gather(values,first,second,fill):return take(values,compose(first,second,len(values)),allow_fill=True,fill_value=fill)
""",
    "oof": """import numpy as np
from sklearn.base import clone
from sklearn.model_selection import LeaveOneGroupOut
def aligned(estimator,X,classes):
 p=estimator.predict_proba(X)
 return p @ (estimator.classes_[:,None]==classes)
def out_of_fold(estimator,X,y,groups):
 c=np.unique(y);p=np.empty((len(X),len(c)))
 for tr,te in LeaveOneGroupOut().split(X,y,groups):
  p[te]=aligned(clone(estimator).fit(X[tr],y[tr]),X[te],c)
 return p
""",
    "ranking": """import numpy as np
from sklearn.metrics import average_precision_score,roc_auc_score
def query_metrics(y,scores,weights):
 if len(set(y))<2:return None
 return tuple(f(y,scores,sample_weight=weights) for f in (average_precision_score,roc_auc_score))
def macro_metrics(y,scores,weights,groups):
 out=[]
 for k in set(groups):
  m=groups==k;r=query_metrics(y[m],scores[m],weights[m])
  if r is not None:out.append(r)
 if not out:raise ValueError
 return (*np.mean(out,axis=0),len(out))
""",
    "erase": """  constructor
  · simp [HashMap.getElem?_insert, HashMap.getElem?_erase, h]
  · simp [HashMap.size_insert]
""",
    "window": """  constructor
  · rw [List.append_assoc, ← List.drop_drop, List.take_append_drop, List.take_append_drop]
  · simp only [List.length_take, List.length_drop]
    omega
""",
}


async def check():
    with TemporaryDirectory() as d:
        root = Path(d).resolve()
        copy_deps(root)
        for k, c in CASES.items():
            pos = await grade(c, CONTROL[k], True, root)
            neg = await grade(
                c,
                "  rfl" if c.domain == "lean" else "raise AssertionError()",
                True,
                root,
            )
            print(
                k,
                pos["ok"],
                neg["ok"],
                "" if pos["ok"] else pos["output"][-630:],
                flush=True,
            )
            if not pos["ok"] or neg["ok"]:
                raise RuntimeError("control mismatch")


if __name__ == "__main__":
    asyncio.run(check())
