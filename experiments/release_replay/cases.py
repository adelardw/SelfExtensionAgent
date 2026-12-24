"""Release regressions at function granularity. Hidden checks never enter prompts."""

import ast
from dataclasses import dataclass
from textwrap import dedent

from experiments.field_trial import sources

from . import snapshots


@dataclass(frozen=True)
class Case:
    path: str
    name: str
    issue: str
    imports: str
    public: tuple[str, ...]
    hidden: tuple[str, ...]

    @property
    def repo(self):
        return self.path.split("/")[0]

    @property
    def domain(self):
        return "swe" if self.repo == "networkx" else "ml"

    def code(self, fixed=False):
        root = (sources if fixed else snapshots).tree(self.repo)
        source = (root / self.path).read_text()
        f = next(
            x
            for x in ast.parse(source).body
            if isinstance(x, ast.FunctionDef) and x.name == self.name
        )
        first = f.body[int(ast.get_docstring(f) is not None)]
        body = dedent("\n".join(source.splitlines()[first.lineno - 1 : f.end_lineno]))
        return f"def {self.name}({ast.unparse(f.args)}):", body


NX = "import networkx as nx\n"
NP = "import numpy as np\n"
CASES = {
    "peeling": Case(
        "networkx/algorithms/approximation/density.py",
        "_fractional_peeling",
        "Fractional peeling breaks for graphs whose node labels are not zero-based integers. Arrays are indexed in graph iteration order. Preserve the peeling algorithm.",
        NX,
        (
            """G=nx.complete_graph(['x','y','z'])
idx=dict(zip(G,range(3)))
d,S=f(G,[1.0]*3,[0.5]*6,idx,{e:i for i,e in enumerate(G.to_directed().edges)})
assert d==1 and S==set(G)""",
            """G=nx.path_graph(2)
assert f(G,[.5,.5],[.5,.5],{0:0,1:1},{(0,1):0,(1,0):1})==(.5,{0,1})""",
        ),
        (
            """for labels in [(90,-10,0,5),('end',1,(2,),0),(2,0,3,1)]:
    a,b,c,z=labels
    G=nx.Graph()
    G.add_nodes_from(labels)
    G.add_edges_from([(a,b),(b,c),(c,a),(a,z)])
    assert f(G,[1.5,1.,1.,.5],[.5]*8,dict(zip(G,range(4))),{e:i for i,e in enumerate(G.to_directed().edges)})==(1.,set(labels))""",
            """G=nx.complete_graph(['a','b','c','d'])
G.add_edge('a','tail')
assert f(G,[2.,1.5,1.5,1.5,.5],[.5]*14,dict(zip(G,range(5))),{e:i for i,e in enumerate(G.to_directed().edges)})==(1.5,{'a','b','c','d'})""",
        ),
    ),
    "steiner": Case(
        "networkx/algorithms/approximation/steinertree.py",
        "_kou_steiner_tree",
        "Kou fails on parallel edges with a missing weight attribute. Respect NetworkX shortest path weight semantics and keep the original return type.",
        NX
        + "from itertools import chain\nfrom networkx.utils import pairwise\nfrom networkx.algorithms.approximation.steinertree import _remove_nonterminal_leaves\n",
        (
            """G=nx.MultiGraph()
G.add_edge('s','t',key='a')
G.add_edge('s','t',weight=3)
assert list(f(G,['s','t'],'weight'))==[('s','t')]""",
            """assert len(f(nx.path_graph(4),[0,3],'weight'))==3""",
        ),
        (
            """G=nx.MultiGraph()
G.add_edge(0,1,cost=4)
G.add_edge(0,1)
G.add_edge(1,2,cost=.5)
G.add_edge(0,2,cost=1.6)
assert set(f(G,[0,2],'cost'))=={(0,1),(1,2)}""",
            """with raises(nx.NetworkXError):
    f(nx.empty_graph(2),[0,1],'weight')""",
            """G=nx.MultiGraph()
G.add_edge(0,1,weight=0)
G.add_edge(0,1)
G.add_edge(1,2,weight=.5)
G.add_edge(0,2,weight=.6)
assert set(f(G,[0,2],'weight'))=={(0,1),(1,2)}""",
        ),
    ),
    "degree": Case(
        "networkx/generators/degree_seq.py",
        "degree_sequence_tree",
        "Accept any finite iterable of integer degrees. Reject impossible tree degree sequences with NetworkXError. Return a tree realizing valid inputs including the singleton, with consecutive labels starting at zero. Retain the create_using contract.",
        NX,
        (
            """with raises(nx.NetworkXError):
    f([0,2,2])""",
            """assert list(f(iter([0])))==[0]""",
            """assert sorted(dict(f([1,1,2]).degree).values())==[1,1,2]""",
        ),
        (
            """for seq in ([],[-1,2,3],[0,0],[1,1,1],[0,3,2,1]):
    with raises(nx.NetworkXError):
        f(seq)""",
            """for seq in ([1,1],[1,1,1,3],[1,2,1,3,1],[0]):
    T=f(iter(seq))
    assert nx.is_tree(T) and set(T)==set(range(len(seq)))
    assert sorted(dict(T.degree).values())==sorted(seq)""",
            """with raises(nx.NetworkXError):
    f([0],nx.DiGraph)
G=nx.Graph([(7,8)])
assert f([1,1],G) is G and set(G)=={0,1}""",
        ),
    ),
    "broadcast": Case(
        "networkx/algorithms/broadcasting.py",
        "tree_broadcast_center",
        "Broadcast centers are defined only for trees. The public contract requires nx.NotATree on nonempty invalid inputs. Preserve the time and all centers on trees.",
        NX
        + "from networkx import NetworkXError\nfrom networkx.algorithms.broadcasting import _get_max_broadcast_value,_get_broadcast_centers\n",
        (
            """with raises(nx.NotATree):
    f(nx.cycle_graph(4))""",
            """assert f(nx.path_graph(2))==(1,{0,1})""",
        ),
        (
            """with raises(nx.NotATree):
    f(nx.empty_graph(2))""",
            """assert f(nx.path_graph(1))==(0,{0})""",
            """for n in range(3,10):
    for G in [nx.path_graph(n),nx.star_graph(n)]:
        assert f(G)==nx.tree_broadcast_center(G)""",
        ),
    ),
    "roc": Case(
        "sklearn/metrics/_ranking.py",
        "_binary_roc_auc_score",
        "Single-class folds crash model selection. Follow the new undefined metric contract by emitting UndefinedMetricWarning and returning NaN. Retain support for weights and partial AUC.",
        NP
        + "import warnings\nfrom sklearn.exceptions import UndefinedMetricWarning\nfrom sklearn.metrics import roc_curve,auc\n",
        (
            """with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter('always')
    assert np.isnan(f([1,1],[.2,.1]))
    assert len(caught)==1 and caught[0].category is UndefinedMetricWarning""",
            """assert f([0,1],[.1,.9])==1""",
        ),
        (
            """with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter('always')
    assert np.isnan(f(np.zeros(4),np.arange(4),max_fpr=.3))
    assert caught[0].category is UndefinedMetricWarning""",
            """assert np.isclose(f([0,1,0,1],[.9,.8,.2,.6],max_fpr=.5),1/3)
assert np.isclose(f([0,1,0,1],[.9,.8,.2,.6],sample_weight=[3,1,1,1]),.25)""",
            """with raises(ValueError):
    f([1,0],[0,1],max_fpr=-1)""",
        ),
    ),
    "fit": Case(
        "sklearn/utils/validation.py",
        "has_fit_parameter",
        "Querying an object with no fit method should yield False. Match explicitly declared parameters only.",
        "from inspect import signature\n",
        (
            """assert f(object(),'alpha') is False""",
            """class M:
    def fit(self,X,y=None): pass
assert f(M(),'y') is True""",
        ),
        (
            """class Est:
    def fit(self,X,*,weight=1,**kwargs): pass
assert f(Est(),'weight') is True and f(Est(),'y') is False""",
            """class Est:
    def fit(self, X): pass
assert f(Est(),'self') is False and f(Est(),'X') is True""",
        ),
    ),
    "log": Case(
        "sklearn/metrics/_regression.py",
        "root_mean_squared_log_error",
        "RMSLE rejects negative targets even where log1p is well defined. Correct the domain of both targets and predictions, preserving weighted multioutput behavior and error handling.",
        NP
        + "from sklearn.metrics._regression import _check_reg_targets,root_mean_squared_error\nfrom sklearn.utils.validation import check_consistent_length\n",
        (
            """assert np.isclose(f([-.5],[0]),np.log(2))""",
            """with raises(ValueError):
    f([0],[-1])""",
            """assert f([0,1],[0,1])==0""",
        ),
        (
            """for a,b in [([-1],[0]),([0],[-1.001]),([-1.01],[1])]:
    with raises(ValueError):
        f(a,b)""",
            """a=np.array([[0,1],[-.2,0]])
b=np.array([[-.9,.1],[0,1]])
expected=np.sqrt(np.average((np.log1p(a)-np.log1p(b))**2,axis=0,weights=[2,1]))
assert np.allclose(f(a,b,sample_weight=[2,1],multioutput='raw_values'),expected)""",
            """with raises(ValueError):
    f([0],[0],sample_weight=[1,1])""",
        ),
    ),
    "masked": Case(
        "sklearn/model_selection/_search.py",
        "_yield_masked_array_for_each_param",
        "Building masked parameter arrays can trigger invalid floating point casts on uninitialized memory. Preserve parameter dtypes, missing masks and heterogeneous object values. No warning suppression.",
        NP + "from collections import defaultdict\nfrom numpy.ma import MaskedArray\n",
        (
            """# Simulate a recycled allocator buffer containing NaNs.
from unittest.mock import patch
import warnings
old=np.empty
def allocate(*a,**kw):
    x=old(*a,**kw)
    if x.dtype.kind=='f': x.fill(np.nan)
    return x
with patch.object(np,'empty',allocate),warnings.catch_warnings():
    warnings.simplefilter('error',RuntimeWarning)
    x=dict(f([{'a':1},{},{'a':3}]))['param_a']
    assert x.dtype.kind=='i' and x.mask.tolist()==[False,True,False]""",
            """assert list(f([]))==[]""",
        ),
        (
            """m=dict(f([{'x':(1,2)},{'x':(3,4)},{}]))['param_x']
assert m.dtype==object and m.shape==(3,) and m[0]==(1,2) and m.mask.tolist()==[False,False,True]""",
            """p=dict(f([{'s':'a','f':.25},{'s':None,'f':.125}]))
assert p['param_s'].dtype==object and p['param_s'][1] is None
assert p['param_f'].dtype.kind=='f' and p['param_f'][0]==.25""",
        ),
    ),
}
