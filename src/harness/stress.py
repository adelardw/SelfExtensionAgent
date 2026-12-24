"""Model-independent challenges. Findings can veto credit, never certify a program."""

from __future__ import annotations

import ast
import json
import re
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory

from src.security.integrity import require_integrity
from src.security.sensitive import guard_text

from .action_policy import Option, Room, rank
from .probes import Law
from .verification import HEADER, examples, mutations

# Only these closed probes reach the runner. No strings taken from descriptions.
SCALES = (
    (0.0, -2048.0, 1.0),
    (1.0e-12, -1.0e-10, 0.0),
    (2.0e16,) * 3,
    (1.0e17, 1.0, -0.5, 2.0),
    (1.0e-40, -2.0e-40, 4.0e-40),
    (-1.0e160, 1.0e160, 0.5),
    (2.0**48, 2.0**48 + 1.0, 2.0**48 - 1.0),
    (-1.0e-60, 3.0e70, -3.0e70, 1.0),
    (0.0, 0.0, -1.0e4, 1.0e4),
    (-1.0e24,) * 7,
    (1.0e-140,),
    (-1.0e180, 3.0e-140, 0.0),
    (1.0e-190, -3.0e-190, 2.0e-190),
    (4.0e200, -3.0e200, 0.0),
)
# Separate hold-back for replacements only. Powers of two scale exactly.
RAYS = ((-1.0, 0.5, 0.0), (0.25, 1.0), (-1.0,))
TAIL = tuple(tuple(a * (2.0**k) for a in ray) for ray in RAYS for k in (960, -960))
PATTERNS = (
    (0, 1, 2),
    (3, 2, 1),
    (2, 1, 1, 2, 0),
    (0, 2, 0, 0, 1, 1),
    (2, 2, 1, 0, 1, 2),
    (0, 1, 1, 0),
    (1, 0, 0, -1),
    (2, -2, -2, 2),
    (1, 1, 0, 2, 2, 0),
    (0, 0, 0, 0, 1),
    (0, -1, 0, 1, 2, -1),
    (0, 1, 2, 2, 3, 2, 1, 0),
)
RULES = (
    "exception",
    "nonfinite",
    "precision",
    "mass",
    "unit",
    "scale",
    "collapse",
    "growth",
)
ADVICE = {
    "exception": "Handle every valid input, including extremes. Check domains of intermediate operations.",
    "nonfinite": "The output contained NaN or infinity. Avoid overflowing intermediates, zero denominators and undefined limits. Rescale before arithmetic.",
    "precision": "Changing precision changed the result. Avoid subtraction of rounded totals and cancellation. Rescale or center first.",
    "mass": "The output missed the requested unit sum. Remove common offsets before arithmetic and check conservation.",
    "unit": "A nonzero input lost the required unit norm. Scale by max(abs(x)) before computing a norm. Handle zero separately.",
    "scale": "A stable scaling pattern of the output broke at large magnitudes. Avoid clipping inputs or outputs. Use a normalized computation, then restore units.",
    "collapse": "Intermediate overflow coincided with a finite zero. Avoid forming large powers before division. Factor out scale or use stable norm primitives.",
    "growth": "Python line counts grew superlinearly. Replace repeated scans with maintained state. Check amortized work on distinct and repeated inputs.",
}


@dataclass(frozen=True)
class Plan:
    name: str
    arrays: bool
    growth: bool
    mass: bool
    unit: bool = False


def plan(task):
    if len(task) > 6000 or len(headers := HEADER.findall(task)) != 1:
        return None
    name, arg, description = headers[0]
    arg = arg.strip()
    if not arg.isidentifier():
        return None
    domains = re.findall(
        r"(?m)^"
        + re.escape(f"{name}({arg})")
        + r" (?:accepts|is defined for) (?:any |all )?nonempty (integer lists|real vectors)\.?[ \t]*$",
        task,
    )
    if len(domains) != 1:
        return None
    arrays = domains[0] == "real vectors"
    growth = bool(re.search(r"\blinear time\b|\bO\(n\)", description, re.IGNORECASE))
    if arrays and re.search(
        r"\b(?:nan|inf|infinity|infinite|nonfinite)\b", task, re.IGNORECASE
    ):
        return None
    mass = arrays and bool(
        re.search(r"\bsum(?:s)? (?:to )?1\b(?!\.\d)", description, re.IGNORECASE)
    )
    # Apply output laws only when explicitly promised for the returned vector.
    unit = arrays and bool(
        re.search(
            r"\breturns? (?:a |an )?(?:float )?(?:numpy )?vector (?:with|of|having) (?:a )?"
            r"(?:unit (?:euclidean |l2 )?norm|(?:euclidean|l2) norm (?:of )?(?:one|1(?!\.\d)))\b",
            description,
            re.IGNORECASE,
        )
        and not re.search(
            r"\b(?:not|no|may|at most|approximately|unless|if|except)\b",
            description,
            re.IGNORECASE,
        )
    )
    return (
        Plan(name, arrays, growth and not arrays, mass, unit)
        if arrays or growth
        else None
    )


def extend(spec):
    """Fixed before reference generation. Keep expensive stresses out of the oracle."""
    extra = (
        (
            (0.0, -2048.0, 1.0),
            (0.25,) * 5,
            (1.0e-5, -1.0e-5),
            (1.0e8, 1.0e8 + 1, 1.0e8 - 1),
        )
        if spec.arrays
        else PATTERNS
    )
    seen = {tuple(x) for x in spec.cases}
    return replace(
        spec, inputs=(*spec.inputs, *(list(x) for x in extra if x not in seen))
    )


# No candidate runs in the host. This output is untrusted even after validation.
DRIVER = """
import sys,os,json,warnings,math
warnings.filterwarnings("ignore",category=RuntimeWarning)
sys.path.insert(0,os.getcwd())
sys.path.append(os.path.abspath("runtime"))
import candidate
with open("inputs.json") as fd:
    name,arrays,mass,unit,values,review=json.load(fd)
fn=getattr(candidate,name)
out=[]
if arrays:
    import numpy as np
    def discontinuity(x, result):
        # Advisory only. A saturating function can also change regimes.
        exponent=math.frexp(max(map(abs,x)))[1]-1
        if exponent!=960 or not result.size:return False
        reference=None
        for k in (6,7,8):
            sample=np.ldexp(np.asarray(x),k-exponent)
            try:
                y=np.asarray(fn(sample))
                if y.shape!=result.shape or y.dtype.kind!="f" or not np.all(np.isfinite(y)):
                    return False
                scaled=np.ldexp(y.astype(float),-k)
                if reference is None:
                    if np.max(np.abs(scaled))<1.e-9:return False
                    reference=scaled
                elif not np.allclose(reference,scaled,rtol=1.e-8,atol=1.e-12):
                    return False
            except Exception:
                return False
        return not np.allclose(reference,np.ldexp(result.astype(float),-exponent),rtol=1.e-6,atol=1.e-10)

    def collapsed(x,result):
        # Overflow may have been handled correctly. Require a second observation:
        # a nonzero component at a lower magnitude vanishes on the same ray.
        if not result.size or not np.any(result==0):return False
        largest=max(map(abs,x))
        if largest<2.**64:return False
        try:
            ray=np.asarray(x,dtype=float)/largest
            lo=np.array(fn(ray*32.),copy=True)
            hi=np.asarray(fn(ray*32768.))
            # Exclude ordinary decay to zero. A witness has to stay substantial
            # and stable while the input increases by three orders of magnitude.
            if any(v.shape!=result.shape or v.dtype.kind!="f" or
                   not np.all(np.isfinite(v)) for v in (lo,hi)):return False
            stable=np.isclose(lo,hi,rtol=0.05,atol=0.)
            return np.any((result==0)&(np.abs(hi)>1.e-6)&stable)
        except Exception:
            return False

    for i,x in enumerate(values):
        overflow=False
        def notice(error,flag):
            global overflow
            overflow=overflow or bool(flag&2)
        try:
            previous=np.seterrcall(notice)
            try:
                with np.errstate(over="call"):
                    y=fn(np.array(x,dtype=float))
            finally:
                np.seterrcall(previous)
        except (ArithmeticError, KeyError, TypeError, IndexError, ValueError):
            out.append(["exception",i])
            continue
        a=np.asarray(y)
        if a.dtype.kind not in "biuf" or a.size>256:raise ValueError()
        if not np.all(np.isfinite(a)):
            out.append(["nonfinite",i])
        elif unit and any(x) and (a.ndim!=1 or not math.isclose(math.hypot(*a),1.,rel_tol=1.e-6,abs_tol=1.e-8)):
            out.append(["unit",i])
        elif mass and a.ndim==1 and not np.isclose(a.sum(),1.,rtol=1e-6,atol=1.e-8):
            out.append(["mass",i])
        elif overflow and collapsed(x,a):
            out.append(["collapse",i])
        elif review and discontinuity(x,a):
            out.append(["scale",i])
        elif np.finfo(np.longdouble).eps < np.finfo(float).eps:
            try:
                b=np.asarray(fn(np.array(x,dtype=np.longdouble)))
                if a.shape==b.shape and b.dtype.kind=="f" and b.dtype.itemsize>8 and np.all(np.isfinite(b)) and not np.allclose(a,b,rtol=1e-6,atol=1e-12):
                    out.append(["precision",i])
            except Exception:
                pass
else:
    def count(x):
        n=0
        def trace(frame,event,arg):
            nonlocal n
            if frame.f_globals is not candidate.__dict__:return None
            if event=="line":n+=1
            return trace
        sys.settrace(trace)
        try:fn(x)
        finally:sys.settrace(None)
        return n
    for i,make in enumerate((lambda k:list(range(k)),lambda k:[1]*k,lambda k:list(range(k,0,-1)))):
        a,b,c=[count(make(k)) for k in (32,96,288)]
        if c>10000 and c>6*b and b>6*a:
            out.append(["growth",i])
print(json.dumps(out))
"""


def parse(raw, spec, *, review=False):
    if len(raw) > 1000:
        return None
    values = json.loads(raw)
    size = (len(SCALES) + (len(TAIL) if review else 0)) if spec.arrays else 3
    if not isinstance(values, list) or len(values) > size:
        return None
    result = []
    for row in values:
        if not isinstance(row, list) or len(row) != 2:
            return None
        kind, i = row
        if (
            type(i) is not int
            or not 0 <= i < size
            or kind not in (RULES[:-1] if spec.arrays else ("growth",))
            or kind == "mass"
            and not spec.mass
            or kind == "unit"
            and not spec.unit
            or kind == "scale"
            and (not review or i < len(SCALES) or (i - len(SCALES)) % 2 != 0)
            or any(j == i for _, j in result)
        ):
            return None
        result.append((kind, i))
    return tuple(result)


async def challenge(ws, spec, source, *, review=False):
    from src.coding.harness import Workspace

    if not source or len(source.encode()) > 16000:
        return None
    require_integrity()
    with TemporaryDirectory() as d:
        root = Path(d).resolve()
        prepare = getattr(ws, "prepare_probe_dependencies", None)
        if prepare and spec.arrays:
            prepare(root)
        grid = SCALES + TAIL if review else SCALES
        data = json.dumps(
            [
                spec.name,
                spec.arrays,
                spec.mass,
                spec.unit,
                grid if spec.arrays else (),
                review,
            ]
        )
        guard_text(data)
        (root / "inputs.json").write_text(data)
        (root / "candidate.py").write_text(source)
        (root / "driver.py").write_text(DRIVER)
        child = Workspace(root, root / ".sea" / "stress", {})
        try:
            result = await child.command(
                [sys.executable, "-I", "-B", "driver.py"], timeout=6, clean_room=True
            )
        finally:
            child._scratch.cleanup()
    if not result["ok"]:
        return None
    try:
        return parse(result["output"], spec, review=review)
    except (ValueError, RecursionError):
        return None


async def assess(search, source, role):
    from .crosscheck import fresh

    spec = plan(search.task)
    if not spec:
        return ()
    deadline = search.o.control.deadline_at
    if not fresh(search) or deadline and deadline - time.time() < 10:
        return None
    try:
        result = await search.o.control.call(
            lambda: challenge(search.o.ws, spec, source, review=role != "original")
        )
    except (OSError, TimeoutError):
        result = None
    if not fresh(search):
        return None
    search.record(
        "stress-test",
        role=role,
        available=result is not None,
        signals=[list(x) for x in result or ()],
    )
    return result


def route(search, signals):
    room = Room.read(search.o)
    options = {"retain": Option(0.20)}
    if signals:
        method = "redesign" if signals[0][0] == "growth" else "stabilize"
        options[method] = Option(0.89, 5000, 1, 18)
    else:
        options["reference"] = Option(0.87, 10000, 2, 30)
        options["blind"] = Option(0.55, 5000, 1, 15)
    return rank(
        search.record,
        "stress",
        replace(room, workers=min(room.workers, search.capacity())),
        options,
    )


async def improve(search, spec, base, original, signals, observe):
    """Allow one strategy change on a numerically unstable replacement."""
    from .crosscheck import close, fingerprint, fresh, propose, room

    action = route(search, signals)
    if action == "retain" or not room(search, 1):
        return original
    # Small public, synthetic witnesses only. The remaining probes are withheld.
    kind, i = signals[0]
    x = (
        list(SCALES[i])
        if spec.arrays
        else [list(range(6)), [1] * 6, list(range(6, 0, -1))][i]
    )
    diagnosis = ADVICE[kind]
    if spec.arrays:
        diagnosis += " Check the full floating point range. Do not mask errors by clamping or silently replacing nonfinite values."
    previous = None
    for attempt in range(2):
        peer = await propose(search, spec, "main", (x,), diagnosis=diagnosis)
        if not peer or not fresh(search):
            return original
        actor, proposal = peer
        if proposal in (original, previous) or search.digest_seen(proposal):
            return original
        checks = await observe(proposal, "repair")
        if not fresh(search):
            return original
        if checks is None or any(
            a is not None and not close(a, b) for a, b in zip(base, checks, strict=True)
        ):
            search.record("stress-retain", reason="regression-or-partial")
            return original
        risks = await assess(search, proposal, "repair")
        if not fresh(search):
            return original
        if risks == ():
            break
        if not risks or attempt or not spec.arrays or not room(search, 1):
            search.record("stress-retain", reason="risk-or-inconclusive")
            return original
        # The second branch never sees the previous source, tail or any oracle values.
        previous = proposal
        reason = risks[0][0]
        diagnosis = (
            ADVICE[reason] + " Derive a different stable algebraic identity. "
            "Avoid fixed thresholds, clipping or discarding small terms. "
            "Rescale by the actual data magnitude where appropriate."
        )
        search.record("stress-replan", reason=reason)
    await search.evaluate(actor, proposal)
    if proposal not in search.passing or not fresh(search):
        return original
    search.mark_disputed(fingerprint(proposal))
    search.record(
        "crosscheck-replace",
        actor=actor,
        method=action,
        source=fingerprint(original),
        replacement=fingerprint(proposal),
    )
    return proposal


def controls(source, public):
    """Reuse literal assertions only. No inferred preconditions or extra inputs."""
    from .crosscheck import simple_source

    if len(source.encode()) > 7500:
        return None
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError):
        return None
    names = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    fixtures = list(examples(public, names))
    wanted = {name for name, _ in fixtures}
    if len(wanted) != 1 or len(fixtures) > 6:
        return None
    name = wanted.pop()
    if not simple_source(source, name):
        return None
    return Law("fixture_baseline", (name,), tuple([[], *data] for _, data in fixtures))


async def sensitivity(search, source, public):
    """No known input domain. A surviving mutation questions coverage only."""
    from .crosscheck import fingerprint, fresh

    law = controls(source, public)
    if not law:
        return
    variants = list(mutations(source, law.names, limit=2))
    if not variants:
        return
    deadline = search.o.control.deadline_at

    async def probe(text):
        if not fresh(search) or deadline and deadline - time.time() < 12:
            return None
        report = await search.o.control.call(
            lambda: search.probe_candidate(text, (law,))
        )
        if not report or not fresh(search):
            return None
        if law.label in report.failed:
            return False
        return True if law.label in report.passed else None

    if await probe(source) is not True:
        search.record("public-sensitivity", baseline=False)
        return
    killed = survived = 0
    for _, mutant in variants:
        result = await probe(mutant)
        if result is None:
            break
        if result:
            # A mutant may be equivalent. Never reject, repair or reward from this.
            search.mark_disputed(fingerprint(source))
            survived += 1
            break
        killed += 1
    search.record(
        "public-sensitivity",
        baseline=True,
        killed=killed,
        survived=survived,
        inconclusive=not survived and killed < len(variants),
    )
