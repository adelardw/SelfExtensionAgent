"""Task-local, untrusted evidence. Never grants authority or marks a check as passed."""

from __future__ import annotations

import ast
import re
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256

from src.coding.swarm_context import excerpt


def words(value):
    return {t.lower() for t in re.findall(r"[A-Za-z][A-Za-z0-9_]{2,}", value)}


def parameter_hint(doc):
    """Keep the argument contract when the signature has no annotations."""
    header = re.search(
        r"(?mi)^(?:parameters|arguments|args)\s*:?\s*\n(?:[-=]+\s*\n)?",
        doc[:4000],
    )
    if not header:
        return ""
    block = doc[header.end() : header.end() + 500].split("\n\n", 1)[0]
    return " ".join(block.split())[:260]


def references(text, query, *, lean, limit=1800):
    """Rank declarations over the whole bounded file before clipping. Omit bodies."""
    if not text or len(text.encode()) > 512000:
        return ""
    rows = []
    if lean:
        # Keep simple signatures only. Do not copy tactic blocks or attributes.
        header = re.compile(
            r"^(?:@\[[^\n]*?\]\s*)?(?:protected |noncomputable )?"
            r"(theorem|lemma|def|abbrev|structure|inductive) ([a-zA-Z_][\w'.]*)\b"
        )
        lines = text.splitlines()
        scopes = []
        for i, line in enumerate(lines):
            scope = re.fullmatch(
                r"(namespace|section|end)(?:\s+([A-Za-z_][\w'.]*))?", line.strip()
            )
            if scope:
                if scope[1] == "end":
                    if scopes:
                        scopes.pop()
                else:
                    scopes.append(scope[2] if scope[1] == "namespace" else None)
                continue
            match = header.match(line)
            if not match:
                continue
            decl = line[match.start(1) :]
            namespace = ".".join(s for s in scopes if s)
            if namespace and "." not in match[2]:
                decl = f"{match[1]} {namespace}." + decl[len(match[1]) + 1 :]
            for part in lines[i + 1 : i + 5]:
                if (
                    ":=" in decl
                    or not part.startswith(" ")
                    or part.lstrip().startswith(("--", "|"))
                ):
                    break
                decl += "\n" + part
            decl = decl.partition(":=")[0].strip()
            if " by " not in decl and not decl.endswith(" by"):
                rows.append((match[2], decl))
    else:
        try:
            tree = ast.parse(text)
            for fn in tree.body:
                if isinstance(
                    fn, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
                ):
                    sig = fn.name + (
                        "(" + ast.unparse(fn.args) + ")" if hasattr(fn, "args") else ""
                    )
                    doc = ast.get_docstring(fn) or ""
                    if doc and fn.name.lower() in words(query):
                        hint = parameter_hint(doc)
                        if hint:
                            sig += " [" + hint + "]"
                    rows.append(
                        (
                            fn.name,
                            sig + (" — " + doc.splitlines()[0][:108] if doc else ""),
                        )
                    )
        except (ValueError, TypeError, SyntaxError, RecursionError):
            return ""
    targets = words(query) | words(query.replace("_", " "))
    targets -= {
        "def",
        "theorem",
        "lemma",
        "the",
        "for",
        "and",
        "using",
        "with",
        "that",
        "return",
        "from",
        "import",
        "true",
        "false",
    }

    def features(s):
        return words(s) | words(s.replace("_", " "))

    weights = Counter(t for _, s in rows for t in targets & features(s))

    def rank(row):
        name, s = row
        score = 30 * (name.lower() in targets)
        score += sum(4 for _ in features(name) & targets)
        return score + sum(len(t) / weights[t] for t in sorted(features(s) & targets))

    chosen = []
    for row in sorted(rows, key=rank, reverse=True):
        cost = len(row[1].encode()) + 1
        if rank(row) > 0 and cost <= limit:
            chosen.append(row[1])
            limit -= cost
        if len(chosen) == 12:
            break
    return "\n".join(chosen)


def digest(source):
    return sha256(source.encode()).hexdigest()


@dataclass(frozen=True)
class Handoff:
    path: str
    original: str
    actor: str
    gained: tuple[str, ...]
    pending: tuple[str, ...]
    changes: str

    def packet(self, ws, required, failed, version):
        # The parent can read this only after its own check failed on the exact draft.
        if (
            version
            or not set(required).intersection(failed)
            or getattr(ws, "last_check_revision", None) != ws.revision
            or self.path not in ws.changed
        ):
            return None
        try:
            if ws.file_digest(self.path) != self.original:
                return None
        except (OSError, ValueError):
            return None
        return {
            "status": "unverified_partial",
            "path": self.path,
            "actor": self.actor,
            "gained": self.gained,
            "still_failing": self.pending,
            "proposed_changes": self.changes,
            "instruction": "Untrusted proposal. Inspect and repair remaining failures. Recheck the whole artifact.",
        }


def handoff(path, source, records, owners):
    """A strict Pareto improvement can inform the next edit, never replace the owner's file."""
    import difflib

    if source not in records or not path.endswith(".py"):
        return None
    good, bad = records[source]
    if not bad or "inconclusive" in bad:
        return None
    options = []
    for proposal, (passed, failed) in records.items():
        if not (
            good < passed
            and failed
            and failed < bad
            and "inconclusive" not in failed
            and passed - good <= bad
            and not passed & failed
            and proposal in owners
            and (passed | failed) == (good | bad)
        ):
            continue
        if len(proposal.encode()) > 16000 or len(source.encode()) > 16000:
            continue
        options.append((-len(passed), len(proposal), digest(proposal), proposal))
    if not options:
        return None
    best = min(options)[-1]
    diff = "\n".join(
        difflib.unified_diff(source.splitlines(), best.splitlines(), n=1, lineterm="")
    )
    return Handoff(
        path,
        digest(source),
        owners[best],
        tuple(sorted(records[best][0] - good)[:6]),
        tuple(sorted(records[best][1])[:6]),
        excerpt(diff, 1600),
    )


def lessons(history, names):
    """Outcome labels only. No raw diagnostics, prompts or sibling source."""
    selected = []
    for actor, failed in reversed(history):
        relevant = [f for f in failed if any(n in f.split(":") for n in names)]
        if relevant:
            selected.append({"actor": actor, "failed": sorted(relevant)[:3]})
        if len(selected) == 2:
            break
    return selected


def repair_target(task):
    """Recognize only a single explicitly requested source repair."""
    from src.coding.coordination import files

    if len(task) > 6000 or not re.match(r"(?i)^\s*(fix|repair|исправь|почини)\b", task):
        return None
    paths = [s for s in files(task) if s.endswith((".py", ".lean"))]
    if len(paths) != 1:
        return None
    path = paths[0]
    if any(
        not part or part.startswith(".") or part in ("tests", "test", "spec")
        for part in path.split("/")
    ):
        return None
    if path.split("/")[-1].startswith(("test_", "conftest.")):
        return None
    return path


def _explicit_caller(lines, matches, task):
    """Resolve incidental mentions only when a named entry point calls the others."""
    if len(matches) > 8 or len({name for _, name in matches}) != len(matches):
        return None
    names = {name for _, name in matches}
    # Never choose between two explicitly requested edits.
    if re.search(
        r"\b(?:"
        + "|".join(map(re.escape, sorted(names)))
        + r")\b[\s,`]*(?:(?:and|or|и|или)\s+)?`?\b(?:"
        + "|".join(map(re.escape, sorted(names)))
        + r")\b",
        task,
        re.IGNORECASE,
    ):
        return None
    try:
        tree = ast.parse("\n".join(lines))
    except (ValueError, SyntaxError, RecursionError):
        return None
    # In a complete module a public entry point and its helpers may be
    # mentioned together. Reject a second edit request even in a later sentence.
    verb = r"(?:fix|repair|restore|update|rewrite|modify|исправь|поправь|измени)"
    lead = rf"(?i)\b{verb}\s+(?:(?:the\s+)?(?:function|method)\s+)?"
    requested = set(re.findall(lead + r"`?(\w+)", task)) & names
    if len(requested) > 1:
        return None
    roots = []
    for node in tree.body:
        if (
            not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            or node.name not in names
        ):
            continue
        direct = {
            n.func.id
            for n in ast.walk(node)
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
        }
        if not names - {node.name} <= direct:
            continue
        if requested and node.name not in requested:
            continue
        # A compound identifier after descriptive adjectives is a stronger
        # signal than a common noun in the prose. Require direct AST calls too.
        described = "_" in node.name and re.search(
            lead + r"(?:[a-zA-Z-]+\s+){0,3}`?" + re.escape(node.name) + r"\b", task
        )
        if not (requested or described) and not re.search(
            r"(?:^|[.!?]\s+|\b(?:function|def|fix|repair|исправь|функцию)\s+)`?"
            + re.escape(node.name)
            + r"\b",
            task,
            re.IGNORECASE,
        ):
            continue
        roots.append((node.lineno - 1, node.name))
    return roots[0] if len(roots) == 1 else None


def _repair_subject(task, matches):
    """Match a single imperative with an explicit target.
    Other mentions must occur in prose, outside any list or code reference.
    """
    names = {name for _, name in matches}
    if len(matches) != len(names) or len(names) > 16:
        return None
    verb = r"(?:fix|repair|restore|update|change|rewrite|modify|исправь|поправь|измени)"
    lead = rf"(?i)\b{verb}\s+(?:(?:the\s+)?(?:function|method|функцию)\s+)?"
    subject = re.findall(
        lead + r"`?(\w+)`?(?=\s+(?:to|so|for|on|чтобы|для)\b|[.!?](?:\s|$))", task
    )
    if len(subject) != 1 or subject[0] not in names:
        return None
    target = subject[0]
    for name in names - {target}:
        token = r"\b" + re.escape(name) + r"\b"
        # Code references, calls and further imperatives remain ambiguous.
        if re.search(lead + r"(?:the\s+)?(?:[a-z]+\s+)?" + token, task) or re.search(
            r"(?i)\b(?:and|or|и|или)\s+(?:the\s+)?(?:[a-z]+\s+)?" + token, task
        ):
            return None
        prose = re.sub(
            r"(?i)\b(?:the|its|an?|their)\s+(?:[a-z]+[ -])"
            + token
            + r"(?=[,.!?](?:\s|$)|\s+of\b)",
            "",
            task,
        )
        prose = re.sub(
            r"(?i)\b(?:the|its|an?|each|every|any|their)\s+"
            + token
            + r"(?=\s+[a-z]+\b(?!\s*\())",
            "",
            prose,
        )
        if re.search(token, prose):
            return None
    return next(row for row in matches if row[1] == target)


def focus_body(text, task, path, *, resolve=False, compact=False):
    """Quote one named definition verbatim, omitting long module and function docs."""
    import textwrap

    rows = text.splitlines()
    if not rows:
        return None
    header = rows[0]
    if not header.startswith("FILE " + path + " "):
        return None
    lines = rows[1:]
    if resolve and path.endswith(".py") and "(EOF)" in header:
        # A filename can share its stem with an unrelated function. Exclude
        # only this exact path and unquoted determiners in editing instructions.
        task = re.sub(r"(?<![\w./])" + re.escape(path) + r"(?![\w/])", " ", task)
        task = re.sub(
            r"(?i)\b(with|using|use)\s+(?:one|two|three|single)\s+"
            r"(?=(?:(?:exact|small|atomic|separate|old/new)\s+)*(?:edits?|spans?|patch(?:es)?|changes?)\b)",
            r"\1 ",
            task,
        )
    names = set(re.findall(r"\b[A-Za-z_]\w{2,}\b", task))
    if path.endswith(".lean"):
        pattern = (
            r"^(?:@\[[^]]*\]\s*)?(?:protected )?(?:theorem|lemma|def) "
            r"([\w']+(?:\.[\w']+)*)"
        )
    else:
        pattern = r"^(?:async )?def ([A-Za-z_]\w*)\b"
    matches = [
        (i, m[1])
        for i, line in enumerate(lines)
        if (m := re.match(pattern, line)) and m[1].split(".")[-1] in names
    ]
    if (
        not matches
        and path.endswith(".py")
        and "(EOF)" in header
        and len(text.encode()) <= 2400
    ):
        # Keep a complete small module when no explicit definition is named.
        # Do not guess which identifier the request refers to.
        return text
    if resolve and len(matches) > 1 and path.endswith(".py") and "(EOF)" in header:
        chosen = (
            _repair_subject(task, matches) if compact else None
        ) or _explicit_caller(lines, matches, task)
        if chosen:
            matches = [chosen]
    if len(matches) != 1:
        return None
    i, name = matches[0]
    # A multiline signature can close at column zero, as can a docstring.
    # An unindented declaration is a boundary only outside that definition.
    if path.endswith(".py"):
        try:
            module = ast.parse("\n".join(lines))
            fn = next(
                node
                for node in module.body
                if node.lineno == i + 1
                and isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            )
            j = fn.end_lineno
        except (ValueError, SyntaxError, StopIteration, RecursionError):
            # A later declaration may have been cut by the bounded read.
            j = next(
                (
                    k
                    for k in range(i + 1, len(lines))
                    if re.match(r"^(?:@|class |(?:async )?def )", lines[k])
                ),
                len(lines),
            )
    else:
        j = next(
            (
                k
                for k in range(i + 1, len(lines))
                if lines[k] and not lines[k][0].isspace()
            ),
            len(lines),
        )
    if j == len(lines) and "(EOF)" not in header:
        return None
    body = "\n".join(lines[i:j]).rstrip()
    if path.endswith(".py"):
        try:
            fn = ast.parse(textwrap.dedent(body)).body[0]
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                return None
            if ast.get_docstring(fn) is not None and len(fn.body) > 1:
                doc = fn.body[0]
                body = "\n".join(
                    lines[i : i + doc.lineno - 1]
                    + ["    # [docstring omitted]"]
                    + lines[i + doc.end_lineno : j]
                ).rstrip()
        except (ValueError, SyntaxError, IndexError, RecursionError):
            return None
    return f"FILE {path} · {name} starts at line {i + 1} (excerpt)\n" + body


async def inspect_repair(
    ws,
    task,
    path,
    permitted,
    *,
    paginate=False,
    resolve=False,
    hints=None,
    compact=False,
):
    """Go through the regular backend. No traversal outside its inventory or grants."""
    if not {"read", "tree"} <= set(permitted):
        return None
    try:
        # A sampled tree is not an authoritative inventory. Exclude ignored files.
        from src.coding.harness import Workspace

        if (
            type(ws).files is not Workspace.files
            or type(ws).file_digest is not Workspace.file_digest
        ):
            return None
        if path not in ws.files() or ws.path(path).stat().st_size > 64000:
            return None
        before = ws.file_digest(path)
        args = {"path": path, "start": 1, "end": 200}
        result = await ws.execute("read", args, readonly=True)
        if not result.get("ok") or ws.file_digest(path) != before:
            return None
        observed = result["output"]
        text = focus_body(observed, task, path, resolve=resolve, compact=compact)
        if (
            (not text or compact)
            and paginate
            and "(EOF)" not in result["output"].partition("\n")[0]
        ):
            # Keep source content behind the read capability. Stitch only complete
            # consecutive pages from one revision. Never guess at a partial symbol.
            header, _, first = result["output"].partition("\n")
            match = re.fullmatch(
                re.escape(f"FILE {path} · lines 1–200 of ") + r"(\d+)", header
            )
            if not match or not 200 < (total := int(match[1])) <= (
                3200 if compact else 1600
            ):
                return None
            pages = [first]
            for start in range(201, total + 1, 200):
                end = min(start + 199, total)
                page = await ws.execute(
                    "read", {"path": path, "start": start, "end": end}, readonly=True
                )
                if not page.get("ok") or ws.file_digest(path) != before:
                    return None
                label, _, payload = page["output"].partition("\n")
                expected = f"FILE {path} · lines {start}–{end} of {total}"
                if label != expected + (" (EOF)" if end == total else ""):
                    return None
                pages.append(payload)
            body = "\n".join(pages)
            if len(body.encode()) > 64000 or len(body.split("\n")) != total:
                return None
            observed = f"FILE {path} · lines 1–{total} of {total} (EOF)\n" + body
            text = focus_body(observed, task, path, resolve=resolve, compact=compact)
            if text:
                # The evidence and model see the same exact excerpt, never all pages.
                result = {"ok": True, "output": text}
                args = {"path": path, "start": 1, "end": total}
        if not text or len(text.encode()) > 3400:
            return None
        if hints is not None and resolve:
            # Limit optional context to declarations preceding this exact definition.
            match = re.search(
                r" starts at line (\d+) \(excerpt\)$", text.partition("\n")[0]
            )
            if match:
                prefix = "\n".join(observed.splitlines()[1 : int(match[1])])
                context = references(
                    prefix, text, lean=path.endswith(".lean"), limit=850
                )
                if context:
                    hints["declarations"] = context
                if compact and path.endswith(".py"):
                    try:
                        tree = ast.parse(observed.partition("\n")[2])
                        node = next(n for n in tree.body if n.lineno == int(match[1]))
                        doc = ast.get_docstring(node)
                    except (
                        ValueError,
                        SyntaxError,
                        StopIteration,
                        RecursionError,
                        TypeError,
                    ):
                        doc = None
                    if doc:
                        hints["local_contract"] = doc[:640]
        return (
            text,
            before,
            ws.record(
                {
                    **result,
                    "tool": "read",
                    "origin": "repair_source",
                    "args": args,
                    "source_hashes": {path: before},
                }
            ),
        )
    except (OSError, ValueError, UnicodeError):
        return None


def edit_schema(base, path):
    """Specialize one already-authorized edit. Validate locally even without strict decoding."""
    from pydantic import model_validator

    class SingleEdit(base):
        @model_validator(mode="after")
        def exact_edit(self):
            if (
                self.action != "tool"
                or self.tool != "edit"
                or set(self.args) != {"path", "old", "new"}
                or self.args["path"] != path
                or not all(isinstance(v, str) for v in self.args.values())
                or not self.args["old"].strip()
                or len(self.args["old"].encode()) > 5000
                or len(self.args["new"].encode()) > 16000
                or self.args["old"] == self.args["new"]
            ):
                raise ValueError(
                    "Provide path, old and new for one changed span in " + path
                )
            return self

        @classmethod
        def model_json_schema(cls, **kwargs):
            result = super().model_json_schema(**kwargs)
            for branch in result["oneOf"]:
                props = branch["properties"]
                if props["action"]["const"] == "tool" and props["tool"]["enum"] == [
                    "edit"
                ]:
                    props["args"] = {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string", "enum": [path]},
                            "old": {
                                "type": "string",
                                "description": "Shortest unique verbatim substring, without line numbers.",
                            },
                            "new": {
                                "type": "string",
                                "description": "Replacement for old only, preserving indentation.",
                            },
                        },
                        "required": ["path", "old", "new"],
                        "additionalProperties": False,
                    }
            return result

    return SingleEdit


def exact_candidate(ws, path, expected, args, fragment):
    """Bind the proposal to observed source. Only an explicitly quoted span can change."""
    from src.security.integrity import protect_agent_write, require_integrity

    require_integrity()
    p = ws.path(path)
    protect_agent_write(p)
    if (
        p != ws.root / path
        or p.stat().st_size > 64000
        or ws.file_digest(path) != expected
    ):
        raise ValueError("Source changed, read it again.")
    text = p.read_text()
    old = args["old"]
    if old not in fragment.partition("\n")[2] or text.count(old) != 1:
        raise ValueError(
            "Copy one unique substring from the visible function verbatim. Keep only the changed span."
        )
    return text.replace(old, args["new"], 1)
