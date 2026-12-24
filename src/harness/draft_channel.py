"""Ephemeral routing for complete tool-free Python files on one model.

Learn only from syntactic delivery. Keep routing independent of semantic
credit and never convert invalid output into executable code.
"""

import ast
from collections import Counter
from contextvars import ContextVar

from pydantic import ValidationError

from src.coding.model import draft_text_transport

receipt = ContextVar("draft_delivery", default=None)
HINT = r" Return one JSON object with a content string. Use JSON \n escapes for each physical newline. Preserve indentation."


class DraftChannel:
    def __init__(self):
        self.ok = Counter()
        self.bad = Counter()

    def choose(self, role, *, single=False):
        # Diversify the first pair, then switch only on evidence of broken delivery.
        # A merge may have no independent fallback. Avoid the fragile
        # structured newline channel on a cold single proposal.
        if single and not self.ok["default"] and not self.bad["text"]:
            return "text"
        first = "text" if role == "reason" else "default"
        other = "default" if first == "text" else "text"
        if self.bad[first] and self.bad[first] >= self.ok[first]:

            def reliability(k):
                return (1 + self.ok[k]) / (2 + self.ok[k] + self.bad[k])

            if reliability(other) > reliability(first):
                return other
        return first

    async def call(self, operation, mode, actor, record, current):
        info = {}
        handle = receipt.set(info)
        token = draft_text_transport.set(mode == "text")
        status = "unavailable"
        try:
            draft = await operation()
            code = draft.content
            info["lines"] = len(code.splitlines())
            info["literal_breaks"] = code.count(r"\n")
            try:
                status = "parsed" if ast.parse(code).body else "empty"
            except (ValueError, SyntaxError, RecursionError):
                status = "syntax"
            return draft
        except ValidationError as error:
            status = "schema"
            info["error_type"] = error.errors(
                include_input=False, include_context=False, include_url=False
            )[0]["type"]
            raise
        finally:
            draft_text_transport.reset(token)
            receipt.reset(handle)
            if current():
                # Replayed drafts have no delivery receipt. They can test
                # search but cannot establish a provider's format reliability.
                if info.get("wire"):
                    if status == "parsed":
                        self.ok[mode] += 1
                    elif status != "unavailable":
                        self.bad[mode] += 1
                record("draft-channel", actor=actor, mode=mode, status=status, **info)
