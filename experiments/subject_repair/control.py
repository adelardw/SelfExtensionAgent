"""Frozen pre-change matcher. Refer to versions.json for the source hash."""

import re


def _repair_subject(task, matches):
    """Match one imperative with an explicit target and purpose clause.
    Other mentions must occur in prose, outside any list or code reference.
    """
    names = {name for _, name in matches}
    if len(matches) != len(names) or len(names) > 16:
        return None
    verb = r"(?:fix|repair|restore|update|change|rewrite|modify|исправь|поправь|измени)"
    lead = rf"(?i)\b{verb}\s+(?:(?:the\s+)?(?:function|method|функцию)\s+)?"
    subject = re.findall(lead + r"`?(\w+)`?\s+(?:to|so|for|чтобы|для)\b", task)
    if len(subject) != 1 or subject[0] not in names:
        return None
    target = subject[0]
    for name in names - {target}:
        token = r"\b" + re.escape(name) + r"\b"
        # Exclude only words with clear grammatical use in another clause.
        prose = re.sub(
            r"(?i)\b(?:the|its|an?|each|every|any|their)\s+"
            + token
            + r"(?=\s+[a-z]+\b(?!\s*\())",
            "",
            task,
        )
        if re.search(token, prose) or re.search(lead + r"(?:the\s+)?" + token, task):
            return None
    return next(row for row in matches if row[1] == target)
