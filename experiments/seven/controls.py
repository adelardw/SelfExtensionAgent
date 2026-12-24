"""Validate the grading infrastructure only. Never imported by a solver."""

import asyncio
import json

from .projects import PROJECTS, grade, tree

# Deliberately separate test doubles. These are not submissions, cannot take
# part in selection and are evaluated only after the model trials.
STUBS = {
    "zipp": r"""
import fnmatch
class Translator:
    def __init__(self, seps='/'):
        self.seps = seps
    def translate(self, pattern):
        import itertools
        parts = pattern.split('/')
        if any('**' in p and p != '**' for p in parts):
            raise ValueError
        def term(p):
            if p=='**': return '.*'
            return fnmatch.translate(p)[4:-3].replace('.*','[^/]*').replace('(?s:', '(?:')
        options=[['', '(?:[^/]+/)+'] if p=='**' else [term(p)+'/'] for p in parts[:-1]]
        return '(?:'+'|'.join(''.join(seq)+term(parts[-1]) for seq in itertools.product(*options))+')/?'
""",
    "python-dotenv": r"""
# Exercise the integration tests via an independent input adapter.
original_parse=parse_variables
def parse_variables(value):
    return original_parse(re.sub(r'(\$\{[a-zA-Z_]\w*)-', r'\1:-',value))
""",
}


async def main():
    for name, (_, target, _, _, hidden) in PROJECTS.items():
        files = tree(name)
        baseline = await grade(files, hidden)
        files[target] += STUBS[name].encode()
        positive = await grade(files, hidden)
        print(json.dumps({"project": name, "original": baseline, "control": positive}))
        if baseline != [1, 1] or positive != [0, 0]:
            raise RuntimeError("Inspect grader before interpreting results")


if __name__ == "__main__":
    asyncio.run(main())
