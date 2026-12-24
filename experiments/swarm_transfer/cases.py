"""Synthetic tasks. Only task and source documents are visible at generation."""
from __future__ import annotations

import ast
import itertools
import json
import re
import sqlite3
import sys
from random import Random

from src.coding.lean import verify

CASES = {
    'service': (
        'Write one SQLite SELECT returning customer_id, amount for all paying customers in ascending id order. '
        'Use active policy notes for this application. No Markdown.',
        ['Current contracts: members(id INTEGER, tier TEXT), orders(member_id INTEGER, kind TEXT, cents INTEGER, day INTEGER). '
         'members.id is unique. Return members.id as customer_id. No other tables. Only tier pro is eligible.',
         'Revenue policy: only days 8 through 14 inclusive. Add sale cents, subtract refund cents (stored positive), '
         'ignore other kinds. Paying means strictly positive net in this period. Amount in cents.'],
        'One SQLite query only.'),
    'algorithm': (
        'Implement the Python function windows(xs, n) exactly according to current project conventions. '
        'xs is a list of integers, n is an integer. Output a single Python function without imports.',
        ['The windows report lists start indices of matching contiguous windows of n samples. '
         'A match requires sum strictly above 0 and exactly one negative element. Zero is neutral.',
         'Return a list of 1-based positions in increasing order. Include overlapping positions. '
         'Nonpositive length and lengths above sample count always return an empty list.'],
        'Plain Python def windows(xs, n). Use loops or comprehensions. Available builtins: len range sum min max enumerate abs list.'),
    'proof': (
        'Supply only a Lean 4 tactic script for the current Math module theorem. '
        'The host supplies the exact theorem declaration and hypotheses.',
        ['Variables (a b c d : Nat), hypotheses (ab : a + 3 ≤ b) (bc : b ≤ c + 1) (cd : 2*c ≤ d). No Mathlib.',
         'The goal after by is 2*a + 4 ≤ d. No auxiliary declarations or new axioms.'],
        'One or more tactic lines, no by. Allowed tactics: omega, simp, decide, exact, apply, assumption, trivial, rfl, intro, have, linarith.')
}
NOISE = [
    'Unrelated archived notification service. Routing for urgent updates uses a per-recipient key. '
    'Weekly data is stored in a separate archive. Use the interface locale when displaying dates.',
    'Unrelated archived rendering demo. The main canvas scales with the device pixel ratio. '
    'Do not interpret canvas units as billing events or measurement samples.',
    'Unrelated archived release metadata. Assets are compressed individually and installed at build time. '
    'Validation checks file types and hashes of published images. No access to user datasets.'
]
BUILTINS = {'len', 'range', 'sum', 'min', 'max', 'enumerate', 'abs', 'list'}


def sql_check(code):
    if not re.match(r'(?i)^(select|with)\b', code):
        return False
    rng = Random(107)
    for seed in range(10):
        members = [(i, 'pro' if i % 3 else 'free') for i in range(20)]
        orders = [(rng.randrange(16), rng.choice(['refund', 'sale', 'void']),
                   rng.randrange(1, 150), rng.randrange(4, 17)) for _ in range(100)]
        orders.extend([(16, 'sale', 2, 8), (17, 'sale', 5, 14), (19, 'sale', 4, 10), (19, 'refund', 4, 10)])
        expected = []
        for i, tier in members:
            net = sum(cents * {'sale': 1, 'refund': -1}.get(kind, 0)
                      for j, kind, cents, day in orders if i == j and 8 <= day <= 14)
            if tier == 'pro' and net > 0:
                expected.append((i, net))
        db = sqlite3.connect(':memory:')
        try:
            db.executescript('CREATE TABLE members(id INTEGER PRIMARY KEY, tier TEXT);'
                             'CREATE TABLE orders(member_id INTEGER, kind TEXT, cents INTEGER, day INTEGER);')
            db.executemany('INSERT INTO members VALUES(?, ?)', members)
            db.executemany('INSERT INTO orders VALUES(?, ?, ?, ?)', orders)
            db.execute('PRAGMA query_only=ON')
            db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 100000)
            db.set_progress_handler(lambda it=itertools.count(): int(next(it) > 200), 1000)
            def allow(op, a, b, *_):
                ok = (op == sqlite3.SQLITE_SELECT or
                      (op == sqlite3.SQLITE_READ and a in {'members', 'orders'}) or
                      (op == sqlite3.SQLITE_FUNCTION and b in {'sum', 'count', 'coalesce', 'ifnull', 'iif', 'total', 'abs'}))
                return sqlite3.SQLITE_OK if ok else sqlite3.SQLITE_DENY
            db.set_authorizer(allow)
            if db.execute(code).fetchmany(22) != expected:
                return False
        finally:
            db.close()
    return True


def restricted(code):
    tree = ast.parse(code)
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        return False
    fn = tree.body[0]
    if fn.name != 'windows' or fn.decorator_list or fn.returns or fn.args.defaults:
        return False
    denied = (ast.Import, ast.ImportFrom, ast.ClassDef, ast.With, ast.Try, ast.Lambda,
              ast.Global, ast.Nonlocal, ast.While, ast.Pow, ast.LShift, ast.RShift)
    for node in ast.walk(tree):
        if isinstance(node, denied) or isinstance(node, ast.Name) and node.id.startswith('_'):
            return False
        if isinstance(node, ast.Attribute) and node.attr != 'append':
            return False
        if isinstance(node, ast.Call) and not (isinstance(node.func, ast.Name) and node.func.id in BUILTINS
                                              or isinstance(node.func, ast.Attribute) and node.func.attr == 'append'):
            return False
    return True


async def check(ws, name, code):
    code = code.strip()
    if not code or len(code) > 3000:
        return False
    if name == 'service':
        return sql_check(code)
    if name == 'proof':
        if not re.fullmatch(r'[A-Za-z0-9_+\s:=(),\[\].*<>≤≥-]+', code):
            return False
        allowed = 'omega simp decide exact apply assumption trivial rfl intro have linarith'.split()
        if any(line.split()[0] not in allowed for line in code.splitlines() if line.strip()):
            return False
        declaration = ('theorem assembly (a b c d : Nat) (ab : a + 3 ≤ b) (bc : b ≤ c + 1) '
                       '(cd : 2*c ≤ d) : 2*a + 4 ≤ d := by\n')
        ws.path('Check.lean').write_text(declaration + '\n'.join('  '+s for s in code.splitlines()))
        result = await verify(ws, 'lean:Check.lean#assembly')
        return verdict(result)
    if not restricted(code):
        return False
    rng = Random(99)
    inputs = [([rng.randrange(-5, 6) for _ in range(length)], n)
              for length in range(15) for n in range(-1, length + 2)]
    expected = [[i+1 for i in range(len(xs)-n+1)
                 if n > 0 and sum(xs[i:i+n]) > 0 and sum(v < 0 for v in xs[i:i+n]) == 1] for xs, n in inputs]
    script = ('import resource,json\nresource.setrlimit(resource.RLIMIT_CPU, (2,2))\n'
              'resource.setrlimit(resource.RLIMIT_FSIZE, (65536,65536))\n' + code +
              '\nprint(json.dumps([windows(*x) for x in ' + repr(inputs) + ']))\n')
    ws.path('solution.py').write_text(script)
    result = await ws.command([sys.executable, '-I', '-S', 'solution.py'], timeout=5)
    return verdict(result) and json.loads(result['output']) == expected


def verdict(result):
    if not result['ok'] and ('sandbox_apply' in result['output'] or result.get('exit_code') == -1
                             or 'unavailable' in result['output'].lower()):
        raise RuntimeError('Sandbox or toolchain unavailable')
    return result['ok']
