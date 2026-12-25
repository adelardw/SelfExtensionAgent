"""Model-authored JSON functions. No Python callbacks, module loader or project mounts."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import stat
import sys
import tempfile

from src.runtime import hitl, run_context
from src.security.sensitive import guard_text

ACTIONS = ('make_tool', 'use_tool')
LIMIT = 8
SCOPE = 'Model examples only. This is not a project check or a proof.'

# Fixed program. Untrusted source and inputs enter as data, never Python code.
_RUNNER = r'''
import json, resource, sys
resource.setrlimit(resource.RLIMIT_CPU, (2, 2))
resource.setrlimit(resource.RLIMIT_FSIZE, (32768, 32768))
if sys.platform == 'linux':
    resource.setrlimit(resource.RLIMIT_AS, (256 << 20, 256 << 20))
import quickjs

def call(code, data):
    vm = quickjs.Context()
    vm.set_memory_limit(16 << 20)
    vm.set_max_stack_size(256 << 10)
    vm.set_time_limit(0.10)
    vm.set('input_json', json.dumps(data, allow_nan=False))
    result = vm.eval('"use strict"; const data_ = JSON.parse(input_json);\n' +
                     code + '\n;JSON.stringify(solve(data_))')
    if not isinstance(result, str) or len(result.encode()) > 8192:
        raise ValueError('Return a JSON value under 8192 bytes')
    return json.loads(result)

try:
    code, inputs = json.load(open('request.json'))
    outputs = [call(code, x) for x in inputs]
    text = json.dumps(outputs, allow_nan=False)
    if len(text) > 20000:
        raise ValueError('Reduce combined test and result size')
    print(text)
except Exception as exc:
    print(type(exc).__name__, str(exc)[:350])
    sys.exit(1)
'''


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def decode(text, limit):
    if not isinstance(text, str) or len(text.encode()) > limit:
        raise ValueError(f'Provide JSON text up to {limit} bytes')
    try:
        value = json.loads(text)
        encode(value)
        return value
    except (RecursionError, ValueError) as exc:
        raise ValueError('Invalid or excessively nested JSON') from exc


def examples(rows):
    if not isinstance(rows, list) or not 2 <= len(rows) <= 5 or not all(
            isinstance(item, dict) and set(item) == {'input','expected'} for item in rows):
        raise ValueError('Provide two examples, each with both input and expected fields')
    return encode([[item['input'], item['expected']] for item in rows])


def validate(spec):
    if not isinstance(spec, dict) or set(spec) != {'name','description','code','tests'}:
        raise ValueError('Use name, description, code, tests')
    if not all(isinstance(s, str) for s in spec.values()) or not re.fullmatch('[a-z][a-z0-9_]{0,39}', spec['name']):
        raise ValueError('Use short lowercase name and string fields')
    if not 1 <= len(spec['description']) <= 128 or not spec['description'].isprintable():
        raise ValueError('Provide a one-line input/output description up to 128 characters')
    if not 1 <= len(spec['code'].encode()) <= 4096:
        raise ValueError('Limit function solve(data) to 4096 bytes')
    if not re.match(r'\s*function\s+solve\s*\(', spec['code']):
        raise ValueError('Only JavaScript. Use function solve(data) { return ... } and two JSON examples.')
    guard_text(encode(spec))
    tests = decode(spec['tests'], 4096)
    if (not isinstance(tests, list) or not 2 <= len(tests) <= 5 or
            not all(isinstance(row, list) and len(row) == 2 for row in tests) or
            len({encode(x) for x, _ in tests}) != len(tests)):
        raise ValueError('Provide 2-5 distinct input/expected pairs as JSON text [[input,expected],...]')
    return tests


def digest(spec):
    return hashlib.sha256(encode(spec).encode()).hexdigest()


async def _run(code, inputs):
    from .harness import Workspace
    with tempfile.TemporaryDirectory(prefix='sea-function-') as tmp:
        root = Path(tmp)
        (root/'request.json').write_text(encode([code, inputs]))
        (root/'runner.py').write_text(_RUNNER)
        lab = Workspace(root, root/'logs', {})
        try:
            result = await lab.command([sys.executable, '-I', '-B', 'runner.py'],
                                       timeout=4, clean_room=True)
        finally:
            lab._scratch.cleanup()
        if not result['ok']:
            message = result['output'].strip()
            if message.startswith(('JSException ', 'ValueError ')):
                raise ValueError(message[:400])
            if "No module named 'quickjs'" in message:
                raise ValueError('Missing quickjs-ng. Install the project-tools dependency group.')
            raise ValueError('Project tool sandbox unavailable or resource limit reached')
        values = decode(result['output'], 22000)
        if not isinstance(values, list) or len(values) != len(inputs):
            raise ValueError('Invalid sandbox response')
        return values


class ProjectTools:
    """Stage in memory. Persist only exercised tools after a later verified project check."""
    def __init__(self, root, mode, *, actor='main'):
        if actor != 'main' and mode != 'session':
            raise ValueError('Worker helpers are session-local')
        self.actor = actor
        if mode not in ('session','project'):
            raise ValueError('project_tools must be off, session or project')
        owner = run_context.current_user_id()
        self.owner = hashlib.sha256(encode(owner).encode()).hexdigest()
        self.root = root
        self.mode = mode
        self.items = {}
        self.used = set()
        self.checked = set()
        self.events = []
        self.attempts = 0
        self.testing = set()
        self.proposed = set()
        if mode == 'project':
            if not hasattr(os, 'O_NOFOLLOW') or not hasattr(os, 'O_DIRECTORY'):
                raise ValueError('Persistent project functions require safe directory descriptors')
            self._load()
        self.carried = frozenset(self.items)

    def _directory(self):
        # Use directory descriptors for both lookup and publication. Never follow project links.
        flags = os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY
        fd = os.open(self.root, flags)
        try:
            for part in ('.sea', 'project-tools', self.owner):
                try:
                    os.mkdir(part, mode=0o700, dir_fd=fd)
                except FileExistsError:
                    pass
                child = os.open(part, flags, dir_fd=fd)
                os.close(fd)
                fd = child
            return fd
        except BaseException:
            os.close(fd)
            raise

    def _load(self):
        fd = self._directory()
        try:
            with os.scandir(fd) as entries:
                for i, entry in enumerate(entries):
                    if i >= 32 or len(self.items) >= LIMIT:
                        break
                    if not re.fullmatch('[a-f0-9]{64}\\.json', entry.name):
                        continue
                    try:
                        handle = os.open(entry.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd)
                        with os.fdopen(handle, 'rb') as f:
                            info = os.fstat(f.fileno())
                            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                                continue
                            spec = decode(f.read(65537).decode(), 65536)
                        validate(spec)
                        if digest(spec) + '.json' == entry.name:
                            self.items.setdefault(spec['name'], spec)
                    except (ValueError, OSError):
                        continue
        finally:
            os.close(fd)

    def examples_for_repair(self):
        """Only exercised functions. No tool code, caller input, result or authority."""
        rows = []
        for event in reversed(self.events):
            name = event['name']
            if event['action'] != 'use_tool' or any(r['name'] == name for r in rows):
                continue
            spec = self.items.get(name)
            if not spec or digest(spec) != event['sha256']:
                continue
            hint = {'name':name, 'id':event['sha256'][:12], 'examples':json.loads(spec['tests'])[:2]}
            if len(encode([*rows, hint])) <= 800:
                rows.append(hint)
            if len(rows) == 2:
                break
        return rows

    def catalog(self):
        return [{'name': name, 'description': spec['description'], 'id': digest(spec)[:12],
                 'input_type': type(json.loads(spec['tests'])[0][0]).__name__,
                 'state': 'reusable' if name in self.carried or name in self.checked else
                          'exercised' if name in self.used else 'example_checked',
                 'origin': 'project' if name in self.carried else 'current'}
                for name, spec in sorted(self.items.items())]

    async def execute(self, ws, action, args):
        control = getattr(getattr(ws, 'orchestrator', None), 'control', None)
        if (hitl.is_plan() or getattr(control, 'execution', None) == 'plan' or
                getattr(ws, 'owner_id', 'main') != self.actor or ws.root != self.root):
            raise ValueError('Project functions require their owner in execution mode')
        if self.actor != 'main':
            node = getattr(ws,'context_owner',None)
            required = {'context', 'make_tool'} if action == 'drop_tool' else {action}
            if (not node or node.id != self.actor or node.advisory or not required <= node.tools
                or control is None or control.execution != 'auto' or control.pause
                or control.expired() or control.is_cancelled(node.id)):
                raise ValueError('Unavailable worker helper')
        name = args.get('name')
        if isinstance(name,str) and (name in self.testing or name in self.proposed):
            raise ValueError('Helper is undergoing validation')
        if action == 'drop_tool':
            if (not hitl.full_auto() or not isinstance(name, str) or name in self.carried
                    or (control and control.execution != "auto")
                    or name not in self.items or (control and (control.pause or control.pending
                    or control.expired() or control.is_cancelled(self.actor)))):
                raise ValueError('Only a current session helper can be discarded in auto mode')
            receipt = dict(action=action, name=name, sha256=digest(self.items[name]))
            del self.items[name]
            self.used.discard(name)
            self.checked.discard(name)
            self.events.append(receipt)
            return dict(ok=True, output='Discarded session helper '+name, project_tool=receipt)
        create = action == 'make_tool'
        if create:
            self.attempts += 1
            spec = dict(args)
            if 'examples' in spec and 'tests' not in spec:
                spec['tests'] = examples(spec.pop('examples'))
            if 'js_body' in spec and 'code' not in spec and isinstance(spec['js_body'], str):
                body = spec.pop('js_body').strip()
                if re.match(r'(def |from |import )', body):
                    raise ValueError('Use JavaScript body only with variable data. Example: return String(data).trim();')
                spec['code'] = body if body.startswith('function solve') else 'function solve(data){\n'+body+'\n}'
            tests = validate(spec)
            if name in self.items or len(self.items) >= LIMIT:
                raise ValueError('Name exists or catalog full. Reuse an existing function.')
            inputs = [x for x, _ in tests] * 2
        else:
            if set(args) not in ({'name','input'}, {'name','data'}) or not isinstance(name, str) or name not in self.items:
                raise ValueError('Use an existing project function name and data')
            spec = self.items[name]
            tests = validate(spec)
            value = decode(encode(args['data']) if 'data' in args else args['input'], 16384)
            guard_text(encode(value))
            if encode(value) in {encode(x) for x, _ in tests}:
                raise ValueError('This example was already checked. Supply a fresh input.')
            inputs = [x for x, _ in tests] + [value]
        key = digest(spec)
        self.proposed.add(name)
        try:
            if not hitl.full_auto() and not await hitl.confirm(f'coding.{action} {name} {key[:12]} in isolated JS'):
                return {'ok': False, 'denied': True, 'output': 'Project tool denied'}
        finally:
            self.proposed.discard(name)
        if hitl.is_plan() or (control and (control.execution == 'plan' or control.pause
                or control.expired() or control.is_cancelled(self.actor))):
            raise ValueError('Helper interrupted before validation')
        if name in self.testing or (create and (name in self.items or
                len(self.items) + len(self.testing - self.items.keys()) >= LIMIT)):
            raise ValueError('Helper unavailable or capacity exhausted')
        if not create and self.items.get(name) is not spec:
            raise ValueError('Helper changed before validation')
        self.testing.add(name)
        try:
            results = await _run(spec['code'], inputs)
        finally:
            self.testing.discard(name)
        if (hitl.is_plan() or (control and (control.execution == 'plan' or control.pause
                or control.expired() or control.is_cancelled(self.actor)))):
            raise ValueError('Helper interrupted during validation')
        guard_text(encode(results))
        for i, (_, expected) in enumerate(tests * (2 if create else 1)):
            if encode(results[i]) != encode(expected):
                raise ValueError(f'Example {i % len(tests)+1} failed. Got {encode(results[i])[:220]}, '
                                 f'expected {encode(expected)[:220]}. Fix the logic or the example.')
        if create:
            self.items[name] = spec
            output = f'{name} passed {len(tests)} examples twice. Call use_tool with fresh data.'
        else:
            self.used.add(name)
            output = encode(results[-1])
        receipt = dict(action=action, name=name, sha256=key, examples=len(tests),
                       reused=name in self.carried)
        self.events.append(receipt)
        return dict(ok=True, output=output, project_tool=receipt, verification_scope=SCOPE)

    def after_check(self, passed):
        self.checked = self.used.copy() if passed else set()

    def finish(self, ws, done, required):
        saved = []
        eligible = self.checked - self.carried
        if (eligible and self.mode == 'project' and done and ws.passed and
                required <= ws.passed and ws.verified_revision == ws.revision):
            fd = self._directory()
            try:
                for name in sorted(eligible):
                    spec = self.items[name]
                    filename = digest(spec) + '.json'
                    handle = os.open(filename, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600, dir_fd=fd)
                    with os.fdopen(handle, 'w') as f:
                        f.write(encode(spec))
                    saved.append(name)
            finally:
                os.close(fd)
        return dict(mode=self.mode, events=self.events, saved=saved)
