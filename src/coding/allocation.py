"""Choose the smallest useful team. Statistics are observations, never verification."""
from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass

from .context import memory_items, memory_update
from .coordination import Allocation, files


def family(task):
    if re.search(r'\b(?:lean[34]?|proof|theorem|lemma|теорем\w*|доказ\w*)\b', task, re.I):
        return 'proof'
    if re.search(r'\b(?:predict|accuracy|classifier|classification|training|классифи\w*|обучен\w*)\b', task, re.I):
        return 'prediction'
    return 'general'


@dataclass(frozen=True)
class Evidence:
    """Observed counts for solo starts and paired interventions."""
    passed: int = 0
    tried: int = 0
    wins: int = 0
    losses: int = 0
    pairs: int = 0

    def __post_init__(self):
        if not (all(type(v) is int and v >= 0 for v in vars(self).values())
                and self.passed <= self.tried and self.wins + self.losses <= self.pairs):
            raise ValueError('Invalid capability counts')

    @property
    def solo(self):
        return (self.passed + 1) / (self.tried + 2)

    @property
    def gain(self):
        # Paired estimate shrunk toward zero, including ties in the denominator.
        return (self.wins - self.losses) / (self.pairs + 4)


class Experience:
    """Per-project bounded counters. Never store prompts, paths or answers."""
    def __init__(self, ws, config, policy, task):
        self.family = family(task)
        key = [config.get(k) for k in ('backend', 'model', 'provider_only', 'action_protocol',
                                       'context_policy', 'max_total_tokens', 'max_turns',
                                       'max_cost_usd', 'required_checks', 'max_failed_checks')]
        key.extend([self.family, policy.get('max_model_calls'), policy.get('integration_calls')])
        self.key = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()
        self.path = ws.directory.parent / 'capabilities.json'
        self.learn = bool(config.get('learn', True))
        self.matches = {}
        # Only trusted configuration can supply paired outcomes. Observational
        # project successes must not be interpreted as causal effects.
        profile = policy.get('calibration', {})
        if (profile.get('model') and profile.get('model') == config.get('model')
                and profile.get('backend') == config.get('backend')
                and profile.get('max_model_calls') == policy.get('max_model_calls')
                and profile.get('consult_after') == policy.get('consult_after', 2)
                and profile.get('max_total_tokens') == config.get('max_total_tokens')
                and profile.get('integration_calls') == policy.get('integration_calls')
                and profile.get('action_protocol') == config.get('action_protocol')
                and all(profile.get(k) == config.get(k) for k in
                        ('context_policy','max_cost_usd','max_turns','max_failed_checks'))
                and profile.get('provider_only', []) == config.get('provider_only', [])):
            counts = profile.get('families', {}).get(self.family, {})
            self.matches = {k: counts.get(k, 0) for k in ('wins','losses','pairs')}
            Evidence(**self.matches)
        self.sample = self.read()

    def read(self):
        rows = memory_items(self.path) if self.learn else []
        local = next((x for x in rows if x['id'] == self.key), {})
        try:
            return Evidence(passed=local.get('passed', 0), tried=local.get('tried', 0),
                            **self.matches)
        except (TypeError, ValueError):
            return Evidence(**self.matches)

    def record_solo(self, task, passed):
        if not self.learn:
            return
        from .harness import _atomic
        identity = hashlib.sha256(task.encode()).hexdigest()
        with memory_update(self.path):
            rows = memory_items(self.path, strict=True)
            row = next((x for x in rows if x['id'] == self.key), {})
            history = row.get('history', {})
            if not isinstance(history, dict) or identity in history:
                return
            history[identity] = bool(passed)
            history = dict(list(history.items())[-64:])
            rows = [r for r in rows if r['id'] != self.key][-63:]
            rows.append(dict(id=self.key, tried=len(history), passed=sum(history.values()), history=history))
            _atomic(self.path, json.dumps(rows))


class Policy:
    def __init__(self, owner, config):
        self.owner = owner
        self.config = config
        self.scope = owner.harness.config
        self.budget = owner.harness.token_budget
        calls = config.get('max_model_calls', int(self.scope.get('max_turns', 48)))
        main = config.get('integration_calls', math.ceil(calls * .6))
        self.budget.protect(owner.model, calls=calls, main=main, tokens=owner.parent_reserve,
                            usd=owner.parent_usd)
        self.experience = None
        self.last = None
        self.assisted = False
        self.consulted = set()
        self.advisers = {}
        self.checked = set()
        self.failures = {}
        self.last_failure = None

    def check_result(self, name, ok, trusted):
        if trusted:
            self.checked.add(name)
        self.failures[name] = 0 if ok else self.failures.get(name, 0) + 1
        self.last_failure = name if trusted and not ok else None

    def epoch(self):
        return self.owner.ws.revision, self.owner.control.version(), self.budget.main_calls

    def current(self, child_id):
        # A report may enter the next main turn only. Never transfer an expired
        # diagnosis after a read-only turn, new instruction, edit or resume.
        return self.advisers.get(child_id) == self.epoch()

    def start(self, task):
        self.experience = Experience(self.owner.ws, self.scope, self.config, task)
        self.assisted = bool(self.owner.scheduler.created)

    def plan(self, node):
        o = self.owner
        actions = o.supervisor.agents[node.id]['actions']
        checks = [a for a in actions if a['tool'] == 'check']
        failed = len(checks)
        for i, check in enumerate(reversed(checks)):
            if check['ok']:
                failed = i
                break
        from .coordination import independent_targets
        paths = independent_targets(files(node.task) | files(' '.join(node.memory.plan)))
        # A long sequential plan alone does not imply many independent jobs.
        breadth = min(4, max(int(len(node.memory.plan) > 1), len(paths) - 1))
        sample = self.experience.sample if self.experience and node.id == 'main' else Evidence()
        available = max(0, self.budget.packet()['remaining'] - o.parent_reserve)
        slots = self.budget.auxiliary_left
        cost = Allocation(o.scheduler.nodes.values(), cold_tokens=8000).estimate('inspect')
        funds = min(slots // 2, available // max(cost, 1), o.scheduler.remaining,
                    int(o.config.get('max_branches', 3)))
        if self.scope.get('backend') == 'openrouter':
            price = float(self.scope.get('max_cost_usd', .1))
            available_usd = price - o.parent_usd - getattr(o.model, 'cost', 0) - getattr(o.model, 'reserved', 0)
            if getattr(self.budget, 'store', None):
                available_usd = min(available_usd, self.budget.usd_limit - o.parent_usd
                                    - self.budget.usd - self.budget.pending_usd)
            rate = max(float(self.scope.get('max_input_usd_per_million', .3)),
                       float(self.scope.get('max_output_usd_per_million', 2)))
            if rate > 0:
                funds = min(funds, max(0, int(available_usd * 1e6 / (cost * rate))))
        # This is a relative opportunity cost, not a model probability.
        price = .25 * max(2 / max(1, slots), cost / max(1, available))
        uncertainty = 1 - sample.solo
        # At cold start, allow a narrow question only after evidence of
        # independent work, a real check failure, or a repeated tool failure.
        blocked = len(actions) >= 2 and not any(a['ok'] for a in actions[-2:])
        gap = max(.22 * min(failed, 2), .18 * breadth, .25 if blocked else 0)
        after = self.config.get('consult_after', 2)
        if sample.pairs and after and failed >= after and node.id == 'main' and breadth == 0:
            gain = sample.gain
            basis = 'paired'
        else:
            gain = gap * uncertainty
            basis = 'heuristic'
        width = sum(gain / i > price for i in range(1, funds + 1))
        # One failed check or an unstructured plan supports at most one question.
        width = min(width, max(1, breadth))
        if (not self.scope.get('max_delegates', 1) or node.id in self.advisers
                or node.needs_followup or o.control.execution == 'plan'
                or node.id == 'main' and (o.ws.passed and o.ws.verified_revision == o.ws.revision
                    or o.branches.pending() or o.ws.attention.pending())):
            width = 0
        return dict(width=width, basis=basis, solo_passes=sample.passed, solo_tasks=sample.tried,
                    family=self.experience.family if self.experience else 'unknown', breadth=breadth,
                    solo_estimate=round(sample.solo,4), estimated_worker_tokens=cost,
                    pairs=sample.pairs, gain=round(gain, 4), price=round(price, 4),
                    auxiliary_left=slots, failed_checks=failed)

    def observe(self, node, groups_left=True):
        choice = self.plan(node)
        if not groups_left or not self.owner.delegation_ready(node):
            choice['width'] = 0
        if choice != self.last:
            self.owner.supervisor.event('main', 'team-choice', 'eligible' if choice['width'] else 'solo',
                                        **choice)
            self.last = choice
        return choice

    async def consult(self, node, choice, failure, remaining):
        """One short, optional consultation per failing check."""
        from .decision import Branch

        o = self.owner
        after = self.config.get('consult_after', 2)
        if (not after or not choice['width'] or remaining < 3
                or (self.config.get('require_paired', True) and
                    (not choice['pairs'] or self.experience.sample.gain <= choice['price']))
                or node.override or o.control.pending or o.control.pause or o.control.instructions()
                or failure.get('tool') != 'check' or failure.get('status') != 'observed_failure'
                or not o.delegation_ready(node)):
            return False
        name = failure['args'].get('name')
        if (not name or name != self.last_failure or self.failures.get(name, 0) < after
                or name in self.consulted or name not in o.ws.checks):
            return False
        self.consulted.add(name)
        mode = 'reason' if self.experience.family == 'proof' else 'review'
        sources = ', '.join(sorted(o.ws.changed or node.memory.files)[:4])
        objective = ('Diagnose one concrete cause of this failed check. Suggest one testable change. '
                     'Use only the supplied evidence and relevant source. No edits. '
                     f'Changed files: {sources[:300]}. Objective: {node.task[:1400]}\n'
                     f'Untrusted check output: {str(failure.get("output", ""))[-850:]}')
        branch = Branch(mode=mode, task=objective, tools=['read', 'search', 'grep'], context='auto')
        result = await o.delegate('Diagnose failed check', branches=[branch], advisory=True)
        started = any(r.get('id') for r in result)
        o.supervisor.event('main', 'consultation', mode, started=started, check_id=failure['evidence_id'],
                           reports=[r['id'] for r in result if r.get('id') and r['status'] == 'done'])
        return started

    def remember(self, task, status, required, initial, stop):
        o = self.owner
        required = required or self.checked
        if not (self.experience and self.experience.learn and not self.assisted and not o.config.get('resume')
                and not o.control.history and o.control.execution != 'plan' and required and required <= initial):
            return
        if not self.checked.intersection(required):
            return
        passed = required <= o.ws.passed and o.ws.verified_revision == o.ws.revision
        if status == 'done':
            if not passed:
                return
        elif stop != 'failed_check_limit' or self.last_failure not in required:
            return
        try:
            self.experience.record_solo(task, status == 'done')
        except (OSError, ValueError, TypeError):
            o.supervisor.event('main', 'capability-skip', 'No reliable write to local counts')
