"""Run-local estimates. A tool observation is a progress signal, never proof of correctness."""
from __future__ import annotations

import re
from statistics import median

_CUES = {
    'verify': r'\b(run (?:the )?(?:tests|checks)|verify|запусти\w* тест\w*|прогон\w*)\b',
    'reason': r'\b(prove|proof|derive|invariant|complexity|bound|докаж\w*|доказ\w*|инвариант\w*|сложност\w*)\b',
    'review': r'\b(review|risk\w*|counterexample\w*|edge cases?|ревью|риск\w*|контрпример\w*|граничн\w*)\b',
    'research': r'\b(documentation|official docs|literature|документаци\w*|литератур\w*)\b',
    'plan': r'\b(plan|decompose|план\w*|декомпозиц\w*)\b',
}
_BLIND = re.compile(r'\b(blind(?:ly)?|independently|independent (?:review|check|proof)|'
                    r'вслепую|независимо|независим\w* (?:проверк|оценк|доказательств)\w*)\b', re.I)
_PATH = re.compile(r'[\w./-]+\.[a-zA-Z][\w-]{0,15}\b')


def terms(text):
    return set(re.findall(r'\w+', text.casefold()))


def files(text):
    return {p.removeprefix('./') for p in _PATH.findall(text)}


def independent_targets(paths):
    """Conservative path collision test. A basename alone is an ambiguous reference."""
    return paths - {p.rsplit('/',1)[-1] for p in paths if '/' in p}


def conflicts_with(paths, claimed):
    return bool(paths & claimed or any(
        a.rsplit('/', 1)[-1] == b.rsplit('/', 1)[-1] and ('/' not in a or '/' not in b)
        for a in paths for b in claimed))


def context_for(parent, branch):
    if parent.context == 'isolated' or branch.context == 'isolated':
        return 'isolated'
    if branch.context == 'auto' and _BLIND.search(branch.task):
        return 'isolated'
    return branch.context


def inherit(parent, node):
    """Route exact source by path. Keep file digests tied to the same selection."""
    memory = parent.memory
    state = node.memory
    state.inherited = {'parent':parent.id, 'context':node.context,
                       'scope':'Background only. Complete your assignment. Parent owns integration.'}
    if node.context == 'isolated':
        return
    state.evidence = memory.evidence[-8:]
    state.inherited.update(parent_task=parent.task[:1800], parent_summary=memory.summary[:1800],
                           parent_plan=memory.plan[:8], evidence_ids=list(state.evidence),
                           goal=memory.inherited.get('goal',parent.task)[:3000], original_task_evidence='0')
    targets = files(node.task) if node.context == 'auto' else set()
    exact = False
    if node.context == 'auto' and not targets and len(memory.reads) > 2:
        # A vague assignment should not clone the parent's whole source cache.
        # Prefer topic matches, break ties by most recent read.
        topic = terms(node.task.replace('_', ' '))
        ranked = sorted(reversed(memory.reads),
                        key=lambda p: len(topic & terms(p.replace('_', ' '))), reverse=True)
        targets = set(ranked[:2])
        exact = True
        state.inherited['other_sources'] = len(memory.reads) - len(targets)
    if node.context == 'auto' and targets and not exact:
        # A bare basename must not silently mix two different modules.
        inventory = set(memory.files) | set(memory.reads)
        selected = set()
        ambiguous = []
        for target in sorted(targets):
            if target in inventory:
                selected.add(target)
                continue
            matches = [p for p in inventory if p.rsplit('/',1)[-1] == target]
            if len(matches) == 1:
                selected.update(matches)
            elif matches:
                ambiguous.append(target)
        if ambiguous:
            state.inherited['ambiguous_sources'] = ambiguous[:6]
        targets, exact = selected, True
    for source, dest in ((memory.files, state.files), (memory.reads, state.reads)):
        for path, value in source.items():
            if not exact or path in targets:
                dest[path] = value


class Allocation:
    """Greedy incremental coverage under a shared node and token envelope."""
    def __init__(self, nodes, cold_tokens=1536):
        self.history = [n for n in nodes if n.depth and n.status in {'done','partial','error','interrupted','released'}]
        # Each token is charged to its actor once. A parent prediction includes
        # its descendants, even when they were scheduled many levels deeper.
        self.subtree = {}
        self.costs = []
        self.cold_tokens = max(1, int(cold_tokens))
        for node in sorted(self.history, key=lambda n: -n.depth):
            cost = node.tokens + self.subtree.get(getattr(node, 'id', None), 0)
            if cost > 0:
                parent = getattr(node, 'parent', '')
                self.subtree[parent] = self.subtree.get(parent, 0) + cost
                self.costs.append((getattr(node, 'initial_mode', '') or node.mode, cost))
        self.samples = {}

    def estimate(self, mode):
        if mode not in self.samples:
            costs = [cost for initial, cost in self.costs if initial == mode]
            fallback = [cost for _, cost in self.costs]
            cost = int(median(costs or fallback or [self.cold_tokens]))
            # A read, a model report or a mode switch gives no quality credit.
            # Estimate coverage per token. Only the external evaluator scores quality.
            self.samples[mode] = cost
        return self.samples[mode]

    def assign(self, branch, *, checks=False, web=False):
        if branch.mode != 'auto':
            return branch
        modes = [m for m, cue in _CUES.items() if re.search(cue, branch.task, re.I)
                 and (m != 'verify' or checks) and (m != 'research' or web)]
        return branch.model_copy(update={'mode':min(modes, key=self.estimate, default='inspect')})

    def wave(self, pending, selected, width, available):
        """Stable ties preserve the model's order. Unfunded jobs stay visible to the parent."""
        wave = []
        def scope(b):
            return (b.mode, b.context, getattr(b,"subswarm","inherit"),getattr(b,"harness","inherit"),tuple(sorted(b.tools)), frozenset(files(b.task)))
        covered = [(scope(b), terms(b.task)) for b in selected]
        choices = [(b, scope(b), terms(b.task), self.estimate(b.mode)) for b in pending]
        while choices and len(wave) < width:
            best, score = None, -1
            for i, (_, key, topic, cost) in enumerate(choices):
                if available is not None and cost > available:
                    continue
                overlap = max((len(t & topic) / max(1, len(t | topic))
                               for m,t in covered if m == key), default=0)
                # Defer near duplicates to the parent rather than silently
                # calling them resolved. Distinct scopes still get a chance.
                if overlap >= .9:
                    continue
                gain = (1 - overlap) / cost
                if gain > score:
                    best, score = i, gain
            if best is None:
                break
            branch, key, topic, cost = choices.pop(best)
            wave.append(branch)
            covered.append((key, topic))
            if available is not None:
                available -= cost
        return wave
