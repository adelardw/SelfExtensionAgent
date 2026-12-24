"""Provenance checks for offline harness comparison and legacy-log inventory."""
from __future__ import annotations

from dataclasses import asdict
import asyncio
import hashlib
import json
import math
import random
from pathlib import Path
import time
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .pareto import Observation, frontier, grid, promote, select, summarize
from .coalitions import attribution, breeding_pool


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False,
                                   ensure_ascii=False).encode()).hexdigest()


def read_report(path):
    path = Path(path)
    if path.stat().st_size > 32*1024*1024:
        raise ValueError('Oversized evaluation report')
    value = json.loads(path.read_text())
    if not isinstance(value, dict) or value.get('scenario') != 'parameterized_quality_ladder_not_public_benchmark':
        raise ValueError('Not a quality-ladder report')
    return value


def observations(report, repeat):
    """Only complete, attributable, unmodified executions may guide selection."""
    if report.get('schema_version') != 2:
        raise ValueError('Legacy report lacks execution/protocol provenance')
    required = ('run_id', 'source_id', 'evaluation_protocol', 'configuration',
                'cases_sha256', 'dependency_lock_sha256', 'expected_cases')
    if any(not report.get(k) for k in required):
        raise ValueError('Missing provenance')
    if report.get('source_unchanged_during_run') is not True:
        raise ValueError('Source changed or stability not recorded')
    expected = report['expected_cases']
    rows = report.get('reports', [])
    if len(set(expected)) != len(expected) or sorted(x['case'] for x in rows) != sorted(expected):
        raise ValueError('Incomplete or duplicated tasks')
    output = []
    for row in rows:
        result = row['result']
        flags = ('passed', 'answer_passed', 'process_passed', 'false_accept')
        if any(type(row.get(k)) is not bool for k in flags):
            raise ValueError('Missing independent outcome flags')
        if row.get('independent_check', {}).get('ok') is not row['answer_passed']:
            raise ValueError('Independent check and score disagree')
        success = row['answer_passed'] and row['process_passed'] and result.get('status') == 'done'
        wire_rule = report.get('completion_rule','answer')
        if wire_rule not in {'answer','answer_and_process'}:
            raise ValueError('Unknown completion rule')
        false_accept = result.get('status') == 'done' and not (
            success if wire_rule == 'answer_and_process' else row['answer_passed'])
        if row['passed'] != success or row['false_accept'] != false_accept:
            raise ValueError('Outcome and completion disagree')
        if (result.get('status') == 'error' or result.get('cost_estimated') is not False
                or result.get('token_budget', {}).get('estimated', 0)
                or result.get('failed_requests', 0) or result.get('tokens', 0) <= 0):
            raise ValueError('Uncertain usage or infrastructure failure; retain report, stop comparison')
        if (isinstance(result.get('cost'), bool) or not isinstance(result.get('cost'), (int, float))
                or not math.isfinite(result['cost']) or result['cost'] < 0):
            raise ValueError('Missing or invalid reported USD cost')
        output.append(Observation(
            task=f"{row['case']}:{report['seed']}", family=row['case'], domain=row['domain'],
            repeat=repeat, run_id=f"{report['run_id']}:{row['case']}",
            quality=float(success), tokens=result['tokens'], seconds=row['seconds'],
            # The legacy wire flag covers wrong answers. Selection must
            # additionally reject "done" with a violated process constraint.
            false_accept=result.get('status') == 'done' and not success))
    return output


def identity(report):
    fields = {k: report.get(k) for k in ('source_id', 'configuration', 'model',
              'provider_only', 'reasoning', 'evaluation_protocol', 'dependency_lock_sha256')}
    if report['configuration'].get('backend') in {'llama_cpp','ollama'}:
        rows = [r['result'] for r in report['reports']]
        signatures = {(r.get('provider'), r.get('model'), r.get('parameter_count'),
                       r.get('model_file'), r.get('model_size_bytes')) for r in rows}
        if len(signatures) != 1:
            raise ValueError('Local model changed during evaluation')
        provider, model, count, filename, size = signatures.pop()
        if (provider != report['configuration']['backend'] or model != report['model']
                or type(count) is not int or not 0 < count <= 10_000_000_000):
            raise ValueError('Invalid local model identity')
        fields['local_model'] = dict(parameters=count, filename=filename, size=size)
    return fields


def load_stage(paths):
    """A repeated stage uses one exact task set and one immutable variant."""
    records, rows, expected, protocol = [], [], None, None
    executed = []
    candidates = {'measured': 0, 'correct_seen': 0, 'lost': 0, 'paused_with_correct': 0}
    for repeat, path in enumerate(paths):
        report = read_report(path)
        key = digest(identity(report))
        task_set = (report.get('seed'), report.get('cases_sha256'), sorted(report.get('expected_cases', [])))
        if protocol is not None and (key != protocol or task_set != expected):
            raise ValueError('Repeated executions changed variant or tasks')
        protocol, expected = key, task_set
        rows.extend(observations(report, repeat))
        for item in report['reports']:
            if type(item.get('candidate_correct_any')) is bool:
                candidates['measured'] += 1
                if item['candidate_correct_any']:
                    candidates['correct_seen'] += 1
                    candidates['lost'] += int(not item['passed'])
                    candidates['paused_with_correct'] += int(item['result']['status']=='paused')
            agents = item['result'].get('agents')
            if agents is not None:
                if not isinstance(agents, list):
                    raise ValueError('Invalid execution tree')
                executed.append(agents)
        records.append({'path': str(path), 'sha256': hashlib.sha256(Path(path).read_bytes()).hexdigest()})
    grid(rows)
    execution = {'reported': len(executed),
                 'with_workers': sum(any(n.get('tokens', 0) > 0 for n in group) for group in executed),
                 'workers': sum(map(len, executed)),
                 'max_depth': max((n.get('depth', 0) for a in executed for n in a), default=0)}
    return {'identity': identity(report), 'tasks': expected, 'records': records, 'execution': execution,
            'candidate_diagnostics': candidates,
            'observations': [asdict(x) for x in rows], 'summary': summarize(rows)}


def compatible(parent, candidate):
    """Candidate knobs may differ; model/evaluator/source/task protocol may not."""
    left, right = parent['identity'], candidate['identity']
    for key in ('model', 'provider_only', 'reasoning', 'evaluation_protocol', 'dependency_lock_sha256', 'source_id', 'local_model'):
        if left.get(key) != right.get(key):
            raise ValueError(f'Incompatible comparison: {key}')
    if parent['tasks'] != candidate['tasks']:
        raise ValueError('Incompatible task set')
    tunable = set(Knobs.model_fields)
    def fixed(config):
        other = {k:v for k,v in config.items() if k not in tunable}
        other['orchestration'] = {k:v for k,v in config.get('orchestration',{}).items()
                                  if k not in TeamLimits.model_fields}
        return other
    if fixed(left['configuration']) != fixed(right['configuration']):
        raise ValueError('Non-tunable configuration changed (budget, permissions, backend or checks)')


def inventory(directory):
    """Legacy evidence remains diagnostic: never infer repetitions from seeds."""
    groups, rejected = {}, []
    for path in sorted(Path(directory).glob('*.json')):
        try:
            report = read_report(path)
        except (ValueError, OSError):
            continue
        try:
            rows = observations(report, 0)
        except (ValueError, KeyError, TypeError) as exc:
            rejected.append({'path': str(path), 'reason': str(exc)})
            continue
        key = digest({'variant': identity(report), 'tasks': report['cases_sha256'], 'seed': report['seed']})
        group = groups.setdefault(key, {'paths': [], 'run_ids': [], 'tasks': len(rows)})
        if report['run_id'] not in group['run_ids']:
            group['run_ids'].append(report['run_id']); group['paths'].append(str(path))
    for group in groups.values():
        group['repeats'] = len(group['run_ids'])
        group['ready_for_comparison'] = group['repeats'] >= 3
    return {'groups': groups, 'excluded': rejected,
            'note': 'No promotion from single runs, mixed sources, or legacy reports; no API calls.'}


class StrictModel(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True, allow_inf_nan=False)


class TeamLimits(StrictModel):
    # Only topology may evolve. Permissions, models, spend and tests stay fixed.
    max_nodes: int = Field(ge=1,le=12)
    max_depth: int = Field(ge=1,le=3)
    max_branches: int = Field(ge=1,le=6)
    mind_turns: int = Field(ge=2,le=16)


class Knobs(StrictModel):
    orchestration: TeamLimits | None = None
    context_policy: Literal['bounded', 'adaptive', 'single_action'] | None = None
    planning: Literal['adaptive', 'required'] | None = None
    source_prefetch_bytes: int | None = Field(default=None, ge=0, le=4800)
    result_memory: bool | None = None
    completion_review: bool | None = None
    adaptive_tools: bool | None = None


class Variant(StrictModel):
    name: str = Field(pattern=r'^[a-z][a-z0-9_-]{0,39}$')
    parent: str | None = None
    knobs: Knobs = Field(default_factory=Knobs)


class Stage(StrictModel):
    seed: int = Field(ge=0, le=2**31-1)
    cases: list[str] = Field(min_length=1, max_length=10)


class Promotion(StrictModel):
    draws: int = Field(default=10000, ge=100, le=100000)
    threshold: float = Field(default=.7, gt=.5, le=1)
    quality_loss: float = Field(default=.1, ge=0, le=1)
    cost_growth: float = Field(default=.5, ge=0, le=2)
    seed: int = Field(default=0, ge=0)


class Deployment(StrictModel):
    consistency_floor: float | None = Field(default=None, ge=0, le=1)
    quality_floor: float = Field(default=.7, ge=0, le=1)
    domain_floor: float = Field(default=.5, ge=0, le=1)
    max_tokens: int = Field(default=80000, gt=0, le=80000)
    max_seconds: float = Field(default=180., gt=0, le=300)
    max_false_accept: float = Field(default=0., ge=0, le=1)


class SearchPlan(StrictModel):
    backend: Literal['openrouter', 'llama_cpp', 'ollama'] = 'openrouter'
    coalition_screen: bool = False
    model: str = Field(min_length=1)
    provider: str = Field(min_length=1)
    reasoning: Literal['low', 'medium', 'high'] = 'low'
    repeats: int = Field(default=3, ge=3, le=5)
    budget_per_task_usd: float = Field(default=.02, ge=0, le=.1)
    total_budget_usd: float = Field(default=1.3, ge=0, le=5)
    timeout_seconds: int = Field(default=180, ge=10, le=300)
    max_campaign_seconds: int = Field(default=1800, ge=60, le=7200)
    offspring: int = Field(default=0,ge=0,le=3)
    variants: list[Variant] = Field(min_length=2, max_length=6)
    screen: Stage
    dev: Stage
    test: Stage
    promotion: Promotion = Field(default_factory=Promotion)
    deployment: Deployment = Field(default_factory=Deployment)

    @model_validator(mode='after')
    def consistent(self):
        from .quality_cases import cases
        from .quality_transfer_cases import transfer_cases
        catalog = {c.name: c.domain for c in cases()+transfer_cases()}
        if self.backend == 'openrouter':
            if min(self.total_budget_usd, self.budget_per_task_usd) <= 0:
                raise ValueError('Cloud campaigns require positive budget limits')
        elif self.provider != self.backend or self.budget_per_task_usd or self.total_budget_usd:
            raise ValueError('Local experiments require matching local provider and zero USD limits')
        seen = set()
        for stage in (self.screen, self.dev, self.test):
            if len(set(stage.cases)) != len(stage.cases) or any(c not in catalog for c in stage.cases):
                raise ValueError('Unknown or duplicate case')
            if seen.intersection(stage.cases):
                raise ValueError('Screen/dev/test must use disjoint task families, not just new seeds')
            seen.update(stage.cases)
            if {catalog[c] for c in stage.cases} != {'software', 'mathematics', 'algorithms'}:
                raise ValueError('Every stage must cover software, mathematics and algorithms')
        if self.offspring and (len(self.variants)+self.offspring>6 or
                any(v.knobs.orchestration is None or v.name.startswith('offspring_') for v in self.variants)):
            raise ValueError('Evolution needs explicit team limits, at most six total variants and reserved offspring_ names')
        names = set()
        for i, variant in enumerate(self.variants):
            if variant.name in names or (i == 0 and variant.parent is not None):
                raise ValueError('Invalid baseline or duplicate variant')
            if i and variant.parent not in names:
                raise ValueError('Parent must be an earlier variant')
            names.add(variant.name)
        if self.coalition_screen:
            configs = list(self.configurations().values())
            if len(configs) != 4 or any(v.knobs.orchestration is None for v in self.variants):
                raise ValueError('Need four explicit coalition arms')
            if any(v.parent != self.variants[0].name for v in self.variants[1:]):
                raise ValueError('All coalition arms must use the same baseline')
            solo, memory, team, both = configs
            if (solo['result_memory'] or solo['orchestration']['max_nodes'] != 1
                    or team['orchestration']['max_nodes'] <= 1
                    or memory != dict(solo, result_memory=True)
                    or team != dict(solo, orchestration=team['orchestration'])
                    or both != dict(team, result_memory=True)):
                raise ValueError('Expected matched solo, memory, team and joint arms')
        return self

    def envelope(self):
        # Freeze the winner and its comparator before opening the test split.
        tests = 2 if self.coalition_screen else 1
        tasks = self.repeats*((len(self.variants)+self.offspring)*(len(self.screen.cases)+len(self.dev.cases))+tests*len(self.test.cases))
        return {'maximum_task_executions': tasks,
                'maximum_reserved_usd': round(tasks*self.budget_per_task_usd, 8),
                'authorized_campaign_cap_usd': self.total_budget_usd,
                'campaign_wall_time_limit_seconds': self.max_campaign_seconds,
                'fits_full_search': tasks*self.budget_per_task_usd <= self.total_budget_usd+1e-10,
                'cost_objective': 'total_tokens; USD and latency are separately recorded',
                'calls_without_live': 0}

    def configurations(self):
        configs = {}
        for variant in self.variants:
            configs[variant.name] = dict(configs.get(variant.parent, {
                'planning': 'adaptive', 'source_prefetch_bytes': 0, 'context_policy': 'bounded',
                'result_memory': True, 'completion_review': False, 'adaptive_tools': True}))
            configs[variant.name].update(variant.knobs.model_dump(exclude_none=True))
        if len({digest(c) for c in configs.values()}) != len(configs):
            raise ValueError('Duplicate effective configurations')
        return configs


def propose_team(records, configs, seed, *, eligible=None):
    """One reproducible crossover and trail-weighted mutation using SCREEN results only."""
    rng = random.Random(seed)
    ranges = {'max_nodes':(1,4,6,9,12), 'max_depth':(1,2,3),
              'max_branches':(1,2,3,4,6), 'mind_turns':(3,5,8,12,16)}
    if eligible is not None:
        # Restrict the factorial experiment to ordinary desktop ceilings.
        ranges['max_branches'] = (1,2,3,4)
    trails = {key:{v:1. for v in vals} for key,vals in ranges.items()}
    parents = {}
    for name, row in records.items():
        if 'screen' not in row or (eligible is not None and name not in eligible):
            continue
        scores = row['screen']['summary']
        for values in trails.values():
            for value in values:
                values[value] *= .8
        if scores['false_accept'] or scores['quality'] <= 0 or row['status'] != 'retained':
            continue
        parents[name] = scores
        reward = scores['quality'] / (1 + scores['tokens']/10000)
        for key, value in configs[name]['orchestration'].items():
            trails[key][value] = trails[key].get(value,1.) + reward
    if not parents:
        return None
    elite = frontier(parents)
    first = rng.choice(elite)
    second = rng.choice([n for n in parents if n!=first] or [first])
    for _ in range(64):
        genes = {k:configs[rng.choice((first,second))]['orchestration'][k] for k in ranges}
        key = rng.choice(list(ranges))
        options = [v for v in trails[key] if v!=genes[key]]
        genes[key] = rng.choices(options,weights=[trails[key][v] for v in options])[0]
        if genes['max_nodes']==1 or max(genes['max_depth'],genes['max_branches'])>=genes['max_nodes']:
            continue
        candidate = dict(configs[first],orchestration=TeamLimits(**genes).model_dump())
        if candidate not in configs.values():
            return candidate, {'parents':[first,second], 'mutation':key, 'seed':seed, 'source':'screen'}
    return None


def check_execution(row, limits):
    """Distinguish a generated branch from an unused slot or rejected call."""
    agents = row['result'].get('agents')
    if not isinstance(agents, list) or len(agents) >= limits['max_nodes']:
        raise ValueError('Missing or inconsistent execution tree')
    depths = {'main': 0}
    for node in agents:
        if not isinstance(node, dict):
            raise ValueError('Invalid execution tree entry')
        name, depth, tokens = node.get('id'), node.get('depth'), node.get('tokens')
        if (not isinstance(name, str) or not name or name in depths or type(depth) is not int
                or not 1 <= depth <= limits['max_depth'] or type(tokens) is not int or tokens < 0):
            raise ValueError('Invalid execution tree node')
        depths[name] = depth
    for node in agents:
        if depths.get(node.get('parent')) != node['depth'] - 1:
            raise ValueError('Invalid execution tree parent')
    if sum(n['tokens'] for n in agents) > row['result']['tokens']:
        raise ValueError('Inconsistent worker usage')


def save_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    temporary.replace(path)


async def campaign(plan, directory, evaluate, fingerprint):
    """Bounded configuration search. evaluate is the real quality-ladder runner.

    Reserve full per-task allowances BEFORE each group. Interrupted groups keep
    their reservations/evidence; rerunning never silently overwrites a campaign.
    Promoted-but-dominated variants remain eligible as parents. No auto-deploy.
    """
    configs = plan.configurations()
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=False)
    initial = fingerprint()
    deadline = time.monotonic()+plan.max_campaign_seconds
    archive = {'version': 1, 'plan': plan.model_dump(), 'plan_id': digest(plan.model_dump()),
               'fingerprint': initial, 'status': 'running', 'reserved_usd': 0.,
               'reservations': [], 'variants': {}, 'frontier': [], 'selected': None,
               'test_used_for_selection': False, 'production_changed': False}
    executions = set()

    def persist():
        save_json(directory/'archive.json', archive)

    async def collect(name, phase):
        stage = getattr(plan, phase)
        record = archive['variants'][name]
        stage_dir = directory/name/phase
        stage_dir.mkdir(parents=True)
        paths = []
        for repeat in range(plan.repeats):
            remaining = deadline-time.monotonic()
            if remaining <= 0:
                raise ValueError('Campaign wall-time budget exhausted')
            if fingerprint() != initial:
                raise ValueError('Source/config changed during campaign')
            reserve = len(stage.cases)*plan.budget_per_task_usd
            if archive['reserved_usd']+reserve > plan.total_budget_usd+1e-10:
                raise ValueError('Campaign budget exhausted before next evaluation')
            target = stage_dir/f'repeat-{repeat}.json'
            archive['reserved_usd'] = round(archive['reserved_usd']+reserve, 8)
            receipt = {'variant': name, 'phase': phase, 'repeat': repeat,
                       'reserved_usd': reserve, 'path': str(target), 'state': 'started'}
            archive['reservations'].append(receipt)
            persist()
            await asyncio.wait_for(
                evaluate(plan, stage, configs[name], target, stage_dir/f'work-{repeat}'),
                timeout=remaining)
            if fingerprint() != initial:
                raise ValueError('Source/config changed during evaluation')
            report = read_report(target)
            observations(report, repeat)
            if report['run_id'] in executions:
                raise ValueError('Duplicate execution across arms or splits')
            executions.add(report['run_id'])
            if (sorted(report['expected_cases']) != sorted(stage.cases) or report['seed'] != stage.seed
                    or report['model'] != plan.model or report['provider_only'] != plan.provider
                    or report['reasoning'] != plan.reasoning):
                raise ValueError('Runner did not execute the requested protocol')
            actual_config = report['configuration']
            if actual_config.get('backend', 'openrouter') != plan.backend:
                raise ValueError('Runner changed backend')
            if plan.backend == 'llama_cpp' and report.get('generation_seed') != 3407 + repeat:
                raise ValueError('Local generation seed schedule changed')
            if plan.backend != 'openrouter' and (actual_config.get('max_cost_usd') != 0
                    or actual_config.get('allow_web') is not False
                    or actual_config['orchestration'].get('same_model') is not True
                    or actual_config['orchestration'].get('local_slots') != 1
                    or any(r['result']['cost'] != 0 for r in report['reports'])):
                raise ValueError('Unattributed local model usage')
            identity(report)
            if plan.coalition_screen:
                limits = configs[name]['orchestration']
                for row in report['reports']:
                    check_execution(row, limits)
            if any((any(actual_config.get(k,{}).get(sub)!=val for sub,val in v.items())
                    if k=='orchestration' else actual_config.get(k)!=v) for k,v in configs[name].items()):
                raise ValueError('Runner did not execute the requested knobs')
            actual = sum(row['result']['cost'] for row in report['reports'])
            if actual > reserve+1e-8 or any(
                    r['result']['cost'] > plan.budget_per_task_usd+1e-8 for r in report['reports']):
                raise ValueError('Reported cost exceeded reserved envelope')
            receipt.update(state='completed', reported_cost_usd=actual)
            paths.append(target)
            persist()
        data = load_stage(paths)
        # All phases of a variant must use the same source/configuration.
        for other in ('screen', 'dev', 'test'):
            if other in record and data['identity'] != record[other]['identity']:
                raise ValueError('Variant changed between evaluation stages')
        record[phase] = data
        persist()
        return data

    persist()
    try:
        baseline = plan.variants[0].name
        eligible = None
        if plan.coalition_screen:
            # Evaluate the complete factorial before pruning or opening dev.
            # A useful joint arm may have two individually dominated parts.
            names = list(configs)
            stages = []
            for v in plan.variants:
                archive['variants'][v.name] = {
                    'parent': v.parent, 'knobs': configs[v.name], 'status': 'pending'}
                screen = await collect(v.name, 'screen')
                if stages:
                    compatible(stages[0], screen)
                stages.append(screen)
            game = attribution(stages)
            eligible = breeding_pool(names, stages, game['effects'])
            archive['coalition'] = dict(game, arms=names, breeding_pool=list(eligible))
            persist()
        for index in range(len(plan.variants)+plan.offspring):
            lineage = None
            if index < len(plan.variants):
                variant = plan.variants[index]
            else:
                proposed = propose_team(archive['variants'], configs, plan.screen.seed+index, eligible=eligible)
                if proposed is None:
                    break
                config, lineage = proposed
                variant = Variant(name=f'offspring_{index}',parent=lineage['parents'][0],knobs=Knobs(**config))
                configs[variant.name] = config
            record = archive['variants'].setdefault(variant.name, {
                'parent': variant.parent, 'knobs': configs[variant.name], 'status': 'pending'})
            if lineage:
                record['lineage'] = lineage
            if variant.parent and archive['variants'][variant.parent]['status'] != 'retained':
                record['status'] = 'parent_not_promoted'
                persist()
                continue
            screen = record.get('screen') or await collect(variant.name, 'screen')
            if variant.parent and (not plan.coalition_screen or lineage):
                parent = archive['variants'][variant.parent]['screen']
                compatible(parent, screen)
                record['promotion'] = promote(
                    [Observation(**x) for x in parent['observations']],
                    [Observation(**x) for x in screen['observations']], **plan.promotion.model_dump())
                if not record['promotion']['promoted'] or (plan.coalition_screen and (
                        screen['summary']['false_accept'] or not screen['execution']['with_workers'])):
                    record['status'] = 'rejected_at_screen'
                    persist()
                    continue
                if eligible is not None:
                    eligible.append(variant.name)
            dev = await collect(variant.name, 'dev')
            if variant.name != baseline:
                compatible(archive['variants'][baseline]['dev'], dev)
            record['status'] = 'retained'
            summaries = {n: v['dev']['summary'] for n, v in archive['variants'].items() if v['status'] == 'retained'}
            archive['frontier'] = frontier(summaries)
            persist()
        summaries = {}
        for n, v in archive['variants'].items():
            if v['status'] != 'retained':
                continue
            if plan.coalition_screen:
                if v['screen']['summary']['false_accept']:
                    v['excluded'] = 'false_completion_on_screen'
                    continue
                if v['knobs']['orchestration']['max_nodes'] > 1 and not v['dev']['execution']['with_workers']:
                    v['excluded'] = 'no_worker_inference_on_dev'
                    continue
            summaries[n] = v['dev']['summary']
        archive['frontier'] = frontier(summaries)
        winner = select(summaries, **plan.deployment.model_dump())
        archive['selected'] = winner
        if plan.coalition_screen and winner:
            archive['test_comparator'] = baseline
        archive['status'] = 'no_admissible_candidate' if winner is None else 'selected_on_dev'
        persist()  # Selection frozen before exposing any test result.
        if winner is not None:
            test = await collect(winner, 'test')
            passed = select({winner: test['summary']}, **plan.deployment.model_dump()) is not None
            if plan.coalition_screen and winner != baseline:
                control = await collect(baseline, 'test')
                compatible(control, test)
                delta = {k: test['summary'][k] - control['summary'][k]
                         for k in ('quality', 'tokens', 'seconds', 'false_accept')}
                archive['heldout_delta'] = delta
                passed = (passed and (configs[winner]['orchestration']['max_nodes'] == 1
                          or test['execution']['with_workers'] > 0)
                          and delta['quality'] >= 0 and delta['false_accept'] <= 0
                          and (delta['quality'] > 0 or delta['tokens'] < 0 or delta['false_accept'] < 0))
            archive['status'] = 'validated_on_reserved_families' if passed else 'test_failed_no_deployment'
            # The exact profile is a reviewable output, never installed by this runner.
            from src.agent_train.trajectory import harness_manifest
            save_json(directory/'selected-profile.json', {
                'runtime_id': harness_manifest()['source_id'],
                'candidate': winner, 'model': plan.model, 'provider': plan.provider, 'backend': plan.backend,
                'local_model': test['identity'].get('local_model'),
                'coalition_screen': plan.coalition_screen,
                'reasoning': plan.reasoning, 'coding_overrides': configs[winner],
                'evaluated_configuration': test['identity']['configuration'],
                'evaluation_protocol': test['identity']['evaluation_protocol'],
                'eligible_for_manual_adoption': passed, 'plan_id': archive['plan_id'],
                'source_id': test['identity']['source_id'],
                'note': 'Diagnostic family split; not a public benchmark. Transfer requires the evaluated configuration, not just the tuned knobs; task-specific checks belong to the evaluation protocol.'})
        persist()
    except (Exception, asyncio.CancelledError, KeyboardInterrupt) as exc:
        archive.update(status='stopped', error=type(exc).__name__+': '+str(exc)[:1000])
        persist()
        raise
    return archive


def apply_local_profile(config, path):
    """Explicit CLI import. Only local team ceilings and result memory transfer."""
    path = Path(path)
    if path.is_symlink() or path.stat().st_size > 256_000:
        raise ValueError('Invalid local profile file')
    profile = json.loads(path.read_text())
    if (not isinstance(profile, dict) or profile.get('eligible_for_manual_adoption') is not True
            or profile.get('coalition_screen') is not True
            or config.get('backend') not in {'llama_cpp', 'ollama'}
            or profile.get('backend') != config['backend'] or profile.get('model') != config['model']):
        raise ValueError('Need a validated profile for this local backend and model')
    knobs = Knobs.model_validate(profile.get('coding_overrides'))
    identity = profile.get('local_model')
    if (not knobs.orchestration or knobs.result_memory is None or not isinstance(identity, dict)
            or type(identity.get('parameters')) is not int or not 0 < identity['parameters'] <= 10_000_000_000):
        raise ValueError('Incomplete local experiment')
    from src.agent_train.trajectory import harness_manifest
    if profile.get('runtime_id') != harness_manifest()['source_id']:
        raise ValueError('Local profile was evaluated on another runtime')
    team = dict(config['orchestration'])
    for key, value in knobs.orchestration.model_dump().items():
        if key not in team or value > team[key]:
            raise ValueError(f'Profile exceeds the current {key} ceiling')
        team[key] = value
    return dict(config, orchestration=team, result_memory=knobs.result_memory,
                evaluated_local_model=identity)
