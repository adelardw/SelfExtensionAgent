"""Two-factor intervention on a fixed task grid. No inference or fitted rewards."""
from __future__ import annotations

from statistics import mean

from .pareto import Observation, grid


def decompose(values):
    """Order: baseline, memory, delegation, both. Units are those of the input."""
    base, memory, team, both = values
    synergy = both - memory - team + base
    return {
        'memory': ((memory - base) + (both - team)) / 2,
        'delegation': ((team - base) + (both - memory)) / 2,
        'interaction': synergy,
        'joint_delta': both - base,
    }


def attribution(stages):
    """Exact Shapley values for the observed 2x2 table, not individual agents.

    Tasks are paired. Repeats within an arm are averaged, not treated as
    matched random draws across policies. Keep cost and quality separate.
    """
    if len(stages) != 4:
        raise ValueError('Need all four screen arms')
    groups, seen, previous = [], set(), None
    for stage in stages:
        rows = [Observation(**x) for x in stage['observations']]
        grouped = grid(rows)
        if any(x.run_id in seen for x in rows):
            raise ValueError('Coalition arms share an execution')
        seen.update(x.run_id for x in rows)
        protocol = sorted((x.task, x.family, x.domain, x.repeat) for x in rows)
        if previous is not None and protocol != previous:
            raise ValueError('Unmatched coalition task grids')
        previous = protocol
        groups.append(grouped)
    tasks = {}
    metrics = ('quality', 'tokens', 'seconds', 'false_accept')
    for task in sorted(groups[0]):
        tasks[task] = {
            metric: decompose([mean(getattr(x, metric) for x in g[task]) for g in groups])
            for metric in metrics}
    effects = {metric: {key: mean(x[metric][key] for x in tasks.values())
                        for key in ('memory', 'delegation', 'interaction', 'joint_delta')}
               for metric in metrics}
    return {'scope': 'screen only, effect of enabling capabilities on these tasks',
            'effects': effects, 'tasks': tasks}


def breeding_pool(names, stages, effects):
    """Keep useful combinations even if neither singleton is beneficial.

    Compare each team to its memory-matched solo control. A candidate may
    trade cost for progress but cannot breed from a false completion.
    """
    pool = []
    for i, sign in ((2, -1), (3, 1)):
        team, solo = stages[i], stages[i-2]
        score, control = team['summary'], solo['summary']
        if score['false_accept'] or not score['quality'] or not team['execution']['with_workers']:
            continue
        # Conditional marginal = Shapley +/- half the interaction.
        marginal = {k: e['delegation'] + sign * .5 * e['interaction'] for k,e in effects.items()}
        gain = marginal['quality']
        if gain > 1e-12 or (abs(gain) < 1e-12 and
                            (marginal['tokens'] < -1e-12 or control['false_accept'])):
            pool.append(names[i])
    return pool
