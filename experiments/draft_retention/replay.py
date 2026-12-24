"""One-command offline analysis, Python 3.11+. No model, network or trace access."""
import argparse
import collections
import hashlib
import itertools
import json
from pathlib import Path
import random
from statistics import mean

if __package__:
    from .verify import verify
else:
    from verify import verify

ROOT = Path(__file__).resolve().parent
DIGEST = '7658597ff15baede6464d02646f53ea709ceaa01460cbfa47406b0e6f3408555'


def admit(events):
    # Reference implementation with unbounded history for analysis only.
    # Eight distinct, admitted IDs form the duplicate suppression window.
    accepted = []
    for i, e in enumerate(events):
        if all(events[j]['id'] != e['id'] for j in accepted[-8:]):
            accepted.append(i)
    return accepted


def choose(events, k, policy):
    """Output positions using form and equality only, before reading any labels."""
    if k < 1 or k > 8:
        raise ValueError('k must be in [1,8]')
    stream = admit(events)
    if policy == 'fifo':
        return stream[-k:]
    if policy == 'first':
        return stream[:k]
    if policy == 'first_last':
        return stream[:1] + (stream[1:][1-k:] if k > 1 else [])
    if policy not in ('object', 'shape'):
        raise ValueError('Unknown policy')
    forms = {'match'} if policy == 'shape' else {'match', 'object'}
    anchor = next((i for i in reversed(stream) if events[i]['form'] in forms), None)
    if anchor is None or anchor in stream[-k:]:
        return stream[-k:]
    return [anchor] + (stream[1-k:] if k > 1 else [])


def run_metrics(run):
    ev = run['events']
    # Selectors receive no answers or grades.
    blind = [dict(id=e['id'], form=e['form']) for e in ev]
    metrics = {}
    for k in (1, 2, 3, 8):
        for policy in ('first','fifo','first_last','object','shape'):
            idx = choose(blind, k, policy)
            metrics[f'{policy}_{k}'] = int(any(ev[i]['hit'] for i in idx))
            metrics[f'{policy}_{k}_wrong_only'] = int(bool(idx) and not metrics[f'{policy}_{k}'])
            metrics[f'{policy}_{k}_refs'] = len(idx)
        metrics[f'gain_{k}'] = metrics[f'shape_{k}'] - metrics[f'fifo_{k}']
    delivered = run['status'] == 'done' and run['process'] and run['final']
    hit = any(e['hit'] for e in ev)
    metrics.update(seen=int(hit), delivered=int(delivered), lost=int(hit and not delivered),
                   outside=int(not hit and delivered), proposed=int(bool(ev)),
                   events=len(ev), admitted=len(admit(blind)), failed_request=int(run['failed_request']),
                   false_completion=int(run['status']=='done' and not delivered))
    return metrics


def summary(pairs):
    return {'runs': len(pairs), 'instances': len({r['problem'] for r, _ in pairs}),
            **{name: sum(m[name] for _, m in pairs) for name in pairs[0][1]}} if pairs else {'runs': 0}


def sensitivity(pairs):
    # Entire problems remain intact. Summaries are paired within trajectories.
    groups = collections.defaultdict(list)
    for r, m in pairs:
        groups[r['problem']].append(m)
    rng = random.Random(261212)
    keys = ('seen','delivered','lost','gain_1','gain_3')
    points = [[mean(m[name] for m in g) for name in keys] for g in groups.values()]
    n = len(points)
    samples = [[] for _ in keys]
    for _ in range(10000):
        draw = rng.choices(points, k=n)
        for values, col in zip(samples, zip(*draw)):
            values.append(sum(col)/n)
    result = {}
    for key, column, values in zip(keys, zip(*points), samples):
        values.sort()
        result[key] = [round(x, 6) for x in (mean(column), values[249], values[9749])]
    return result


def stress():
    """Enumerate all words of lengths 1..8 over three states of a fresh ID."""
    result = {}
    for k in (1, 3):
        wins = losses = total = 0
        for n in range(1, 9):
            for word in itertools.product(range(3), repeat=n):
                # 0 fails syntax, 1 matches but is incorrect, 2 matches and passes.
                events = [dict(id=i, form='match' if a else 'other') for i, a in enumerate(word)]
                diff = int(any(word[i] == 2 for i in choose(events, k, 'shape'))) - int(2 in word[-k:])
                wins += diff > 0
                losses += diff < 0
                total += 1
        result[k] = dict(total=total, wins=wins, losses=losses, ties=total-wins-losses)
    return result


def analyze(data):
    verify(data)
    pairs = [(r, run_metrics(r)) for r in data['runs']]
    def family(r):
        return data['problems'][r['problem']]['family']
    observed = [(r, m) for r, m in pairs if r['logged']]
    groups = {'all': pairs, 'logged': observed,
              'clean': [(r,m) for r,m in observed if r['status']!='error' and not r['failed_request']],
              'process': [(r,m) for r,m in observed if r['process']],
              'emitted': [(r,m) for r,m in observed if r['events']]}
    for field in ('status', 'model', 'legacy'):
        for value in sorted({r[field] for r,_ in pairs}):
            groups[f'{field}={value}'] = [(r,m) for r,m in observed if r[field] == value]
    families = sorted({family(r) for r, _ in pairs})
    for f in families:
        groups[f] = [(r,m) for r,m in observed if family(r)==f]
    pauses = collections.defaultdict(list)
    for r, m in observed:
        if r['status'] == 'paused':
            pauses[r['stop']].append((r, m))
    return dict(inventory=data['inventory'], builds=len({r['build'] for r,_ in pairs}),
                batches=len({r['batch'] for r,_ in pairs}), legacy=sum(r['legacy'] for r,_ in pairs),
                forms=dict(collections.Counter(e['form'] for r,_ in pairs for e in r['events'])),
                groups={k: summary(v) for k,v in groups.items()},
                instance_macro_and_percentiles=sensitivity(observed),
                leave_family_out={f: summary([(r,m) for r,m in observed if family(r)!=f])['lost']
                                  / sum(family(r)!=f for r,_ in observed) for f in families},
                paused={tag: dict(runs=len(group), hits=sum(m['seen'] for r,m in group),
                                      last_hit=sum(bool(r['events']) and r['events'][-1]['hit'] for r,m in group))
                        for tag, group in pauses.items()},
                stress=stress())


def check_pairs(data, report):
    """Audit the recorded trial census, finite labels and dispatches without a runtime."""
    def key(i, answer):
        return i, json.dumps(answer, sort_keys=True)

    universe = {key(r['problem'], e['answer']): e['hit']
                for r in data['runs'] for e in r['events']
                if e['form'] == 'match' and e['text_present']}
    rows = report['observations']
    if (len(universe) != len(rows) or len(rows) != report['pairs']
            or len({i for i, _ in universe}) != report['instances']):
        raise ValueError('Paired census mismatch')
    totals = {arm: collections.Counter() for arm in ('regenerate', 'retry')}
    for row in rows:
        ident = key(row['problem'], row['answer'])
        if ident not in universe or row['arms'].keys() != totals.keys():
            raise ValueError('Unexpected trial or duplicate')
        passed = universe.pop(ident)
        for arm, calls in row['arms'].items():
            expected = {'AnswerProgram': 1, 'done' if passed else 'paused': 1}
            if passed:
                expected['ReviewSchema'] = 1
            if arm == 'regenerate':
                expected['ScopedTurn'] = 1
            if expected != calls:
                raise ValueError('Unexpected verdict or dispatches')
            totals[arm].update(calls)
    if totals != report['resume']:
        raise ValueError('Paired counts do not match observations')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Compare all results to the frozen report')
    args = parser.parse_args()
    raw = (ROOT/'events.json').read_bytes()
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError('Frozen data digest mismatch')
    data = json.loads(raw)
    check_pairs(data, json.loads((ROOT/'paired.json').read_text()))
    text = json.dumps(analyze(data), sort_keys=True, indent=2) + '\n'
    if args.check:
        if text != (ROOT/'results.json').read_text():
            raise ValueError('Replay differs from frozen report')
        print('Recomputed event checks, paired tables, sensitivity and stress tests match.')
    else:
        print(text, end='')


if __name__ == '__main__':
    main()
