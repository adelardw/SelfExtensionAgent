"""Offline byte comparison of saved actor calls. Never sends or prints prompt bodies."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.coding.packing import pack, size


def validate_reports(state, out):
    """Only redundant report text may disappear. Preserve identities and statuses."""
    for key in ('shared_context','cooperation','subtasks'):
        if key not in state or state[key] == out[key]:
            continue
        import copy
        before, after = copy.deepcopy(state[key]), copy.deepcopy(out[key])
        if key == 'cooperation':
            inline = {x['id'] for x in state.get('shared_context', [])}
            before['recent_findings'] = [x for x in before.get('recent_findings', []) if x['id'] not in inline]
        fields = {'cooperation': [('recent_findings','text'),('peers','summary')],
                  'subtasks': [('items','summary')], 'shared_context': [(None,'text')]}
        for field, text in fields[key]:
            rows = before.get(field, []) if field else before
            packed = after.get(field, []) if field else after
            for old, new in zip(rows, packed, strict=True):
                if text in old and text not in new:
                    old.pop(text)
                    if new.get('archived') is True:
                        new.pop('archived')
        if before != after:
            raise ValueError(f'Protected report metadata changed: {key}')


def replay(root, target):
    counts = Counter()
    for path in sorted(root.glob('product*/calls/*/request.json')):
        counts['requests'] += 1
        data = json.loads(path.read_text())
        try:
            state = json.loads(data['messages'][-1]['content'])
        except (ValueError, KeyError, TypeError, IndexError):
            counts['not_actor'] += 1
            continue
        if not isinstance(state, dict) or not {'task','phase','remaining_turns'} <= state.keys():
            counts['not_actor'] += 1
            continue
        if 'continuation' in state:
            counts['already_compacted'] += 1
            continue
        out = pack(state, counts['requests'], target)
        validate_reports(state, out)
        results = state.get('completed_results', [])
        for i, (before, after) in enumerate(zip(results, out.get('completed_results', []), strict=True)):
            if before == after:
                continue
            expected = {key: value for key, value in before.items() if key not in ('output','args')}
            if (i == len(results)-1 or not before.get('evidence_id') or 'output' not in before
                    or after != dict(expected, archived=True)):
                raise ValueError('Computation identity or latest result changed')
            counts['archived_results'] += 1
        for key in state.keys() - {'recent','evidence','inspected_content','working_memory',
                                   'cooperation','subtasks','shared_context','completed_results'}:
            if out[key] != state[key]:
                raise ValueError(f'Protected field changed: {key}')
        for base, new, key in [(state, out, 'recent'),(state, out, 'evidence'),
                             (state.get('working_memory',{}),out.get('working_memory',{}),'observations')]:
            records = base.get(key, [])
            for idx, (before, after) in enumerate(zip(records, new.get(key, []), strict=True)):
                if before == after:
                    continue
                if (idx == len(records)-1 or before.get('ok') is not True or not before.get('evidence_id')
                        or dict(after, output=before.get('output')) != before):
                    raise ValueError('Observation identity, latest response or failure changed')
        counts['comparable'] += 1
        counts['smaller'] += size(out) < size(state)
        counts['before'] += size(state)
        counts['after'] += size(out)
    if not counts['comparable']:
        raise ValueError('No comparable product*/calls/*/request.json packets')
    return dict(counts, unit='UTF-8 bytes of compact JSON state', target=target,
                reduction_percent=round(100*(1-counts['after']/counts['before']),2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--target',type=int,default=8000)
    args = parser.parse_args()
    print(json.dumps(replay(args.root, args.target), indent=2))
