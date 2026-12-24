"""Private, read-only ingestion. Only emit a closed vocabulary and finite task values."""
from pathlib import Path
import argparse
import collections
import json
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.coding.draft_index import shape_hint
from src.eval.quality_cases import cases, check_answer
from src.eval.quality_transfer_cases import transfer_cases, check_transfer_answer

MODELS = {'google/gemini-3.1-flash-lite': 'Flash-Lite', 'cohere/north-mini-code:free': 'North',
          'qwen/qwen3.5-9b': 'Qwen9B', 'liquid/lfm-2.5-2.6b:free': 'LFM', 'google/gemma-4-26b-a4b-it:free': 'Gemma'}
KEYS = {'conditional_urn': ('value',), 'markov_hitting': ('value',),
        'network_reliability': ('probability',), 'bipartite_cover': ('size', 'vertices'),
        'negative_dag': ('distance', 'count', 'path'), 'constrained_assignment': ('cost', 'count', 'assignment')}
SCENARIO = 'parameterized_quality_ladder_not_public_benchmark'


def require(ok):
    if not ok:
        raise ValueError('Archive outside the supported protocol')


def inputs(case):
    if case.name == 'conditional_urn':
        return list(map(int, re.findall(r'\d+', case.task)[:3]))
    if case.name == 'markov_hitting':
        return json.loads(case.task.split('states): ')[1].split('. State')[0])
    return json.loads(json.dumps(case.data, default=str))


def grade(case, text):
    fn = check_transfer_answer if case.name in ('network_reliability', 'constrained_assignment') else check_answer
    try:
        return bool(fn(case, text))
    except (ValueError, KeyError, TypeError, IndexError, AttributeError, ZeroDivisionError):
        return False


def project(case, request, text):
    ok = grade(case, text)
    match = shape_hint(request, text)
    if not match:
        # Fail closed if shape ceases to be necessary for this set of labels.
        require(not ok)
        try:
            obj = json.loads(text)
        except ValueError:
            obj = None
        return {'form': 'object' if isinstance(obj, dict) else 'other', 'hit': False}
    obj = json.loads(text)
    answer = {}
    for key in KEYS[case.name]:
        value = obj[key]
        if key in ('value', 'probability'):
            require(isinstance(value, str) and re.fullmatch(r'-?[0-9]{1,14}/[0-9]{1,14}', value))
        elif key in ('vertices', 'path', 'assignment'):
            allowed = (case.data['nodes'] if key == 'vertices' else list(range(6)))
            require(isinstance(value, list) and len(value) <= 12 and
                    all(type(x) is type(allowed[0]) and x in allowed for x in value))
        else:
            require(type(value) is int and abs(value) < 10000)
        answer[key] = value
    prose = (['algorithm','complexity','correctness'] if case.domain == 'algorithms' else
             ['explanation'] if case.name == 'network_reliability' else ['derivation'])
    return {'form': 'match', 'answer': answer, 'text_present': all(
        isinstance(obj[k], str) and bool(obj[k].strip()) for k in prose), 'hit': ok}


def stop_tag(result):
    if result['status'] != 'paused':
        return 'none'
    message = result.get('final_answer', '')
    # Only the historical fixed host prefix. No semantic labelling of prose.
    prefix = 'Изменения сохранены; проверка соответствия задаче не завершена: '
    for start, tag in [
            (prefix+'Active verification budget', 'active_budget'),
            (prefix+'Context assessment budget', 'assessment_budget'),
            (prefix+'Context assessment unavailable', 'assessment_unavailable'),
            ('Cloud spend envelope reached', 'spend'),
            ('Достигнут порог токенов', 'tokens'),
            ('Остановлено: модель не вернула допустимые действия.', 'invalid_action')]:
        if message.startswith(start):
            return tag
    return 'other'


def extract(base):
    base = base.resolve(strict=True)
    require(base.name == 'eval' and base.parent.name == 'data')
    grid, rows, builds, seen, batches = [], [], {}, set(), 0
    tally = collections.Counter()
    for path in sorted(base.glob('*.json')):
        require(not path.is_symlink())
        d = json.loads(path.read_text())
        if not isinstance(d, dict) or d.get('scenario') != SCENARIO:
            continue
        tally['reports'] += 1
        require(type(d['seed']) is int and 0 <= d['seed'] < 10**8)
        available = {c.name: c for c in cases(d['seed']) + transfer_cases(d['seed'])}
        if any(r['domain'] != 'software' for r in d['reports']):
            batches += 1
        for r in d['reports']:
            tally['rows'] += 1
            if r['domain'] == 'software':
                tally['software'] += 1
                continue
            c = available[r['case']]
            require(c.domain == r['domain'] and c.name in KEYS)
            # Ignore all paths outside the explicit workspace root.
            user_path = Path(r['workspace'])
            relative = user_path.relative_to('data/eval')
            require('..' not in relative.parts)
            ws = base / relative
            require(ws.resolve() == ws and ws not in seen)
            seen.add(ws)
            logs = list(ws.glob('.sea/coding/*/0.json'))
            require(len(logs) == 1)
            session = logs[0].parent
            require(session.resolve() == session)
            for name in ('0.json', 'state.json', 'steering.jsonl', 'decisions.jsonl'):
                require(not (session/name).is_symlink())
            state = json.loads((session/'state.json').read_text())
            require(state['revision'] == 0 and not state['checks'] and not (session/'steering.jsonl').read_bytes())
            task = json.loads(logs[0].read_text())['task']
            require(task in {c.task, c.task.replace(' (string)', '').replace('list of integers','list of vertices')})
            problem = dict(family=c.name, inputs=inputs(c))
            if problem not in grid:
                grid.append(problem)
            log = session/'decisions.jsonl'
            ids, proposals = {}, []
            if log.exists():
                for raw in log.read_text().splitlines():
                    turn = json.loads(raw)['turn']
                    if turn['action'] == 'finish':
                        text = turn['summary']
                        require(isinstance(text, str) and text.strip())
                        if text not in ids:
                            ids[text] = len(ids)
                        proposals.append({'id': ids[text], **project(c, task, text)})
            require(len(ids) == r['candidate_attempts'])
            require(any(a['hit'] for a in proposals) is r['candidate_correct_any'])
            result = r['result']
            status = result['status']
            require(status in ('done', 'paused', 'error') and type(r['process_passed']) is bool)
            require(grade(c, result.get('final_answer', '')) is r['answer_passed'])
            require(r['passed'] is (status == 'done' and r['answer_passed'] and r['process_passed']))
            code = builds.setdefault(d['harness_id'], len(builds))
            rows.append(dict(problem=grid.index(problem), batch=batches, build=code, model=MODELS[d['model']],
                             legacy=task != c.task, logged=log.exists(), status=status, stop=stop_tag(result),
                             failed_request=bool(result.get('failed_requests')), tokens_seen=bool(result.get('tokens')),
                             process=r['process_passed'], final=r['answer_passed'], events=proposals))
    require(rows and tally['rows'] == len(rows) + tally['software'])
    return dict(schema=1, inventory=dict(tally), problems=grid, runs=rows)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('reports', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    public = extract(args.reports)
    with args.output.open('x') as out:
        json.dump(public, out, sort_keys=True, separators=(',', ':'))
        out.write('\n')
    print(public['inventory'], 'non-software runs', len(public['runs']))
