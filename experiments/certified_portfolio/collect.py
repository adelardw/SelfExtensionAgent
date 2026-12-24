"""Opt-in bounded measurement. No files, tools, API output text or user prompts enter model input."""
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import random
import time

import httpx
from dotenv import dotenv_values
from tasks import generate, prompt, compact, validate, ROLES

MODEL = 'qwen/qwen3.5-9b'
PROVIDER = 'primeintellect/bf16'
URL = 'https://openrouter.ai/api/v1/chat/completions'
MAX_COST = 0.08
BATCH = 4
ROOT = Path(__file__).resolve().parent


def payload(task, role, root):
    text = prompt(task, role, root)
    if len(text.encode()) > 640:
        raise ValueError('Prompt exceeds cap')
    return dict(model=MODEL, messages=[dict(role='user', content=text)], max_tokens=96,
                temperature=0.65, seed=int(hashlib.sha256(
                    (task['name']+'/'+role).encode()).hexdigest()[:7],16),
                reasoning={'enabled': False, 'exclude': True},
                provider={'only':[PROVIDER], 'allow_fallbacks':False,
                          'max_price':{'prompt':0.1,'completion':0.15,'request':0}})


def parse(text):
    try:
        answer = json.loads(text)
    except (ValueError,TypeError,RecursionError):
        return None
    if type(answer) is list and len(answer) <= 16 and all(type(x) is int and -99 <= x <= 99 for x in answer):
        return answer
    return None


def collect_one(client, job):
    task, role, root = job
    body = payload(task, role, root)
    row = dict(name=task['name'], role=role, answer=None, status='unavailable',
               request=hashlib.sha256(compact(body).encode()).hexdigest())
    start = time.monotonic()
    try:
        res = client.post(URL, json=body)
        row['status'] = str(res.status_code)
        if res.status_code == 200:
            d = res.json()
            usage = d['usage']
            if d['model'] != MODEL or d['provider'].lower().replace(' ','') != 'primeintellect':
                raise ValueError('Model or provider mismatch')
            answer = parse(d['choices'][0]['message']['content'])
            row.update(answer=answer, status='ok', prompt=usage['prompt_tokens'],
                       output=usage['completion_tokens'], cost=usage['cost'],
                       cached=(usage.get('prompt_tokens_details') or {}).get('cached_tokens',0),
                       truncated=d['choices'][0]['finish_reason']=='length')
    except httpx.HTTPError:
        row['status'] = 'transport'
    row['ms'] = round((time.monotonic()-start)*1000)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['pilot','dev','test'])
    parser.add_argument('--live', action='store_true', required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    key = os.getenv('OPEN_ROUTER_API_KEY') or dotenv_values('.env').get('OPEN_ROUTER_API_KEY')
    if not key:
        raise SystemExit('Missing OpenRouter key')
    if args.stage == 'pilot':
        tasks = [dict(name='pilot', family='subset',spec=dict(weights=[2,3,7,8],count=2,target=9))]
        roles = ('root',)
    else:
        tasks = [t for t in generate() if t['split'] == args.stage]
        roles = ROLES
    rnd = random.Random(261213)
    rnd.shuffle(tasks)
    rows, roots = [], {}
    with args.out.open('x') as out, httpx.Client(timeout=24, trust_env=False, headers={
            'Authorization':'Bearer '+key}) as client, concurrent.futures.ThreadPoolExecutor(BATCH) as pool:
        for phase in ('root','branches'):
            jobs = []
            for t in tasks:
                for r in roles:
                    if (r=='root') != (phase=='root'):
                        continue
                    a = roots.get(t['name'])
                    if r == 'repair' and validate(t, a) == 'pass':
                        continue
                    jobs.append((t,r,a))
            rnd.shuffle(jobs)
            for i in range(0,len(jobs),BATCH):
                batch = jobs[i:i+BATCH]
                if sum(x.get('cost',.00012) for x in rows) + .00012*len(batch) > MAX_COST:
                    raise SystemExit('Spend stop')
                for row in pool.map(lambda job: collect_one(client,job), batch):
                    rows.append(row)
                    if row['role']=='root':
                        roots[row['name']]=row['answer']
                    out.write(compact(row)+'\n')
                    out.flush()
                if len(rows)%24==0 or i+BATCH>=len(jobs):
                    print(phase, len(rows), 'failed',sum(r['status']!='ok' for r in rows),
                          'USD', round(sum(r.get('cost',0) for r in rows),6), flush=True)
                if any(r['status'] in {'400','401','402','403','404'} for r in rows) or sum(
                        r['status']!='ok' for r in rows) >= 5:
                    raise SystemExit('Provider stop '+str([r['status'] for r in rows if r['status']!='ok']))
    if args.stage=='pilot':
        print(rows[0])


if __name__ == '__main__':
    main()
