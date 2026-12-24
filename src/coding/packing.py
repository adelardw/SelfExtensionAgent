"""Pure, deterministic actor-state packing. Inputs are already deduplicated."""
from __future__ import annotations

import copy
import json


def size(value):
    return len(json.dumps(value, ensure_ascii=False, separators=(',', ':')).encode())


def pack_team(packet, target):
    """The full frame is archived. Retain the best copy of each report on the wire."""
    from .coordination import terms
    data = copy.deepcopy(packet)
    memory = data.get('working_memory', {})
    peers = data.get('cooperation', {})
    ledger = data.get('subtasks', {}).get('items', [])
    details = {}
    for row in data.get('recent', []) + memory.get('observations', []):
        for item in row.get('children', []) + row.get('cognitive_branches', []):
            if item.get('id') and item.get('summary'):
                details[item['id']] = item['summary']
    for item in ledger:
        if item.get('summary') and details.get(item['id'], '').startswith(item['summary']):
            item.pop('summary')
    topic = terms(data.get('task',''))
    shared = data.get('shared_context', [])
    if peers:
        known = {item['id'] for item in ledger}
        for peer in peers.get('peers', []):
            if (peer['id'] in known or not peer.get('summary')
                    or peer.get('summary') == memory.get('handoff', {}).get('parent_summary')):
                peer.pop('summary', None)
        inline = {item['id'] for item in shared}
        peers['recent_findings'] = [item for item in peers.get('recent_findings', [])
                                    if item['id'] not in inline]
    # Keep evidence identities even on a tight window. The owner can recover
    # full text by context_id, or inspect live evidence and sources directly.
    excess = size(data) - target
    if excess > 0:
        candidates = []
        for item in shared + peers.get('recent_findings', []):
            if item.get('text') and item.get('evidence'):
                candidates.append((item,'text'))
        for peer in peers.get('peers', []):
            if peer.get('summary'):
                candidates.append((peer,'summary'))
        def relevance(pair):
            item,key = pair
            return len(topic & terms(item.get('task',item.get('trigger',''))+' '+item[key]))
        for item,key in sorted(candidates,key=relevance):
            if excess <= 0:
                break
            if size(item[key]) <= 160:
                continue
            before = size(item)
            item.pop(key)
            item['archived'] = True
            excess -= before - size(item)
    return data


def pack(packet, context_id, target=8000):
    """Keep instructions, failures and the last observation intact even above target.

    Hide redundant reports, older successful outputs and cached files. Never
    leave a read pointing at an evicted source. The caller archives the input first.
    """
    prefix = ('task', 'human_steering', 'domains', 'plan', 'checks')
    data = {k: packet[k] for k in prefix if k in packet}
    data.update(packet)
    team = data.get('cooperation') or data.get('subtasks',{}).get('items') or data.get('shared_context')
    if team:
        data = pack_team(data, target)
    metadata = {'policy': 'adaptive', 'context_id': context_id, **packet.get('continuation', {})}
    if size(data) <= target:
        return {**data, 'continuation': metadata}
    if not team:
        data = copy.deepcopy(data)
    memory = data.get('working_memory', {})
    rows = (data.get('recent', []), data.get('evidence', []), memory.get('observations', []))
    saved = {**metadata, 'archived_source_paths': list(metadata.get('archived_source_paths', []))}
    data['continuation'] = saved
    # Long tasks and operator updates have priority over the soft byte target.
    remaining = size(data) - target
    for records in rows:
        for record in records[:-1]:
            if remaining <= 0:
                break
            output = record.get('output')
            if (record.get('ok') is True and record.get('evidence_id')
                    and isinstance(output, str) and size(output) > 160):
                record['output'] = '[archived output, use evidence id]'
                saved['masked_outputs'] = saved.get('masked_outputs', 0) + 1
                remaining -= size(output) - size(record['output'])
    # Old computations can otherwise occupy the entire local context even
    # after recent tool results have been masked. The full entries are in the
    # actor's archive. Leave the newest result, failed checks and live work intact.
    inline_refs = {r.get('evidence_id') for records in rows for r in records
                   if r.get('output', '') == 'Result is included in completed_results; evidence id is retained.'}
    for row in data.get('completed_results', [])[:-1]:
        if remaining <= 0:
            break
        if row.get('evidence_id') and row['evidence_id'] not in inline_refs and 'output' in row and size(row) > 160:
            before = size(row)
            row.pop('output')
            row.pop('args', None)
            row['archived'] = True
            remaining -= before - size(row)
    protected = set()
    for records in rows:
        for row in records:
            text = row.get('output', '')
            if isinstance(text, str) and text.startswith('Source already included in inspected_content['):
                protected.add(text.split('[', 1)[1].rsplit('];', 1)[0])
        if records:
            path = (records[-1].get('args') or {}).get('path')
            if isinstance(path, str):
                protected.add(path)
    failure = data.get('active_failure') or {}
    path = failure.get('args', {}).get('path')
    if isinstance(path, str):
        protected.add(path)
    focus = json.dumps([failure, data.get('followthrough'), data.get('notes')], ensure_ascii=False)
    for container in (data, memory):
        sources = container.get('inspected_content', {})
        # Keep the most recent source while editing. Verify can dispense with
        # cached sources after a successful check, unless a live read needs one.
        if sources and not (data.get('phase') == 'verify' and data.get('verified')):
            protected.add(next(reversed(sources)))
        for path in sorted(sources, key=lambda p: p in focus):
            if remaining <= 0:
                break
            if path in protected:
                continue
            remaining -= size(sources.pop(path))
            saved['archived_source_paths'].append(path)
    return data if size(data) < size(packet) else {**packet, 'continuation': metadata}
