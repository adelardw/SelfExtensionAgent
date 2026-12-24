"""Protect one explicitly shaped draft from eviction. Never determines correctness."""
from __future__ import annotations

import hashlib
import json

from .delivery import explicit_json_fields, validate_delivery_fields


def matches_request(text, fields):
    """Only public, syntactic constraints. Extra keys are allowed."""
    if not fields:
        return False

    def unique(pairs):
        value = dict(pairs)
        if len(value) != len(pairs):
            raise ValueError('duplicate key')
        return value

    def invalid(_):
        raise ValueError('invalid JSON constant')

    try:
        value = json.loads(text, object_pairs_hook=unique, parse_constant=invalid)
        if not isinstance(value, dict) or not fields.keys() <= value.keys():
            return False
        validate_delivery_fields(value, fields)
        return True
    except (ValueError, TypeError, RecursionError, OverflowError):
        return False


def retain(rows, capacity):
    """Keep the latest matching entry and fill other slots by recency, in order."""
    if capacity < 1:
        raise ValueError('positive capacity required')
    tail = rows[-capacity:]
    if len(rows) > capacity and not any(r.get('shape_match') for r in tail):
        for row in reversed(rows[:-capacity]):
            if row.get('shape_match'):
                return [row, *tail[1:]]
    return tail


def shape_hint(task, summary):
    if len(task) > 32000 or 'json' not in task.lower():
        return False
    return matches_request(summary, explicit_json_fields(task))


def append_draft(index, row, capacity=8):
    """Preserve the exact FIFO suffix, including its duplicate suppression.

    A single older pointer may precede the FIFO. It never suppresses admission.
    Rows are already scoped to one actor, revision and steering version.
    """
    if capacity < 1:
        raise ValueError('positive capacity required')
    queue = index[-capacity:]
    if any(entry['sha256'] == row['sha256'] and
           entry['checks_at_attempt'] == row['checks_at_attempt'] for entry in queue):
        return index
    extended = [*index, row]
    queue = extended[-capacity:]
    if not any(item.get('shape_match') for item in queue):
        for item in reversed(extended[:-capacity]):
            if item.get('shape_match'):
                return [item, *queue]
    return queue


def review_ticket(ctx, seq, controller, contract, version):
    """Bind the interrupted candidate to a cached, unchanged answer-only contract."""
    if not seq or not controller or not contract or version != controller.control.version():
        return None
    critic = controller.critic
    ws = ctx.archive.ws
    if (controller.control.pending or controller.control.pause or controller.control.is_cancelled('main')
            or not all(critic.config.get(k) for k in ('enabled', 'active', 'answer_verification'))
            or contract.response_format != 'json' or not contract.response_keys
            or not set(contract.domains) <= {'mathematics', 'algorithms'} or not contract.domains
            or any(r.validation != 'model_evidence' for r in contract.requirements)
            or ws.revision or ws.changed or ws.checks or 'probe' not in ws.verifier_tools
            or ws.attention.pending() or controller.branches.pending()
            or any(p.name != '.sea' for p in ws.root.iterdir())):
        return None
    record = next((r for r in ctx.drafts if r['context_id'] == seq and r['shape_match']
                   and r['revision'] == 0 and r['steering_version'] == version), None)
    scope = critic.contract_scopes.get(('main', version))
    if not record or not scope or record['checks_at_attempt']:
        return None
    try:
        from .answer_verification import machine_fields
        text = ctx.archive.load(seq)['state']['unverified_draft']
        if hashlib.sha256(text.encode()).hexdigest() != record['sha256']:
            return None
        value = json.loads(text)
        if (not isinstance(value, dict) or set(value) != set(contract.response_keys)
                or not machine_fields(value, contract.response_keys)):
            return None
    except (ValueError, KeyError, TypeError, OSError, AttributeError, RecursionError, OverflowError):
        return None
    from .obligations import digest
    return {'context_id': seq, 'sha256': record['sha256'], 'scope': scope,
            'contract': digest(contract.model_dump())}


def pending_answer(ticket, ctx, controller, contract, version, schema):
    """Return only a fresh finish proposal. Neither a tool nor a prior verdict can be restored."""
    if not isinstance(ticket, dict) or type(ticket.get('context_id')) is not int:
        return None
    try:
        seq = ticket['context_id']
        if review_ticket(ctx, seq, controller, contract, version) != ticket:
            return None
        state = ctx.archive.load(seq)['state']
        text = state['unverified_draft']
        if hashlib.sha256(text.encode()).hexdigest() != ticket['sha256']:
            return None
        return schema.model_validate({'action': 'finish', 'summary': text})
    except (ValueError, KeyError, TypeError, OSError, AttributeError, RecursionError, OverflowError):
        return None


def fresh_binding(ws, before_review, summary):
    """Reject missing, stale or unrelated checks even if the reviewer votes yes."""
    if ws.changed or ws.revision or any(p.name != '.sea' for p in ws.root.iterdir()):
        return False
    from .answer_verification import machine_fields
    fields = machine_fields(json.loads(summary), ())
    sha = hashlib.sha256(summary.encode()).hexdigest()
    probes = ws.obligations().packet()['verification']['observations']
    return any(p.get('tool') == 'answer' and p.get('ok') is True and not p.get('stale')
               and p.get('answer_binding') == sha and fields and fields <= set(p.get('checked_fields', ()))
               and str(p.get('id')).isascii() and str(p.get('id')).isdigit()
               and before_review < int(p['id']) <= ws.next_id
               for p in probes)
