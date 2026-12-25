"""Cross-subtree discovery and bounded subscriptions to public, evidence-linked reports."""
from __future__ import annotations

from collections import Counter
import hashlib
from pathlib import Path

from .context import memory_items
from .coordination import files, terms

ACTIONS = ('swarm', 'find', 'open', 'follow', 'unfollow', 'locate', 'release', 'drop_tool', 'archive', 'forget', 'bridge', 'reparent')
PAGE = 6
MAX_FOLLOWS = 3


def anomaly(actions):
    if len(actions) >= 2 and not any(a['ok'] for a in actions[-2:]):
        return 'two_failures'
    if len(actions) >= 3 and len({(a['tool'], a.get('signature') or a['evidence'])
                                  for a in actions[-3:]}) == 1:
        return 'repeated_action'
    return ''


def visible(nodes, root='main'):
    """The root of a view must itself be reachable through public ancestors."""
    public = {}
    for n in sorted(nodes.values(), key=lambda n: n.depth):
        if n.context == 'isolated' or (n.id != 'main' and n.parent not in public):
            continue
        if n.id == root or (n.parent in public and public[n.parent]):
            public[n.id] = True
        else:
            public[n.id] = False
    return {key: nodes[key] for key, included in public.items() if included}


def watch(o, nodes):
    """No LLM, file reads, transcripts, tool arguments or per-action text."""
    alerts = {}
    for n in nodes.values():
        actions = o.supervisor.agents.get(n.id, {}).get('actions', [])
        signal = anomaly(actions)
        if signal and n.status not in {'done', 'partial', 'error', 'interrupted', 'released'}:
            alerts[n.id] = signal
    return alerts


def rollup(o, nodes):
    return {'size': len(nodes), 'states': dict(Counter(n.status for n in nodes.values())),
            'actor_tokens': sum(n.tokens for n in nodes.values()), 'alerts': watch(o, nodes)}


def locate(ws, args):
    """Bounded lexical source search. Match rare words first and retain exact coordinates."""
    actor = getattr(ws, 'context_owner', None)
    if actor is None and getattr(ws, 'orchestrator', None):
        actor = ws.orchestrator.scheduler.nodes.get(ws.owner_id)
    if (not actor or not {'read', 'search', 'context'} <= actor.tools or
            not hasattr(ws, 'files') or not hasattr(ws, 'path')):
        raise ValueError('Source search requires read, search and context')
    query = terms(str(args.get('query', ''))[:400])
    if not query:
        raise ValueError('Specify project terms in query')
    prefix = args.get('path', '.')
    if not isinstance(prefix, str) or Path(prefix).is_absolute():
        raise ValueError('Use a project-relative path')
    root = ws.path(prefix)
    offset = args.get('after', 0)
    if type(offset) is not int or offset < 0:
        raise ValueError('Expected nonnegative integer after')
    counts, matches = Counter(), []
    left, inspected, partial = 2_000_000, 0, False
    for i, rel in enumerate(ws.files()):
        if i >= 15000:
            partial = True
            break
        if i < offset:
            continue
        path = ws.path(rel)
        if not path.is_relative_to(root):
            continue
        if inspected >= 512 or left <= 0 or len(matches) >= 5000:
            return page(matches, counts, inspected, i, True)
        inspected += 1
        try:
            if not path.is_file() or path.stat().st_size > 200_000:
                partial = True
                continue
            with path.open('rb') as f:
                buf = f.read(200_001)
            if len(buf) > left and left < 200_000:
                return page(matches, counts, inspected - 1, i, True)
            left -= len(buf)
            if b'\x00' in buf or len(buf) > 200_000:
                partial = True
                continue
            for line, text in enumerate(buf.decode('utf-8').splitlines(), 1):
                hit = terms(text) & query
                if hit:
                    counts.update(hit)
                    matches.append((rel, line, text[:240], hit))
                    if len(matches) >= 5000:
                        partial = True
                        break
        except (OSError, UnicodeError, ValueError):
            partial = True
    return page(matches, counts, inspected, None, partial or not ws.inventory_complete)


def page(matches, counts, inspected, after, partial):
    import heapq
    def key(row):
        return (-sum(1 / counts[t] for t in sorted(row[3])), row[0], row[1])
    hits = [{'path': rel, 'start': line, 'end': line, 'preview': text}
            for rel, line, text, _ in heapq.nsmallest(PAGE, matches, key=key)]
    return {'hits': hits, 'inspected': inspected, 'next': after,
            'partial': partial or len(matches) > PAGE,
            'scope': 'Ranked previews only. Read adjacent lines and confirm constraints before sharing.'}


def share_lines(ws, args):
    """Publish one intact, bounded span. The model supplies coordinates only."""
    o = getattr(ws, 'orchestrator', None)
    if not o or ws.owner_id not in visible(o.scheduler.nodes):
        raise ValueError('Public actor required')
    if not {'read', 'share'} <= o.scheduler.nodes[ws.owner_id].tools:
        raise ValueError('Line sharing requires read and share')
    path = args.get('path')
    start, end = args.get('start'), args.get('end')
    if not isinstance(path, str) or not path or Path(path).is_absolute() or '..' in Path(path).parts or len(path) > 400:
        raise ValueError('Expected a project-relative path')
    if type(start) is not int or type(end) is not int or not 1 <= start <= end < start + 40:
        raise ValueError('Specify start and end for at most 40 lines')
    source = ws.path(path)
    if not source.is_file() or source.stat().st_size > 2_000_000:
        raise ValueError('Expected a small project source')
    data = source.read_bytes()
    lines = data.decode('utf-8').splitlines()
    text = '\n'.join(lines[start-1:end])
    if end > len(lines) or len(text) > 1400 or not text.strip():
        raise ValueError('Choose an existing, nonempty span of at most 1400 characters')
    span = {'path': path, 'start': start, 'end': end, 'sha256': hashlib.sha256(data).hexdigest()}
    eid = o.ws.record({'ok': True, 'output': text, 'source_span': span})
    return ws.board.publish(text, [eid], [path], str(args.get('trigger', '')), 'source',
                            workspace=ws, span=span)


def dependencies(packet, ws):
    """Freeze public report dependencies before generation, even if the board rolls over."""
    ids = {x['id'] for x in packet.get('cooperation', {}).get('recent_findings', [])}
    return [*packet.get('shared_context', []), *(r for r in ws.board.items if r.get('id') in ids)]


def concepts(item):
    return terms(item.get('trigger', '') + ' ' + item['text'] + ' ' + ' '.join(item['files']))


def ranked(candidates, topic):
    """Shapley values for query-term coverage, recomputed on uncovered terms.

    A term's unit payoff is shared equally by all remaining reports covering it.
    Only rank eligible items. A hit is a retrieval signal, never proof.
    """
    pool = [(item, topic & concepts(item), priority) for item, priority in candidates]
    while pool:
        counts = Counter(word for _, hits, _ in pool for word in hits)

        def score(row):
            _, hits, priority = row
            return priority, sum(1 / counts[t] for t in sorted(hits))

        best = max(range(len(pool)), key=lambda i: score(pool[i]))
        item, hits, _ = pool.pop(best)
        yield item
        for _, rest, _ in pool:
            rest.difference_update(hits)


def short(item):
    row = {'id': item['id'], 'author': item['author'], 'text': item['text'][:240],
           'evidence': item['evidence'][:3]}
    if item.get('span'):
        row['span'] = {k: item['span'][k] for k in ('path', 'start', 'end')}
        if len(item['text']) > 240:
            row.pop('text')
            row['archived'] = True
    return row


def exchange(o, node, ws, peers):
    """Pull at the next turn. Keep a fixed two-report envelope across the whole tree."""
    nodes = visible(o.scheduler.nodes)
    if node.id not in nodes:
        return {}
    related = {n.id for n in peers}
    following = set()
    for root in node.following:
        following.update(visible(nodes, root))
    sources = set(node.memory.files) | files(node.task)
    topic = terms(node.task)
    automatic = getattr(getattr(o, 'harness', None), 'config', {}).get('swarm_exchange') == 'auto'
    controller = getattr(o, 'obligation_control', None)
    related_paths = set()
    if (automatic and controller and 'read' in node.tools and ws.board.items
            and o.control.execution == 'auto' and not o.control.pending
            and not o.control.version(node.id) and not node.override):
        related_paths = controller.linked(sources, ws)
    candidates = []
    for item in reversed(ws.board.items):  # refreshed by navigator.select
        author = item.get('author')
        if author == node.id or author not in nodes:
            continue
        same_file = bool(sources.intersection(item['files']))
        linked = bool(related_paths.intersection(item['files']))
        hits = topic & concepts(item)
        if author not in following and not linked:
            if author not in related and not same_file and len({w for w in hits if len(w) >= 4}) < 2:
                continue
            if node.context == 'auto' and sources and item['files'] and not same_file and not hits:
                continue
        priority = (int(author in following), int(same_file), int(linked), int(bool(item.get('span'))))
        if ws.board.valid(item, ws):
            candidates.append((item, priority))
    findings = []
    used = set()
    for item in ranked(candidates, topic):
        if automatic:
            # One independent source per observation. Avoid stale or unrelated
            # material even from siblings, unless the actor explicitly subscribed.
            if (item['author'] not in following and not (sources | related_paths).intersection(item['files'])
                    and not {t for t in topic & concepts(item) if len(t) >= 4}):
                continue
            signature = (tuple(item['files']), item['text'][:240])
            if signature in used:
                continue
            used.add(signature)
        findings.append(short(item))
        if related_paths.intersection(item['files']):
            controller.transfer(item, node.id)
        if len(findings) == 2:
            break
    authors = {r['author'] for r in findings}
    peers = peers + [n for n in nodes.values() if n.id in authors - related]
    peers.sort(key=lambda n: (n.id in authors, n.id in following, len(topic & terms(n.task))), reverse=True)
    view = {'recent_findings': findings, 'peers': [], 'omitted_peers': max(0, len(peers) - PAGE),
            'scope': 'Advisory only. Inspect evidence and verify. Do not poll or duplicate work.'}
    if node.following:
        view['following'] = list(node.following)
    if o.config.get('observer', False):
        alerts = watch(o, visible(nodes, node.id))
        if alerts:
            view['alerts'] = alerts
            view['next_step'] = 'Find prior evidence, change strategy or return the blocker to the parent.'
    for n in peers[:PAGE]:
        check = n.memory.validate(ws) if n.status == 'done' else None
        current = check and check['evidence_present'] and not check['stale_files']
        view['peers'].append({'id': n.id, 'parent': n.parent, 'mode': n.mode, 'status': n.status,
                              'generation': n.generation, 'task': n.task[:120],
                              'summary': n.memory.summary[:240] if current else ''})
    return view


def inspect_swarm(ws, args):
    o = getattr(ws, 'orchestrator', None)
    if o is None:
        raise ValueError('Swarm discovery requires orchestration')
    nodes = o.scheduler.nodes
    node = nodes[ws.owner_id]
    action = args['action']
    root = args.get('root', 'main')
    group = visible(nodes, root)
    if node.id not in visible(nodes) or not group or 'context' not in node.tools:
        raise ValueError('Unavailable swarm view')
    after = args.get('after', 0)
    if type(after) is not int or after < 0:
        raise ValueError('Expected nonnegative integer after')
    if action in ('reparent','bridge'):
        from .topology import bridge, reparent
        if action == 'reparent':
            return reparent(o, node, args)
        return bridge(o, node, ws, group, args)
    if action in ('archive','forget'):
        from .worker_archive import shrink
        return shrink(o,node,args.get('id'),action)
    if action == 'release':
        from .retained import release
        return release(o, node, args.get('id'))
    if action in ('follow', 'unfollow'):
        if 'root' not in args or root == node.id:
            raise ValueError('Specify another public branch id in root')
        updated = [mid for mid in node.following if mid != root]
        if action == 'follow':
            if len(updated) >= MAX_FOLLOWS:
                raise ValueError('Unfollow a branch before adding another subscription')
            updated.append(root)
        node.following = updated
        o.scheduler.persist()
        return {'following': updated, 'delivery': 'public findings on next turn, no wait'}
    if action == 'swarm':
        page = list(group.values())[after:after + PAGE]
        actors = []
        for n in page:
            actions = o.supervisor.agents.get(n.id, {}).get('actions', [])
            row = {'id': n.id, 'parent': n.parent, 'mode': n.mode, 'status': n.status,
                   'task': n.task[:120], 'pending_returns': len(n.inbox)}
            if actions:
                row['last'] = {k: actions[-1][k] for k in ('tool', 'ok')}
            actors.append(row)
        extra = {'version':o.scheduler.topology_version} if o.config.get('swarm_topology') else {}
        return {**rollup(o, group), **extra, 'actors': actors, 'following': list(node.following),
                'next': after + PAGE if after + PAGE < len(group) else None}
    reports = [r for r in reversed(memory_items(ws.board.path)) if r.get('author') in group]
    scope = 'Untrusted public observations. Digest checks do not verify claims.'
    if action == 'open':
        item = next((r for r in reports if r['id'] == args.get('id')), None)
        if not item or not ws.board.valid(item, ws):
            raise ValueError('Unknown or stale report')
        row = short(item)
        row.pop('archived', None)
        return {**row, 'text': item['text'], 'evidence': item['evidence'],
                'files': list(item['files'])[:8], 'scope': scope}
    topic = terms(str(args.get('query', ''))[:400])
    if not topic:
        raise ValueError('Specify search terms in query')
    matches = [(r, ()) for r in reports if topic & concepts(r) and ws.board.valid(r, ws)]
    rows = list(ranked(matches, topic))
    return {'findings': [short(r) for r in rows[after:after + PAGE]], 'scope': scope,
            'next': after + PAGE if after + PAGE < len(rows) else None}
