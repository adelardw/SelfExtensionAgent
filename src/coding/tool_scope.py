"""Progressive tool disclosure: state-dependent menus within existing authority."""
from __future__ import annotations

GROUPS={
    'compute':{'math','experiment','make_tool','use_tool'},
    'files':{'tree','read','search','grep','diff','status','security_audit','inspect_artifact'},
    'develop':{'write','edit','run','check','register_check'},
    'coordinate':{'patch','accept','reject','resume_agent','share'},
    'memory':{'claim','learn','project_note','share'},
    'research':{'web','fetch'},
}
CORE={'context','evidence','think','ask_user'}


def build_targets(ws, task):
    """Only explicit creation of a complete set of new modules can auto-deliver."""
    import re
    from .coordination import files
    from src.security.sensitive import SecurityViolation

    first = task.strip().splitlines()[0] if task.strip() else ''
    match = re.match(r'(?i)^(?:create|создай|создать)\s+(.+?\.py)(?:\.(?:\s|$)|$)', first)
    if not match or len(first) > 6000:
        return ()
    names = re.split(r'\s*(?:,\s*(?:(?:and|и)\s+)?|\s+(?:and|и)\s+)', match[1], flags=re.I)
    if (not 2 <= len(names) <= 8 or len(set(names)) != len(names)
            or set(names) != {p for p in files(task) if p.endswith('.py')}):
        return ()
    try:
        if all(re.fullmatch(r'(?:[A-Za-z]\w*/)*[A-Za-z]\w*\.py', p)
               and ws.path(p) == ws.root / p and not ws.path(p).exists() for p in names):
            return tuple(names)
    except SecurityViolation:
        raise
    except (ValueError, OSError):
        pass
    return ()


def build_window(ws, registry, packet, step, available, *, targets=()):
    """Optional bounded build loop. Never add authority. Give the last turns to delivery."""
    def choose(names, instruction):
        return names & (available | {'finish'}), instruction

    if targets:
        if ws.changed - set(targets):
            return set(), ''
        missing = [p for p in targets if p not in ws.changed]
        if missing:
            return choose({'read','write'}, 'Complete missing modules before checking: ' + ', '.join(missing))
    if packet.get('verified'):
        return choose({'finish'}, 'Summarize the checked result and its limits.')
    if ws.changed:
        if len(ws.changed) > 1 and not targets:
            return set(), ''
        if packet.get('failed_checks') and getattr(ws, 'last_check_revision', None) == ws.revision:
            if targets:
                return choose({'read','edit'}, 'Repair the failing module or its dependency. Keep the other interfaces intact.')
            failure = packet.get('active_failure') or {}
            blocked = failure.get('blocked_edit') or {}
            if (failure.get('status') == 'observed_failure' and failure.get('tool') == 'check'
                    and blocked.get('path') in ws.changed and 'edit' in available):
                # Spend at most one spare turn refreshing the exact source.
                menu = {'read', 'edit'} if packet.get('remaining_turns', 0) >= 4 else {'edit'}
                return choose(menu, 'The edit did not match exactly once. Keep the failed check in view. '
                              'Copy a short, unique span including indentation. Read missing lines if needed and permitted.')
            return choose({'edit'}, 'Repair the failing check with an exact replacement in the current source.')
        return choose({'check'}, 'Run the missing required check now.')
    if step < 3 and packet['remaining_turns'] >= 5 and registry and not registry.used:
        if registry.items:
            return choose({'use_tool','write'}, 'Exercise a relevant listed helper with fresh JSON input. '
                          'If none fits, write the module directly.')
        if registry.attempts < 2:
            return choose({'make_tool','write'}, 'For a reusable computation, call make_tool with a SHORT '
                          'JavaScript body returning a value from data and exactly TWO tests. '
                          'Otherwise write the requested file directly.')
    if step == 0 and packet['remaining_turns'] >= 5:
        return choose({'read','search','write'}, 'Inspect one missing fact or write the complete file.')
    return choose({'write'}, 'Write the complete requested file now. No placeholders. Include all requirements.')


def offered_tools(permitted,*,domains,has_files,checks,pending,children,web,learn,focus=()):
    """Return a menu and discoverable groups; never grant a runtime capability."""
    available=set(permitted)
    if not web:available-={'web','fetch'}
    if not learn:available.discard('learn')
    if not checks:available.discard('check')
    if not pending:available-={'patch','accept','reject'}
    if not children:available.discard('resume_agent')
    if 'all' in focus:chosen=set(available)
    else:
        groups={'compute'}
        if 'software' in domains:groups|={'files','develop','coordinate'}
        elif has_files:groups.add('files')
        if 'research' in domains:groups.add('research')
        if pending or children:groups.add('coordinate')
        groups|=set(focus)&set(GROUPS)
        chosen=CORE|set().union(*(GROUPS[g] for g in groups))
        chosen&=available
    hidden={group:sorted(names&available-chosen) for group,names in GROUPS.items() if names&available-chosen}
    return chosen,hidden


def scope_packet(ws,node,domains,config,packet):
    if not config.get('adaptive_tools',False):return set(node.tools)
    version=getattr(getattr(ws,'orchestrator',None),'control',None)
    current=version.version(node.id) if version else 0
    focus=getattr(ws,'tool_focus',()) if getattr(ws,'tool_focus_version',current)==current else ()
    tools,hidden=offered_tools(node.tools,domains=domains,
        has_files=bool(packet.get('workspace',{}).get('paths')),
        checks=ws.checks,pending=packet.get('pending_proposals'),
        children=packet.get('subtasks',{}).get('items'),web=ws.allow_web,
        learn=config.get('learn',True),focus=focus)
    if config.get('swarm_policy') == 'space' and not focus and not node.override:
        from .swarm_space import menu
        menu(packet, tools, hidden, GROUPS)
    packet['tool_discovery']={'hidden_groups':hidden,
        'usage':'context {tools:[group]} reveals permitted tools. Use ["all"] for all, [] to reset.'} if hidden else {}
    if 'software' not in domains and not packet.get('workspace',{}).get('paths'):
        # No task/constraint/evidence is removed. Omit only irrelevant empty-project scaffolding.
        for key in ('workspace','project_guidance_files','verified_workflows'):
            packet.pop(key,None)
        if not packet.get('project_context',{}).get('notes'):packet.pop('project_context',None)
    # compact_packet removes only quotes still present verbatim in transmitted
    # task/steering. Tool discovery must not discard otherwise missing details.
    return tools
