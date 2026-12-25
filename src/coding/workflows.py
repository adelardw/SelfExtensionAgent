"""One task loop. Capabilities are additive hints and never grant authority."""
from __future__ import annotations

import re

_HINTS = (
    (r'\b(?:ml|dl|pytorch|tensorflow|classifier|neural|training|fine-tun\w*)\b|обучен\w*|нейро\w*',
     'Compare to a baseline on held-out data with fixed seeds. Check leakage. Avoid expensive training by default.'),
    (r'\b(?:dataset|pandas|sql|csv|parquet|data science)\b|выборк\w*|датасет\w*',
     'Check schema, missing values, units, sampling, join cardinality and totals.'),
    (r'\b(?:lean[34]?|lakefile|theorem|lemma|proof|axiom)\b|доказа\w*|теорем\w*|\.lean\b',
     'State the exact proposition and assumptions. For Lean run the registered checks and inspect #print axioms '
     'for target theorems. Disclose assumptions and placeholders. A successful build alone is insufficient.'),
    (r'\b(?:algorithm|invariant|complexity)\b|алгоритм\w*|инвариант\w*',
     'Give an invariant, correctness argument and complexity. Differential-test a simple reference.'),
    (r'\b(?:cybersecurity|security|safety|threat|sensitive)\b|безопасн\w*|угроз\w*',
     'Identify trust boundaries and hazards. Test safe failures with local synthetic cases. Protect secrets.'),
)


def guidance(task, paths):
    text = task + '\n' + '\n'.join(paths[:40])
    return ''.join('\n' + hint for pattern, hint in _HINTS if re.search(pattern, text, re.I))


def catalog():
    return ('sea code "задача"  ·  sea code -i\n'
            'Один цикл для анализа, кода, исправлений и проверок. Независимые подзадачи могут выполняться параллельно.\n'
            'В консоли /workflows показывает прогресс, /agents — дерево, /budget — расход.\n'
            'sea code --require-check NAME закрепляет проверку. Для файлов .lean доступен Lean.\n'
            'sea solve --swarm recursive --working-notes подключает адресную память. --router принимает задачи в JSONL.\n'
            '--node-harnesses FILE задаёт харнессы подроев и работников. --adaptive-checks проверяет явный контракт входов.\n'
            '--project-tools session --worker-tools разрешает приватные функции работников на время запуска.\n'
            'sea evolve "цель" проверяет предложение по сжатию контекста в изоляции.')


def select_backend(config, backend=None, model=None, base_url=None):
    """Carry neither cloud credentials nor cloud defaults into local inference."""
    selected = backend or config.get('backend')
    result = dict(config)
    if selected in {'llama_cpp', 'ollama'}:
        from urllib.parse import urlsplit
        same = selected == config.get('backend')
        llama = selected == 'llama_cpp'
        endpoint = base_url or (same and config.get('base_url')) or (
            'http://127.0.0.1:8081/v1' if llama else 'http://127.0.0.1:11434')
        if urlsplit(endpoint).hostname not in {'localhost','127.0.0.1','::1'}:
            raise ValueError('Use a loopback endpoint for local inference')
        result.update(backend=selected, base_url=endpoint, allow_web=False,
                      model=model or (same and config.get('model')) or ('sea-local' if llama else 'qwen3:8b'),
                      navigation={'backend':'lexical'},
                      orchestration=dict(config.get('orchestration', {}), same_model=True, local_slots=1))
    else:
        if selected:
            result['backend'] = selected
        if model:
            result['model'] = model
    return result


def automatic_swarm(config):
    """Interactive defaults only. Leave explicit evaluation and operator overrides intact."""
    options = dict(config)
    orchestration = options.get('orchestration', {})
    if not orchestration.get('enabled') or options.get('swarm_search') in {'off', 'flat'}:
        return options
    if not options.get('swarm_policy') and not orchestration.get('critic', {}).get('enabled'):
        options.update(swarm_policy='recursive', swarm_search='adaptive')
    if options.get('swarm_policy') == 'recursive':
        if not orchestration.get('critic', {}).get('enabled'):
            options.setdefault('interactive_swarm', True)
        options.setdefault('swarm_exchange', 'auto')
        options.setdefault('swarm_recovery', True)
        if options.get('interactive_swarm'):
            options.setdefault('swarm_unified', True)
            options.setdefault('swarm_evolution', True)
            options.setdefault('swarm_coevolution', options['swarm_evolution'])
            options.setdefault('adaptive_checks', True)
            if (options['swarm_coevolution'] and options.get('planning') == 'adaptive'
                    and options.get('action_protocol') == 'tools'
                    and len(options.get('required_checks') or ()) == 1
                    and options.get('swarm_diversity', True) and options.get('swarm_compact_edit', True)
                    and options.get('swarm_recovery') and options.get('repair_body', True)
                    and options.get('reproduce_first', True)):
                options.setdefault('repair_body', True)
                options.setdefault('reproduce_first', True)
            stage_policy(options)
            options.setdefault('swarm_joint', True)
            options.setdefault('project_tools', 'session')
            options.setdefault('result_memory', True)
            policy = dict(orchestration)
            policy.setdefault('channels', True)
            policy.setdefault('potential_workers', True)
            policy.setdefault('worker_tools', options['project_tools'] != 'off')
            options['orchestration'] = policy
    return options


def stage_policy(options):
    """Apply the same session defaults to inferred and explicit stages."""
    if (options.get("swarm_coevolution") and options.get("swarm_steps")
            and len(options.get("required_checks") or ()) > 1
            and options.get("swarm_recovery") and options.get("swarm_control", True)):
        options.setdefault("swarm_continual", "session")
        options.setdefault("swarm_collective", "send")


def continual_defaults(options):
    for flag in ('swarm_evolution', 'swarm_coevolution', 'swarm_edge_lattice',
                 'swarm_recovery', 'adaptive_checks', 'swarm_diversity',
                 'swarm_branch_archive', 'swarm_hypothesis_game', 'swarm_case_witness'):
        options.setdefault(flag, True)
    options.setdefault('swarm_exchange', 'auto')
    if options['swarm_continual'] == 'project':
        options.setdefault('swarm_memory', 'project')
