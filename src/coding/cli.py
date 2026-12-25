"""`sea solve` / `sea code`: one evidence-driven loop for software, mathematics and algorithms."""
from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path


def main(args=None):
    from .workflows import catalog, select_backend
    from .continuation import POLICIES
    parser = argparse.ArgumentParser(allow_abbrev=False, prog="sea solve (alias: sea code)")
    parser.add_argument("task", nargs="?", default="")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--reasoning", choices=["auto", "low", "medium", "high"], default="auto")
    parser.add_argument("--backend", choices=["llama_cpp", "ollama", "openrouter"])
    parser.add_argument("--base-url", help="local llama-server URL, e.g. http://127.0.0.1:8081/v1")
    parser.add_argument("--model", help="OpenRouter model id, llama-server alias or Ollama model name")
    parser.add_argument('--harness-profile',type=Path,help='Reviewed local coalition selected-profile.json for this invocation')
    parser.add_argument('--action-protocol',choices=['json','tools'],help='OpenRouter action transport; both use the same runtime permissions and checks')
    parser.add_argument("--same-model", action="store_true", help="use the selected model for workers, decisions and critique")
    parser.add_argument('--project-tools', choices=['off','session','project'],
                        help='Allow bounded JS functions. Project mode retains used functions after successful checks.')
    parser.add_argument('--check-receipt', action='store_true',
                        help='Return a verified receipt for a checked file or explicitly created module set when possible')
    parser.add_argument('--repair-body', action='store_true',
                        help='Propose a named Python body or Lean proof after reproducing the failure')
    parser.add_argument('--reproduce-first', action='store_true',
                        help='For a named one-file repair with tools and --auto, run the sole required check before the first edit')
    parser.add_argument('--bounded-build', action='store_true',
                        help='Focus a checked build of one file or an explicit set of new Python modules.')
    parser.add_argument('--swarm', choices=['off', 'flat', 'adaptive', 'feedback', 'space', 'utility', 'recursive'],
                        help='recursive delegates checked subgroups. utility ranks progress per token. Add --auto --require-check NAME for checked drafts')
    parser.add_argument('--swarm-routing', choices=['off', 'frozen', 'adaptive'],
                        help='Choose recursive repair actions using verified outcomes for this model')
    parser.add_argument('--swarm-refute', action=argparse.BooleanOptionalAction, default=None,
                        help='Challenge sparse Python examples with blind workers in recursive Swarm')
    parser.add_argument('--swarm-compact', action=argparse.BooleanOptionalAction, default=None,
                        help='Request concise source in checked recursive Python builds')
    parser.add_argument('--swarm-joint', action=argparse.BooleanOptionalAction, default=None,
                        help='Price refutation and repair together with --swarm recursive. Enables recovery and information unless disabled')
    parser.add_argument('--swarm-checked-finish', action='store_true',
                        help='Allow a file-only receipt after an invalid final reply on a checked recursive pytest repair')
    parser.add_argument('--swarm-range-guard', action=argparse.BooleanOptionalAction, default=None,
                        help='Try widening a risky NumPy integer product before the normal repair preview')
    parser.add_argument('--swarm-repair-ledger', action=argparse.BooleanOptionalAction, default=None,
                        help='Track comparable failures and test complementary edits inside adaptive recovery.')
    parser.add_argument('--swarm-failure-feedback', action=argparse.BooleanOptionalAction, default=None,
                        help='Use checked failure evidence in recursive recovery. Enables recovery unless explicitly disabled.')
    parser.add_argument('--swarm-recovery', action=argparse.BooleanOptionalAction, default=None,
                        help='Price repair methods and switch on stalled checks with --swarm recursive')
    parser.add_argument('--swarm-research', choices=['off', 'web', 'mcp', 'auto'],
                        help='Opt into bounded public documentation lookups for recursive repairs')
    parser.add_argument('--swarm-information', action=argparse.BooleanOptionalAction, default=None,
                        help='Choose distinguishing probes and try checked numeric rewrites. Implies stress unless disabled')
    parser.add_argument('--swarm-project-probes', action=argparse.BooleanOptionalAction, default=None,
                        help='Check explicit quantified relations across Python modules with --swarm-information')
    parser.add_argument('--swarm-references', action=argparse.BooleanOptionalAction, default=None,
                        help='Build independent small-input references and check shared errors with --swarm-information')
    parser.add_argument('--swarm-impact', action=argparse.BooleanOptionalAction, default=None,
                        help='Experimental offline pytest tracing and bounded partial repair for recursive Swarm')
    parser.add_argument('--swarm-stress', action=argparse.BooleanOptionalAction, default=None,
                        help='Risk-directed probes and repair for recursive Swarm. Enables cross-checks unless disabled')
    parser.add_argument('--swarm-crosscheck', action=argparse.BooleanOptionalAction, default=None,
                        help='Cross-check eligible recursive drafts with isolated same-model implementations')
    parser.add_argument('--swarm-collective', choices=['adaptive','audit'],
                        help='Price graph changes and randomize optional diagnostic cards. Implies recursive Swarm and session adaptation')
    parser.add_argument('--swarm-continual', choices=['session', 'project'],
                        help='Adapt checked Swarm edits and optional communication. Retain only format counters across tasks in project mode')
    parser.add_argument('--swarm-memory', choices=['off', 'session', 'project'],
                        help='Reuse checked artifact interfaces with --swarm adaptive')
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--auto", action="store_true", help="authorize project edits and commands")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--workflows", action="store_true", help="show agent capabilities without inference")
    parser.add_argument("--critic", action=argparse.BooleanOptionalAction, default=None, help="opt in to semantic review")
    parser.add_argument("--acceptance-file", type=Path,
                        help="Require a separate JSON contract outside the project before accepting Python edits")
    parser.add_argument("--require-check", action="append", help="require an existing named check on final revision, repeatable")
    parser.add_argument("--budget-scope", choices=["run", "session", "project"],
                        help="Share token, cloud spend and configured call limits across resumes or the workspace")
    parser.add_argument("--max-wall-seconds", type=int, help="Session deadline, including time between resumes")
    parser.add_argument("--focused-repair", action="store_true", help="Experimental one-edit proposal after a failed check")
    parser.add_argument("--context-policy", choices=POLICIES)
    parser.add_argument("--context-target-bytes", type=int, help="soft adaptive state target, minimum 1024")
    parser.add_argument("--evolve", action="store_true", help="evaluate an isolated context-packing patch")
    parser.add_argument("--session", default="cli")
    parser.add_argument("--json", action="store_true")
    parser.add_argument('--interactive', '-i', action='store_true')
    parser.add_argument('--router', action='store_true', help='Serve trusted local JSONL requests on stdin')
    parser.add_argument('--router-project', action='append', default=[], metavar='ALIAS=PATH')
    parser.add_argument('--router-state', type=Path, default=Path.home()/'.sea'/'router')
    parser.add_argument('--router-slots', type=int, default=1, help='Concurrent projects, each with its own budget')
    parser.add_argument('--adaptive-checks', action='store_true',help='Probe explicit total domains on fresh inputs')
    parser.add_argument('--working-notes',action='store_true',help='Directed versioned session notes')
    parser.add_argument('--worker-tools', action='store_true', help='Enable private worker functions with --project-tools session or project')
    parser.add_argument('--node-harnesses', type=Path, help='Reviewed local JSON catalogue of node harnesses')
    parser.add_argument('--swarm-topology', action='store_true',
                        help='Allow validated transfers of finished public read-only subtrees and one-off report requests')
    parser.add_argument('--swarm-selector', choices=['jev','liquid'],
                        help='Optional cloud tie-breaker for ranked read-only assignments')
    opts = parser.parse_args(args)
    if opts.router and (opts.task or opts.resume or opts.interactive or opts.evolve or opts.auto == opts.plan):
        parser.error('--router requires exactly one of --plan or --auto and no positional task')
    if opts.workflows:
        print(catalog())
        return 0
    if opts.evolve and (not opts.task or opts.plan or opts.resume or opts.interactive
                        or opts.require_check or opts.critic):
        parser.error('Use sea evolve "goal" without --resume, --plan or -i')
    if opts.max_wall_seconds is not None and opts.max_wall_seconds < 1:
        parser.error('--max-wall-seconds must be positive')
    if opts.context_target_bytes is not None and opts.context_target_bytes < 1024:
        parser.error('--context-target-bytes must be at least 1024')
    from src.runtime import hitl, run_context
    from .harness import CodingHarness
    from src.config.config_paths import load_base_config
    from omegaconf import OmegaConf
    base = load_base_config().get('coding')
    config = OmegaConf.to_container(base, resolve=True) if base is not None else {}
    try:
        config = select_backend(config, opts.backend, opts.model, opts.base_url)
        if opts.harness_profile:
            from src.eval.harness_search import apply_local_profile
            config = apply_local_profile(config, opts.harness_profile)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    if opts.max_wall_seconds is not None:
        config['max_wall_seconds'] = opts.max_wall_seconds
    if opts.project_tools is not None:
        config['project_tools'] = opts.project_tools
    if opts.repair_body:
        opts.reproduce_first = True
        config['repair_body'] = True
    if opts.check_receipt:
        if not (opts.bounded_build or opts.reproduce_first) or not opts.auto or opts.plan or len(opts.require_check or []) != 1:
            parser.error('--check-receipt needs --auto, one --require-check and --bounded-build or --reproduce-first')
        config['check_receipt'] = True
    if opts.reproduce_first:
        config.update(reproduce_first=True, planning='adaptive')
    if opts.bounded_build:
        config.update(bounded_build=True, planning='adaptive')
    if opts.swarm_compact is not None:
        config['swarm_compact'] = opts.swarm_compact
    if opts.swarm_refute is not None:
        config['swarm_refute'] = opts.swarm_refute
        if opts.swarm_refute:
            config['swarm_crosscheck'] = True
    if opts.swarm_joint is not None:
        config['swarm_joint'] = opts.swarm_joint
        if opts.swarm_joint:
            config.update(swarm_recovery=True, swarm_information=True)
    if opts.swarm_project_probes is not None:
        config['swarm_project_probes'] = opts.swarm_project_probes
    if opts.swarm_references is not None:
        config['swarm_references'] = opts.swarm_references
    if opts.swarm_information is not None:
        config['swarm_information'] = opts.swarm_information
    if opts.swarm_impact is not None:
        config['swarm_impact'] = opts.swarm_impact
    if opts.swarm_stress is not None:
        config['swarm_stress'] = opts.swarm_stress
    if opts.swarm_crosscheck is not None:
        config['swarm_crosscheck'] = opts.swarm_crosscheck
    if opts.swarm_checked_finish or opts.swarm_range_guard:
        if (not opts.auto or opts.plan or not opts.repair_body or opts.swarm != 'recursive'
                or opts.swarm_routing not in (None, 'adaptive') or len(opts.require_check or []) != 1
                or False in (opts.swarm_repair_ledger, opts.swarm_failure_feedback, opts.swarm_recovery)):
            parser.error('Checked repair needs --auto --repair-body --swarm recursive, adaptive recovery and one --require-check')
        if config.get('backend') != 'openrouter' or (opts.action_protocol or config.get('action_protocol')) != 'tools':
            parser.error('Checked repair needs --backend openrouter --action-protocol tools')
        if opts.resume or not config.get('adaptive_tools') or config.get('swarm_actions') is False:
            parser.error('Checked repair needs a fresh session with adaptive tools and swarm actions')
        if opts.swarm_checked_finish and (opts.check_receipt or config.get('check_receipt')):
            parser.error('Choose either --swarm-checked-finish or --check-receipt')
        config.update(swarm_repair_ledger=True, swarm_recovery=True, swarm_failure_feedback=True)
    if opts.swarm_checked_finish:
        config['swarm_checked_finish'] = True
    if opts.swarm_range_guard is not None:
        config['swarm_range_guard'] = opts.swarm_range_guard
    if opts.swarm_repair_ledger is not None:
        config['swarm_repair_ledger'] = opts.swarm_repair_ledger
        if opts.swarm_repair_ledger:
            config.update(swarm_recovery=True, swarm_failure_feedback=True)
    if opts.swarm_failure_feedback is not None:
        config['swarm_failure_feedback'] = opts.swarm_failure_feedback
        if opts.swarm_failure_feedback:
            config['swarm_recovery'] = True
    if opts.swarm_recovery is not None:
        config['swarm_recovery'] = opts.swarm_recovery
    if opts.swarm_routing:
        config['swarm_routing'] = opts.swarm_routing
    if opts.swarm_research:
        config['swarm_research'] = opts.swarm_research
    if opts.swarm_memory:
        config['swarm_memory'] = opts.swarm_memory
    if opts.swarm_collective:
        if (opts.swarm_routing not in (None,'adaptive') or False in
                (opts.swarm_recovery,opts.swarm_repair_ledger,opts.swarm_failure_feedback)):
            parser.error('Collective search requires adaptive recovery and checked feedback')
        opts.swarm = opts.swarm or 'recursive'
        opts.swarm_continual = opts.swarm_continual or 'session'
        config['swarm_collective'] = opts.swarm_collective
    if opts.swarm_continual:
        if opts.swarm not in (None, 'recursive') or opts.critic or opts.evolve or opts.harness_profile:
            parser.error('Continual control needs recursive Swarm without a separate critic or profile')
        config['swarm_continual'] = opts.swarm_continual
    if opts.swarm:
        if opts.swarm in {'space', 'utility', 'recursive'}:
            if opts.critic:
                parser.error(f'--swarm {opts.swarm} requires one model without a separate critic')
            config.update(swarm_search='adaptive', swarm_policy=opts.swarm)
        elif opts.swarm == 'feedback':
            config.update(swarm_search='adaptive', swarm_policy='feedback')
            config.setdefault('orchestration', {})['same_model'] = True
        else:
            config['swarm_search'] = opts.swarm
            if config.get('swarm_policy') in {'space','feedback','utility','recursive'}:
                config.pop('swarm_policy')
    if opts.focused_repair:
        config.setdefault('orchestration', {})['focused_repair'] = True
    if opts.require_check:
        config['required_checks'] = opts.require_check
    if opts.critic is not None:
        config.setdefault('orchestration', {}).setdefault('critic', {})['enabled'] = opts.critic
    if opts.context_policy:
        config['context_policy'] = opts.context_policy
    if opts.context_target_bytes:
        config['context_target_bytes'] = opts.context_target_bytes
    if opts.action_protocol:
        config['action_protocol'] = opts.action_protocol
    if opts.same_model:
        config['orchestration']={**config.get('orchestration',{}),'same_model':True}
    if opts.adaptive_checks:
        config['adaptive_checks']=True
    if opts.working_notes:
        config.setdefault('orchestration',{}).update(channels=True,enabled=True)
    if opts.worker_tools:
        if config.get('project_tools','off')=='off':
            parser.error('--worker-tools requires --project-tools session or project')
        config.setdefault('orchestration',{}).update(worker_tools=True,enabled=True)
    if opts.swarm_topology:
        config.setdefault('orchestration',{}).update(swarm_topology=True,enabled=True)
    if opts.swarm_selector:
        policy = config.setdefault('orchestration',{})
        if policy.get('same_model') or config.get('backend') != 'openrouter':
            parser.error('--swarm-selector requires cloud execution without --same-model')
        policy.update(enabled=True,potential_workers=True,swarm_selector=opts.swarm_selector)
    if opts.node_harnesses:
        from .node_harness import Registry
        path = opts.node_harnesses
        if path.is_symlink() or not path.is_file() or path.stat().st_size>131072:
            parser.error('Expected a regular operator catalogue up to 128 KiB')
        data=json.loads(path.read_text())
        if not isinstance(data,dict) or 'node_harnesses' not in data or set(data)-{'node_harnesses','harness_by_mode','root_harness','adaptive_harnesses'}:
            parser.error('Unexpected harness settings')
        policy={**config.get('orchestration',{}), **data, 'enabled':True}
        Registry(policy)
        config['orchestration']=policy
    if opts.swarm in (None, 'recursive') and not opts.evolve and not opts.harness_profile:
        from .workflows import automatic_swarm
        config = automatic_swarm(config)
    references = {}
    if opts.acceptance_file:
        if (opts.router or opts.interactive or opts.plan or opts.evolve or not opts.auto
                or not (opts.task or opts.resume) or not opts.require_check):
            parser.error("--acceptance-file needs a single --auto task and --require-check")
        from src.harness.acceptance import read_contract
        try:
            references = read_contract(opts.acceptance_file, opts.root)
        except (ValueError, OSError, RecursionError):
            parser.error("Invalid external acceptance file. Expected module.py with function and samples.")
    if opts.budget_scope:
        config["budget_scope"] = opts.budget_scope
    if opts.router:
        from .task_router import serve
        asyncio.run(serve(opts, config))
        return 0
    if opts.interactive or (not opts.task and not opts.resume):
        from .terminal import DeveloperConsole
        asyncio.run(DeveloperConsole(opts.root, config, auto=opts.auto, plan=opts.plan,
                                     reasoning=opts.reasoning, session=opts.session).run(opts.task))
        return 0

    async def confirm(text):
        answer = await asyncio.to_thread(input, text + "\nРазрешить? [да/нет] ")
        return answer.strip().lower() in {"да", "yes", "y"}

    async def run():
        with run_context.request_scope("coding-cli", "coding-cli"):
            hitl.set_work_mode("plan" if opts.plan else "auto" if opts.auto else "manual")
            hitl.set_confirmer(confirm)
            if opts.evolve:
                from .evolution import evolve
                return await evolve(opts.root, opts.task, config, reasoning=opts.reasoning,
                    progress=None if opts.json else lambda e: print(e["message"], flush=True))
            return await CodingHarness(opts.root, config=config, **({"acceptance_references": references} if references else {})).run(opts.task, reasoning=opts.reasoning,
                execution="plan" if opts.plan else "auto", session_id=opts.session, resume=opts.resume,
                progress=None if opts.json else lambda e: print(e["message"], flush=True))
    try:
        result = asyncio.run(run())
    except Exception as exc:
        parser.exit(1, f"coding: {exc}\n")
    if not opts.json:
        import sys
        for warning in result.get('warnings', []):
            print(warning, file=sys.stderr)
    print(json.dumps(result, ensure_ascii=False, indent=2) if opts.json else result["final_answer"])
    return 0 if result["status"] in {"done", "planned"} else 2


if __name__ == "__main__":
    raise SystemExit(main())
