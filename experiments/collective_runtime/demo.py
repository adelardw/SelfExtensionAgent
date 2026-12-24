"""Real recursive dispatch and private helper execution with no provider calls.

The programs are operator-supplied policies. This is a systems test, never a quality score.
"""

import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from src.coding.harness import CodingHarness
from src.runtime import run_context, hitl


class Offline:
    calls = 0

    async def __call__(self, *args):
        self.calls += 1
        raise AssertionError("Unexpected fallback")


def driver(body, tools):
    return dict(driver="js", tools=tools, program="function solve(d){" + body + "}")


def config():
    tools = ["context", "share", "make_tool", "use_tool", "read"]
    lead = driver(
        """
    if (!d.observations.length) return {action:'delegate',role:'review',task:'Check both halves',subswarm:'group',
      branches:[{mode:'review',harness:'left',task:'Determine twofold value'},
                {mode:'review',harness:'right',task:'Confirm the other branch'}]};
    return {action:'finish',summary:JSON.stringify(d.observations).includes('confirmed 14')?'confirmed 14':'incomplete'};
    """,
        tools,
    )

    def manager(leaf, scope):
        return driver(
            """
        if(!d.observations.length) return {action:'delegate',role:'review',task:'Evaluate input',subswarm:'%s',
            branches:[{mode:'review',harness:'%s',task:'%s'}]};
        return {action:'finish',summary:JSON.stringify(d.observations).includes('confirmed 14')?'confirmed 14':'sent'};
        """
            % (scope, leaf, leaf + " subtask"),
            tools,
        )

    calc = driver(
        """
    const last=d.observations.at(-1);
    if(!last)return {action:'tool',tool:'make_tool',args:{name:'twice',description:'twice the scalar',js_body:'return data*2;',examples:[{input:1,expected:2},{input:2,expected:4}]}};
    if(last.tool==='make_tool' && last.ok)return {action:'tool',tool:'use_tool',args:{name:'twice',data:7}};
    if(last.tool==='use_tool' && last.ok)return {action:'tool',tool:'context',args:{action:'note',kind:'finding',text:'candidate '+last.output,audience:'subtree',root:'mind-2',evidence:[last.evidence_id]}};
    return {action:'finish',summary:last.ok?'sent':'error'};
    """,
        tools,
    )
    verify = driver(
        """
    const last=d.observations.at(-1);
    if(!last) return {action:'tool',tool:'read',args:{path:'reference.txt'}};
    if(!d.untrusted_notes && d.observations.length<2)return {action:'tool',tool:'context',args:{action:'notes'}};
    const c=(d.untrusted_notes||[]).find(x=>x.kind==='finding');
    const verified=c && c.text==='candidate 14' && d.observations.some(x=>x.tool==='read' && x.output.includes('value 14')) && !(d.project_tools||[]).length;
    return {action:'finish',summary:verified?'confirmed 14':'missing'};
    """,
        ["context", "read"],
    )
    catalog = dict(
        lead=lead,
        left=manager("calculator", "compute"),
        right=manager("checker", "validation"),
        group=dict(tools=tools),
        compute=dict(tools=tools),
        validation=dict(tools=["context", "read"]),
        calculator=calc,
        checker=verify,
    )
    return dict(
        model="offline",
        planning="adaptive",
        learn=False,
        max_turns=6,
        project_tools="session",
        orchestration=dict(
            enabled=True,
            channels=True,
            worker_tools=True,
            observer=True,
            local_slots=1,
            max_nodes=5,
            max_depth=2,
            max_branches=2,
            root_harness="lead",
            node_harnesses=catalog,
            root_delegation_min_observations=0,
            delegation_min_observations=0,
            decision={"max_calls": 0},
            critic={"enabled": False},
        ),
    )


async def demo():
    with TemporaryDirectory() as d, run_context.request_scope("integration", "test"):
        root = Path(d).resolve()
        (root / "reference.txt").write_text("value 14\n")
        hitl.set_work_mode("auto")
        model = Offline()
        engine = CodingHarness(root, model=model, config=config())
        r = await asyncio.wait_for(engine.run("Check an arithmetic result"), timeout=20)
        schedule = engine.control.scheduler
        nodes = schedule.nodes
        records = schedule.channels.read()
        result = dict(
            answer=r["final_answer"],
            calls=model.calls,
            actors={
                n.id: [n.parent, n.binding.group, n.binding.agent, n.status]
                for n in nodes.values()
            },
            notes=[
                {k: x[k] for k in ("author", "recipients", "kind")} for x in records
            ],
        )
        assert (
            r["status"] == "done"
            and result["answer"] == "confirmed 14"
            and not model.calls
        ), result
        assert (
            len(nodes) == 5 and len(records) == 1 and records[0]["author"] == "mind-3"
        )
        assert records[0]["recipients"] == ["mind-2", "mind-3", "mind-4"]
        assert nodes["mind-3"].workspace.project_tools.used == {"twice"}
        assert not engine.workspace.project_tools.items
        return result


if __name__ == "__main__":
    print(json.dumps(asyncio.run(demo()), indent=2))
