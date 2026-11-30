"""A job's runs hand tables to each other through the artifacts they save."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from daita._json import canonical_json
from daita.jobs import JobState
from daita.llm.models import ModelRequest, ModelResponse, ToolCall
from tests.support.jobs import (
    JobModel,
    Step,
    in_state,
    job_payload,
    open_job_agent,
    reply,
    tool_result,
    wait_for_job,
)

pytestmark = pytest.mark.integration

LOAD = ToolCall("load", "toolbox_load", {"tool_names": ["python_execute"]})


def _save(call_id: str, value: int) -> ToolCall:
    code = (
        "import json\n"
        f"open('t.json','w').write(json.dumps({{'n': {value}}}))\n"
        "outputs.add('t','t.json')"
    )
    return ToolCall(call_id, "python_execute", {"code": code, "save_output": "t"})


def _read(call_id: str, artifact_id: str) -> ToolCall:
    code = "import json\nprint(json.load(open(inputs.path('t')))['n'])"
    return ToolCall(
        call_id,
        "python_execute",
        {
            "code": code,
            "inputs": {"t": {"kind": "artifact", "artifact_id": artifact_id}},
        },
    )


def _saved_id(request: ModelRequest, call_id: str) -> str:
    output = tool_result(request, call_id).output
    return output["artifact"]["artifact_id"]  # type: ignore[index]


async def test_a_job_reads_tables_its_subrun_saved_but_no_other_artifacts(
    tmp_path: Path,
) -> None:
    model = JobModel()
    shared: dict[str, str] = {}
    subrun_steps: list[Step] = [
        reply(LOAD),
        reply(_save("build", 42)),
        lambda request: reply(text=f"Saved {_saved_id(request, 'build')}."),
    ]

    def build(request: ModelRequest) -> ModelResponse:
        step = subrun_steps.pop(0)
        return step(request) if callable(step) else step

    def load_after_delegate(request: ModelRequest) -> ModelResponse:
        summary = tool_result(request, "delegate").output["data"]["summary"]  # type: ignore[index]
        shared["job"] = str(summary).removeprefix("Saved ").removesuffix(".")
        return reply(LOAD)

    model.script(
        user=[reply(LOAD), reply(_save("foreground", 7)), reply(text="Saved.")],
    )
    agent = await open_job_agent(tmp_path, model)
    try:
        foreground = await agent.run("Save a table.")
        (foreign,) = foreground.artifacts
        model.script(
            user=[
                reply(
                    ToolCall(
                        "start-load", "toolbox_load", {"tool_names": ["job_start"]}
                    )
                ),
                reply(
                    ToolCall("start", "job_start", {"objective": "Build, then use."})
                ),
                reply(text="Started."),
            ],
            main=[
                reply(
                    ToolCall("delegate", "delegate", {"goal": "Build", "context": ""})
                ),
                load_after_delegate,
                lambda _request: reply(_read("own", shared["job"])),
                reply(_read("foreign", foreign.artifact_id)),
                reply(text="Done."),
            ],
            subruns={"Build": build},
        )
        await agent.run("Build and use a table in the background.")
        (job,) = await agent.list_jobs()
        await wait_for_job(agent, job.job_id, in_state(JobState.DONE), model=model)

        (main_run,) = await agent.conversation_runs(job.job_id)
        results = {
            call.id: json.loads(canonical_json(output.output))
            for call, output in main_run.transcript.tool_pairs
            if output is not None
        }
        assert results["own"]["data"]["stdout"] == "42\n", results["own"]
        assert results["foreign"]["error"]["code"] == "analysis_input_not_admitted"
    finally:
        await agent.close()


async def test_the_next_run_is_told_which_tables_the_job_saved(tmp_path: Path) -> None:
    model = JobModel()
    seen: dict[str, object] = {}
    plan = {"items": [{"id": "a", "title": "Build the table"}]}

    def saved(request: ModelRequest) -> ModelResponse:
        seen["saved"] = _saved_id(request, "build")
        # The item is still open, so this reply ends only the run.
        return reply(text="Saved the table; finishing next run.")

    def next_run(request: ModelRequest) -> ModelResponse:
        seen["listed"] = [
            item["artifact_id"] for item in job_payload(request)["saved_artifacts"]
        ]
        done = {"items": [{"id": "a", "status": "done"}], "merge": True}
        return reply(ToolCall("finish", "checklist_write", done))

    model.script(
        main=[
            reply(ToolCall("plan", "checklist_write", plan)),
            reply(LOAD),
            reply(_save("build", 42)),
            saved,
            next_run,
            reply(text="Done."),
        ]
    )
    agent = await open_job_agent(tmp_path, model)
    try:
        job = await agent.start_job("Build a table, then use it.")
        await wait_for_job(agent, job.job_id, in_state(JobState.DONE), model=model)
        assert seen["listed"] == [seen["saved"]]
    finally:
        await agent.close()
