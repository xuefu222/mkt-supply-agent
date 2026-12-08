import argparse
import asyncio
import json
from contextlib import asynccontextmanager

from evaluation import run as evaluation
from supply.dataset import make_task


def test_multiturn_budget_change_runs_three_turns(tmp_path, monkeypatch):
    task = make_task("S1", 13)
    prompts = []

    @asynccontextmanager
    async def session(*args):
        yield None

    async def fake_model(session, question, *args):
        prompts.append(question)
        return {"ir": None, "solution": {}, "status": "failed"}

    monkeypatch.setattr(evaluation, "tools_session", session)
    monkeypatch.setattr(evaluation, "read", lambda name: [task])
    monkeypatch.setattr(evaluation, "stopped", lambda: False)
    monkeypatch.setattr(evaluation, "run", fake_model)
    args = argparse.Namespace(experiment="E6", output=tmp_path, limit=1)
    asyncio.run(evaluation.main(args))
    rows = [json.loads(line) for line in (tmp_path / "E6_turns.jsonl").read_text().splitlines()]
    assert [row["turn"] for row in rows] == [0, 1, 2]
    initial_budget = next(c["rhs"] for c in task["reference_ir"]["constraints"] if c["id"] == "budget")
    assert str(round(initial_budget * 1.2, 2)) in prompts[1]
    assert all(not row["score"]["correct"] for row in rows)


def test_parallel_cases_keep_their_own_ordered_history(tmp_path, monkeypatch):
    tasks = [make_task("S1", seed) for seed in (13, 14)]
    histories = {}
    active = 0
    peak = 0

    @asynccontextmanager
    async def session(*args):
        yield None

    async def fake_model(session, question, *args):
        nonlocal active, peak
        identity = id(asyncio.current_task())
        history = args[-1]
        record = histories.setdefault(identity, {"first_question": question, "lengths": []})
        record["lengths"].append(len(history))
        if history:
            assert history[0]["content"] == record["first_question"]
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0)
        active -= 1
        return {"ir": None, "solution": {}, "status": "failed"}

    monkeypatch.setattr(evaluation, "tools_session", session)
    monkeypatch.setattr(evaluation, "read", lambda name: tasks)
    monkeypatch.setattr(evaluation, "stopped", lambda: False)
    monkeypatch.setattr(evaluation, "run", fake_model)
    args = argparse.Namespace(experiment="E6", output=tmp_path, limit=2, concurrency=2)
    asyncio.run(evaluation.main(args))
    assert peak == 2
    assert len(histories) == 2
    assert all(record["lengths"] == [0, 2, 4] for record in histories.values())
