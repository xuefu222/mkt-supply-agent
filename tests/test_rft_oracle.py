import argparse
import asyncio
import json
from contextlib import asynccontextmanager

from scripts import generate_rft
from supply.dataset import make_task
from supply.solver import solve


def test_fresh_rft_task_gets_an_independent_reference_solution(tmp_path, monkeypatch):
    task = make_task("S1", 400000, split="rft")
    assert "reference_solution" not in task
    (tmp_path / "training/data").mkdir(parents=True)

    @asynccontextmanager
    async def session(*args):
        yield None

    async def fake_model(session, question, **kwargs):
        assert question == task["question"]
        return {"ir": task["reference_ir"], "solution": solve(task["reference_ir"])}

    monkeypatch.setattr(generate_rft, "ROOT", tmp_path)
    monkeypatch.setattr(generate_rft, "tools_session", session)
    monkeypatch.setattr(generate_rft, "run", fake_model)
    monkeypatch.setenv("STOP_FILE", str(tmp_path / "no_stop_requested"))
    asyncio.run(generate_rft.main(argparse.Namespace(n=1)))
    accepted = json.loads((tmp_path / "training/data/rft_train.json").read_text(encoding="utf-8"))
    audit = json.loads((tmp_path / "training/data/rft_rollouts.jsonl").read_text(encoding="utf-8"))
    assert len(accepted) == 1 and audit["score"]["correct"]
    assert audit["score"]["constraint_f1"] == 1
