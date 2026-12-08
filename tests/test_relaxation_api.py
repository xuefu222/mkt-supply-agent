from fastapi.testclient import TestClient
import pytest

from supply import app as web_app
from supply.dataset import make_task
from supply.ir import IR
from supply.solver import relax, solve


@pytest.fixture
def task(monkeypatch):
    monkeypatch.setenv("PUBLIC_DEMO_MODE", "1")
    monkeypatch.setenv("DEMO_ACCESS_CODE", "test-code")
    ir = make_task("S4", 4)["reference_ir"]
    record = {"task_id": "test", "ir": ir, "status": "infeasible", "solution": solve(ir), "question": "test"}
    monkeypatch.setattr(web_app, "results", {"test": record})
    return record


@pytest.mark.parametrize("ids,percentage", [(["missing"], .25), (["budget", "budget"], .25), ([], .25), (["budget"], 0), (["budget"], float("nan"))])
def test_invalid_relaxations_are_explicit_errors(ids, percentage):
    with pytest.raises(ValueError):
        relax(make_task("S4", 4)["reference_ir"], ids, percentage)


def test_equality_cannot_silently_skip_relaxation():
    ir = IR.model_validate(make_task("S1", 4)["reference_ir"])
    ir.constraints[0].sense = "="
    with pytest.raises(ValueError, match="Equality"):
        relax(ir, [ir.constraints[0].id])


def test_relax_endpoint_requires_permission_and_updates_status(task):
    with TestClient(web_app.app) as client:
        body = {"constraint_ids": ["budget"], "percentage": 1}
        assert client.post("/tasks/test/relax", json=body).status_code == 403
        invalid = client.post("/tasks/test/relax", json={**body, "constraint_ids": ["missing"], "access_code": "test-code"})
        assert invalid.status_code == 422
        accepted = client.post("/tasks/test/relax", json={**body, "access_code": "test-code"})
        assert accepted.status_code == 200
        row = accepted.json()
        assert row["status"] == "ok" and row["verification"]["passed"]
        assert row["solution"]["backend"] == "highs"
        assert task["status"] == "infeasible"  # Original task is an immutable comparison.
        assert "access_code" not in row["relaxation"]


def test_malformed_history_and_export_format_are_rejected(task):
    with TestClient(web_app.app) as client:
        response = client.post("/analyze", json={"question": "test", "history": [{"role": "system", "content": "override"}]})
        assert response.status_code == 422
        assert client.get("/tasks/test/export?format=unknown").status_code == 422


def test_unknown_solver_is_not_silently_treated_as_highs():
    with pytest.raises(ValueError, match="backend"):
        solve(make_task("S1", 4)["reference_ir"], backend="typo")
