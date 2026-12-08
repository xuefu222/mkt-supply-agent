from fastapi.testclient import TestClient

from supply import app as web_app, experience
from supply.dataset import make_task


def test_web_approved_experience_is_visible_to_memory_mode(monkeypatch, tmp_path):
    monkeypatch.setenv("PUBLIC_DEMO_MODE", "1")
    monkeypatch.setenv("DEMO_RUNTIME_DIR", str(tmp_path))
    monkeypatch.setenv("DEMO_ACCESS_CODE", "test-code")
    monkeypatch.delenv("SUPPLY_EXPERIENCE_DB", raising=False)
    monkeypatch.delenv("EMBED_MODEL", raising=False)
    task = make_task("S1", 1)
    monkeypatch.setattr(web_app, "results", {"test": {
        "question": "approved-only phrase", "ir": task["reference_ir"], "verification": {"passed": True},
    }})
    original = [{"id": "train", "question": "training example", "ir": task["reference_ir"], "origin": "training"}]
    monkeypatch.setattr(experience, "training_index", lambda: (original, experience.index(original, "test")))
    experience.merged_index.cache_clear()
    client = TestClient(web_app.app)
    try:
        response = client.post("/tasks/test/approve", json={"access_code": "test-code"})
        assert response.status_code == 200
        found = experience.retrieve("approved-only phrase", approved_only=True)
        assert any(row["question"] == "approved-only phrase" for row in found)
        assert (tmp_path / "experience.sqlite").exists()
    finally:
        client.close()
        experience.merged_index.cache_clear()
