import asyncio
from supply.deployment_check import check_mcp


def test_real_mcp_discovery_and_scenario_call(monkeypatch, tmp_path):
    marker = str(tmp_path / "untouched.sqlite")
    monkeypatch.setenv("SUPPLY_DB_PATH", marker)
    result = asyncio.run(check_mcp())
    assert result["status"] == "passed"
    import os
    assert os.environ["SUPPLY_DB_PATH"] == marker
    assert not (tmp_path / "untouched.sqlite").exists()
