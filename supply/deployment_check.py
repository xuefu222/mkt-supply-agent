"""Check a real MCP subprocess against a temporary scenario DB, without a model."""

import asyncio
from importlib.metadata import version
import json
import os
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory


async def check_mcp():
    installed = version("mcp")
    if installed != "1.30.0":
        raise RuntimeError(
            "This deployment requires mcp==1.30.0; reinstall project dependencies"
        )
    from .mcp_client import call_tool, tools_session

    previous = os.environ.get("SUPPLY_DB_PATH")
    with TemporaryDirectory(prefix="mkt-mcp-check-") as directory:
        path = Path(directory) / "business.sqlite"
        db = sqlite3.connect(path)
        try:
            db.execute(
                "CREATE TABLE scenarios(id TEXT PRIMARY KEY, category TEXT, requirements TEXT)"
            )
            db.execute(
                "INSERT INTO scenarios VALUES ('smoke-test', 'S1', 'synthetic test')"
            )
            db.commit()
        finally:
            db.close()
        os.environ["SUPPLY_DB_PATH"] = str(path)
        try:
            async with tools_session("supply.mcp_server") as session:
                listing = await asyncio.wait_for(session.list_tools(), timeout=15)
                assert "get_scenario" in {tool.name for tool in listing.tools}
                result = await call_tool(
                    session, "get_scenario", {"scenario_id": "smoke-test"}
                )
                assert result == {"category": "S1", "requirements": "synthetic test"}
        finally:
            if previous is None:
                os.environ.pop("SUPPLY_DB_PATH", None)
            else:
                os.environ["SUPPLY_DB_PATH"] = previous
    return {
        "status": "passed",
        "mcp_version": installed,
        "transport": "stdio",
        "tool_call": "get_scenario",
    }


if __name__ == "__main__":
    print(json.dumps(asyncio.run(check_mcp())))
