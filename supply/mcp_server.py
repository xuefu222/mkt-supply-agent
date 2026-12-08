"""Run as python -m supply.mcp_server; genuine MCP stdio tools."""

from mcp.server.fastmcp import FastMCP
import sqlite3
import os
from pathlib import Path

mcp = FastMCP("supply-business")
DB = Path(
    os.getenv(
        "SUPPLY_DB_PATH",
        str(Path(__file__).resolve().parents[1] / "data/business.sqlite"),
    )
).resolve()


@mcp.tool()
def get_scenario(scenario_id: str) -> dict:
    """Read the business requirements of a synthetic supply-chain scenario. Never returns gold IR."""
    with sqlite3.connect(DB.as_uri() + "?mode=ro", uri=True) as db:
        r = db.execute(
            "SELECT category,requirements FROM scenarios WHERE id=?", (scenario_id,)
        ).fetchone()
    return (
        {"category": r[0], "requirements": r[1]}
        if r
        else {"error": "scenario_not_found"}
    )


if __name__ == "__main__":
    mcp.run()
