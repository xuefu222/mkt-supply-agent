import sys, json, asyncio, os
from contextlib import asynccontextmanager
from pathlib import Path
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


@asynccontextmanager
async def tools_session(module):
    allowed = (
        "SUPPLY_DB_PATH",
        "PATH",
        "SYSTEMROOT",
        "TEMP",
        "TMP",
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
    )
    p = StdioServerParameters(
        command=sys.executable,
        args=["-m", module],
        cwd=str(Path(__file__).resolve().parents[1]),
        env={k: os.environ[k] for k in allowed if k in os.environ},
    )
    async with stdio_client(p) as streams, ClientSession(*streams) as session:
        await asyncio.wait_for(session.initialize(), timeout=15)
        yield session


async def call_tool(session, name, args):
    r = await asyncio.wait_for(session.call_tool(name, args), timeout=15)
    if r.isError:
        raise ValueError(r.content[0].text[:300])
    return (
        r.structuredContent
        if r.structuredContent is not None
        else json.loads(r.content[0].text)
    )
