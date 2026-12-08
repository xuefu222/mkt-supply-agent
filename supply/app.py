import csv
import io
import json
import os
import sqlite3
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal
from uuid import uuid4

from fastapi import FastAPI, Header, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, SecretStr

from . import demo_guard
from .agent import make_graph
from .experience import experience_path
from .ir import IR
from .llm import append_jsonl
from .mcp_client import tools_session
from .solver import relax, solve, verify

ROOT = Path(__file__).resolve().parents[1]
results: dict[str, dict] = {}


def _trace_path() -> Path:
    if demo_guard.public_mode():
        return demo_guard.runtime_dir() / "web_traces.jsonl"
    return ROOT / "logs/web_traces.jsonl"


def _experience_db() -> Path:
    return experience_path()


@asynccontextmanager
async def lifespan(app):
    async with tools_session("supply.mcp_server") as session:
        app.state.session = session
        yield


app = FastAPI(title="应用 MKT · 供应链决策工作台", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=ROOT / "web"), name="static")


@app.exception_handler(RequestValidationError)
async def safe_validation_error(request, exc):
    return JSONResponse(
        status_code=422,
        content={"detail": "请求参数格式不正确，请检查需求输入与接口配置。"},
    )


@app.get("/")
def home():
    return FileResponse(ROOT / "web/index.html")


@app.get("/health")
def health():
    return {
        "ok": True,
        "scope": "synthetic supply-chain simulator",
        "public_mode": demo_guard.public_mode(),
    }


@app.get("/demo/status")
def demo_status():
    quota = (
        demo_guard.Quota().status()
        if demo_guard.public_mode()
        else {
            "day": None,
            "timezone": "Asia/Shanghai",
            "used": 0,
            "limit": 0,
            "remaining": 0,
        }
    )
    return {
        **quota,
        "public_mode": demo_guard.public_mode(),
        "code_required": bool(os.getenv("DEMO_ACCESS_CODE", "").strip()),
        "server_available": demo_guard.server_ready(),
        "allowed_base_urls": demo_guard.allowed_base_urls(),
        "model_name": os.getenv("MODEL_NAME", "qwen-plus"),
        "solver_backend": os.getenv("SOLVER_BACKEND", "highs"),
        "retrieval_mode": "hybrid_bge_bm25"
        if os.getenv("EMBED_MODEL")
        else "bm25_light",
    }


@app.get("/scenarios")
def scenarios():
    with sqlite3.connect(ROOT / "data/business.sqlite") as db:
        rows = db.execute("SELECT id,category,requirements FROM scenarios").fetchall()
    return [{"id": r[0], "category": r[1], "question": r[2]} for r in rows]


class HistoryMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=100000)


class Task(BaseModel):
    question: str = Field(min_length=1, max_length=6000)
    scenario_id: str | None = None
    history: list[HistoryMessage] = Field(default_factory=list, max_length=10)
    access_code: SecretStr = Field(default=SecretStr(""), exclude=True, repr=False)
    provider: dict | None = Field(default=None, exclude=True, repr=False)


class ApproveBody(BaseModel):
    access_code: SecretStr = Field(default=SecretStr(""), exclude=True, repr=False)
    provider: dict | None = Field(default=None, exclude=True, repr=False)


@app.post("/analyze")
async def analyze(body: Task, x_access_code: str | None = Header(None)):
    visitor = None
    quota = None
    lease = None
    if demo_guard.public_mode():
        code = body.access_code.get_secret_value() or (x_access_code or "")
        try:
            visitor = demo_guard.authorize(access_code=code, provider=body.provider)
            quota = demo_guard.Quota()
            lease = quota.reserve(charged=visitor is None)
        except demo_guard.DemoDenied as exc:
            raise HTTPException(exc.status, exc.message) from None

    async def events():
        state = {}
        start = time.perf_counter()
        yield "data: " + json.dumps({"stage": "accepted"}) + "\n\n"
        try:
            with demo_guard.use_provider(visitor):
                initial = {
                    "question": body.question,
                    "scenario_id": body.scenario_id,
                    "mode": "full",
                    "max_repairs": 3,
                    "history": [message.model_dump() for message in body.history],
                }
                async for update in make_graph(app.state.session).astream(
                    initial, {"recursion_limit": 25}, stream_mode="updates"
                ):
                    for node, values in update.items():
                        state.update(values)
                        yield (
                            "data: "
                            + json.dumps(
                                {
                                    "stage": node,
                                    "attempts": state.get("attempts", 0),
                                    "status": state.get("status"),
                                },
                                ensure_ascii=False,
                            )
                            + "\n\n"
                        )
            identity = uuid4().hex
            state.update(
                task_id=identity,
                question=body.question,
                latency_ms=(time.perf_counter() - start) * 1000,
            )
            results[identity] = state
            append_jsonl(_trace_path(), state)
            yield (
                "data: "
                + json.dumps({"stage": "result", **state}, ensure_ascii=False)
                + "\n\n"
            )
        except Exception as exc:
            yield (
                "data: "
                + json.dumps(
                    {"stage": "error", "message": "执行失败：" + type(exc).__name__},
                    ensure_ascii=False,
                )
                + "\n\n"
            )
        finally:
            if quota is not None and lease is not None:
                quota.release(lease)

    return StreamingResponse(
        events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"}
    )


class Relaxation(ApproveBody):
    constraint_ids: list[str] = Field(min_length=1, max_length=20)
    percentage: float = Field(default=0.25, gt=0, le=2)


@app.post("/tasks/{identity}/relax")
def relax_task(
    identity: str, body: Relaxation, x_admin_token: str | None = Header(None)
):
    try:
        demo_guard.verify_action_auth(
            admin_token=x_admin_token or "",
            access_code=body.access_code.get_secret_value(),
            provider=body.provider,
        )
    except demo_guard.DemoDenied as exc:
        raise HTTPException(exc.status, exc.message) from None
    if identity not in results:
        raise HTTPException(404, "任务不存在")
    row = results[identity]
    if not row.get("ir"):
        raise HTTPException(409, "当前任务没有有效模型，无法松弛")
    try:
        ir = relax(row["ir"], body.constraint_ids, body.percentage)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None
    backend = row.get("solution", {}).get("backend") or os.getenv(
        "SOLVER_BACKEND", "highs"
    )
    result = solve(ir, backend=backend)
    if result["status"] == "infeasible":
        from .solver import conflict

        result["conflict"] = conflict(ir, backend=backend)
    verification = verify(ir, result["values"])
    new = {
        **row,
        "ir": ir.model_dump(),
        "solution": result,
        "verification": verification,
        "status": "ok"
        if verification["passed"]
        else ("infeasible" if result["status"] == "infeasible" else "failed"),
        "relaxation": {"approved_by_user": True, **body.model_dump()},
    }
    new["task_id"] = uuid4().hex
    results[new["task_id"]] = new
    return new


@app.get("/tasks/{identity}/export")
def export(identity: str, format: Literal["json", "csv", "python"] = "json"):
    if identity not in results:
        raise HTTPException(404, "任务不存在")
    row = results[identity]
    if format == "csv":
        out = io.StringIO()
        w = csv.writer(out)
        w.writerow(["variable", "value"])
        w.writerows((row.get("solution", {}).get("values") or {}).items())
        return Response(
            out.getvalue(),
            media_type="text/csv",
            headers={"Content-Disposition": "attachment; filename=decision.csv"},
        )
    if format == "python":
        ir = IR.model_validate(row["ir"])
        source = (
            "import json\nfrom supply.solver import solve,verify\nir=json.loads("
            + repr(ir.model_dump_json())
            + ")\nresult=solve(ir)\nprint(json.dumps(result,ensure_ascii=False,indent=2))\nprint(verify(ir,result['values']))\n"
        )
        return Response(
            source,
            media_type="text/plain",
            headers={
                "Content-Disposition": "attachment; filename=reproduce_decision.py"
            },
        )
    return Response(
        json.dumps(row, ensure_ascii=False, indent=2),
        media_type="application/json",
        headers={"Content-Disposition": "attachment; filename=decision.json"},
    )


@app.post("/tasks/{identity}/approve")
def approve(
    identity: str,
    body: ApproveBody | None = None,
    x_admin_token: str | None = Header(None),
    x_access_code: str | None = Header(None),
):
    code = (body.access_code.get_secret_value() if body else "") or (
        x_access_code or ""
    )
    provider = body.provider if body else None
    try:
        demo_guard.verify_action_auth(
            admin_token=x_admin_token or "", access_code=code, provider=provider
        )
    except demo_guard.DemoDenied as exc:
        raise HTTPException(exc.status, exc.message) from None
    if identity not in results:
        raise HTTPException(404, "任务不存在")
    row = results[identity]
    if not row.get("verification", {}).get("passed"):
        raise HTTPException(409, "未通过数学验算")
    path = _experience_db()
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path) as db:
        db.execute(
            "CREATE TABLE IF NOT EXISTS experiences(id INTEGER PRIMARY KEY,question TEXT,ir TEXT,approved INTEGER,created REAL)"
        )
        db.execute(
            "INSERT INTO experiences(question,ir,approved,created) VALUES(?,?,1,?)",
            (row["question"], json.dumps(row["ir"]), time.time()),
        )
    return {"approved": True, "scope": "人工批准经验；未自动宣称在留出集上有效"}
