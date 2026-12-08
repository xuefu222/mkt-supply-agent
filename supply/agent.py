"""LangGraph plan/retrieve/model/solve/verify with bounded repair; no gold IR in inference."""

import json, time, sqlite3, os
from jsonschema import validate as validate_json_schema
from pathlib import Path
from typing import TypedDict
from uuid import uuid4
from langgraph.graph import StateGraph, START, END
from .ir import IR
from .solver import solve, verify, conflict
from .llm import complete, parse_json, append_jsonl
from .mcp_client import call_tool

ROOT = Path(__file__).resolve().parents[1]
SYSTEM = (
    "你是供应链建模助手。把用户全部需求转成JSON整数线性规划。不得遗漏预算、需求或互斥约束；使用用户指定的变量名。只输出符合如下Schema的JSON：\n"
    + json.dumps(IR.model_json_schema(), ensure_ascii=False)
)


class State(TypedDict, total=False):
    question: str
    scenario_id: str
    trace: list
    context: dict
    ir: dict
    solution: dict
    verification: dict
    attempts: int
    max_repairs: int
    error: str
    status: str
    history: list
    mode: str
    result: dict


def examples(question, approved_only=False):
    from .experience import retrieve

    return retrieve(question, approved_only)


def make_graph(session):
    async def plan(s):
        return {
            "trace": [{"node": "plan", "question": s["question"]}],
            "attempts": 0,
            "status": "running",
        }

    async def retrieve(s):
        context = {}
        if s.get("scenario_id"):
            context = await call_tool(
                session, "get_scenario", {"scenario_id": s["scenario_id"]}
            )
        if s.get("mode") in ("rag", "full", "memory"):
            context["examples"] = examples(s["question"], s.get("mode") == "memory")
        return {
            "context": context,
            "trace": s["trace"]
            + [
                {
                    "node": "retrieve",
                    "mcp_used": bool(s.get("scenario_id")),
                    "example_count": len(context.get("examples", [])),
                }
            ],
        }

    async def model(s):
        prompt = json.dumps(
            {
                "question": s["question"],
                "history": s.get("history", []),
                "business_data": s.get("context", {}),
                "previous_ir": s.get("ir"),
                "feedback": s.get("error", ""),
            },
            ensure_ascii=False,
        )
        out = {}
        try:
            out = await complete(
                SYSTEM,
                prompt,
                schema=IR.model_json_schema() if s.get("mode") == "guided" else None,
            )
            parsed = parse_json(out["text"])
            validate_json_schema(parsed, IR.model_json_schema())
            value = IR.model_validate(parsed).model_dump()
            return {
                "ir": value,
                "attempts": s["attempts"] + 1,
                "error": "",
                "trace": s["trace"] + [{"node": "model", **out}],
            }
        except Exception as exc:
            return {
                "ir": {},
                "attempts": s["attempts"] + 1,
                "error": str(exc)[:800],
                "trace": s["trace"]
                + [{"node": "model", **out, "error": type(exc).__name__}],
            }

    async def solve_node(s):
        if not s.get("ir"):
            return {"solution": {}}
        try:
            result = solve(s["ir"], backend=os.getenv("SOLVER_BACKEND", "highs"))
            if result["status"] == "infeasible":
                result["conflict"] = conflict(
                    s["ir"], backend=os.getenv("SOLVER_BACKEND", "highs")
                )
            return {
                "solution": result,
                "trace": s["trace"]
                + [
                    {
                        "node": "solve",
                        "status": result["status"],
                        "latency_ms": result["latency_ms"],
                    }
                ],
            }
        except Exception as exc:
            return {"solution": {}, "error": str(exc)[:500]}

    async def verify_node(s):
        if s.get("solution", {}).get("status") == "infeasible":
            return {
                "status": "infeasible",
                "verification": {
                    "passed": False,
                    "reason": "business_constraints_conflict",
                },
            }
        check = (
            verify(s["ir"], s["solution"].get("values"))
            if s.get("ir") and s.get("solution")
            else {"passed": False, "violations": ["no_valid_model"]}
        )
        return {
            "verification": check,
            "status": "ok" if check["passed"] else "failed",
            "error": s.get("error") or json.dumps(check, ensure_ascii=False),
            "trace": s["trace"] + [{"node": "verify", "passed": check["passed"]}],
        }

    def route(s):
        if s["status"] in ("ok", "infeasible"):
            return END
        return "model" if s["attempts"] <= s.get("max_repairs", 0) else END

    g = StateGraph(State)
    for name, fn in (
        ("plan", plan),
        ("retrieve", retrieve),
        ("model", model),
        ("solve", solve_node),
        ("verify", verify_node),
    ):
        g.add_node(name, fn)
    g.add_edge(START, "plan")
    g.add_edge("plan", "retrieve")
    g.add_edge("retrieve", "model")
    g.add_edge("model", "solve")
    g.add_edge("solve", "verify")
    g.add_conditional_edges("verify", route)
    return g.compile()


async def run(
    session, question, scenario_id=None, mode="full", max_repairs=3, history=None
):
    start = time.perf_counter()
    output = await make_graph(session).ainvoke(
        {
            "question": question,
            "scenario_id": scenario_id,
            "mode": mode,
            "max_repairs": min(3, max(0, max_repairs)),
            "history": history or [],
        },
        {"recursion_limit": 25},
    )
    output.update(
        trace_id=uuid4().hex,
        latency_ms=(time.perf_counter() - start) * 1000,
        scope="Generated-IR numeric checks; requirement coverage independently measured only in evaluation",
    )
    append_jsonl(ROOT / "logs/traces.jsonl", output)
    return output
