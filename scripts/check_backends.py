"""Verify two real solver backends on the same canonical IRs; not a model-quality score."""
import json,time,hashlib,platform
from pathlib import Path
import gurobipy
from supply.solver import solve,verify
ROOT=Path(__file__).resolve().parents[1]
def main():
    cases=[]
    for name in ("test120.jsonl","challenge30.jsonl"):
        cases.extend(json.loads(x) for x in (ROOT/"data"/name).read_text(encoding="utf8").splitlines())
    output=ROOT/"reports/backend_consistency";output.mkdir(parents=True,exist_ok=True);rows=[]
    for case in cases:
        actual=solve(case["reference_ir"],backend="gurobi");reference=case["reference_solution"]
        same=actual["status"]==reference["status"]
        check=verify(case["reference_ir"],actual["values"]) if actual["values"] else None
        gap=abs(actual["objective"]-reference["objective"]) if actual["objective"] is not None and reference["objective"] is not None else None
        passed=same and (actual["status"]=="infeasible" or bool(check["passed"] and gap<1e-5))
        rows.append({"id":case["id"],"gurobi":actual,"highs_reference":reference,"check":check,"objective_difference":gap,"passed":passed})
        if not passed:print("FAIL",case["id"],flush=True)
    path=output/"cases.jsonl";path.write_text("\n".join(json.dumps(r,ensure_ascii=False) for r in rows)+"\n",encoding="utf8")
    summary={"n":len(rows),"passed":sum(r["passed"] for r in rows),"gurobi_version":gurobipy.gurobi.version(),"platform":platform.platform(),
        "scope":"real solver agreement on canonical IR, independent of LLM-generated IR; local Windows backend verification",
        "data_sha256":hashlib.sha256(path.read_bytes()).hexdigest()}
    (output/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf8");print(json.dumps(summary))
    if summary["passed"]!=summary["n"]:raise SystemExit(1)
if __name__=="__main__":main()

