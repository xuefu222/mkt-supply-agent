import json
from pathlib import Path
from supply.solver import solve,conflict
from supply.ir import IR
ROOT=Path(__file__).resolve().parents[1]
records=[]
for case in [json.loads(x) for x in (ROOT/"data/test120.jsonl").read_text(encoding="utf8").splitlines()]:
    if case["category"]!="S4":continue
    result=conflict(case["reference_ir"],backend="gurobi")
    original=IR.model_validate(case["reference_ir"])
    subset=original.model_copy(update={"constraints":[c for c in original.constraints if c.id in result["constraint_ids"]]})
    infeasible=solve(subset)["status"]=="infeasible"
    proper=[]
    for row in subset.constraints:
        trial=[c for c in subset.constraints if c.id!=row.id]
        proper.append(not trial or solve(subset.model_copy(update={"constraints":trial}))["status"]!="infeasible")
    records.append({"id":case["id"],"native_iis":result,"independent_highs_infeasible":infeasible,"every_single_removal_feasible":all(proper),"passed":infeasible and all(proper)})
out=ROOT/"reports/backend_consistency"
(out/"native_iis.jsonl").write_text("\n".join(json.dumps(r) for r in records)+"\n")
summary={"n":len(records),"passed":sum(r["passed"] for r in records),"scope":"Gurobi computeIIS validated independently with HiGHS; not a minimum-cardinality claim"}
(out/"native_iis_summary.json").write_text(json.dumps(summary,indent=2));print(json.dumps(summary))
assert all(r["passed"] for r in records)

