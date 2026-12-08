import numpy as np
from supply.ir import IR
from supply.solver import verify,constraint_f1
def grade(task,output):
    ir=output.get("ir");solution=output.get("solution") or {}
    try:
        parsed=IR.model_validate(ir);schema=True;coverage=constraint_f1(parsed,task["reference_ir"])
    except Exception:schema=False;coverage=0.0
    oracle=task["reference_solution"];feasible_gold=oracle["status"]=="optimal"
    check=verify(task["reference_ir"],solution.get("values"))
    feasible=bool(check["passed"]) if feasible_gold else False
    gap=abs(check["objective"]-oracle["objective"])/max(1,abs(oracle["objective"])) if feasible and oracle["objective"] is not None else None
    correct=feasible and gap<=.01 if feasible_gold else solution.get("status")=="infeasible" and coverage==1
    trace=output.get("trace",[]);models=[i for i,r in enumerate(trace) if r.get("node")=="model"]
    first=trace[models[0]:(models[1] if len(models)>1 else len(trace))] if models else []
    first_schema=not trace[models[0]].get("error") if models else schema
    first_exec=any(r.get("node")=="solve" and r.get("status") in ("optimal","infeasible","limit") for r in first) if models else solution.get("status") in ("optimal","infeasible","limit")
    return {"schema_valid":schema,"exec":solution.get("status") in ("optimal","infeasible","limit"),"first_schema_valid":bool(first_schema),"first_exec":bool(first_exec),
        "reference_feasible":feasible_gold,"feasible":feasible,"gap":gap,"optimal_1pct":bool(feasible and gap<=.01),
        "constraint_f1":coverage,"correct":bool(correct),"violations":check["violations"],
        "repairs":max(0,output.get("attempts",1)-1)}
def summary(rows):
    if not rows:return {"n":0}
    scores=[r["score"] for r in rows];feasible=[s for s in scores if s["reference_feasible"]]
    return {"n":len(rows),"exec_rate":np.mean([s["exec"] for s in scores]).item(),
            "first_exec_rate":np.mean([s["first_exec"] for s in scores]).item(),
            "schema_valid_rate":np.mean([s["schema_valid"] for s in scores]).item(),
            "feasible_rate":np.mean([s["feasible"] for s in feasible]).item() if feasible else None,
            "opt_1pct":np.mean([s["optimal_1pct"] for s in feasible]).item() if feasible else None,
            "accuracy":np.mean([s["correct"] for s in scores]).item(),
            "constraint_f1":np.mean([s["constraint_f1"] for s in scores]).item(),
            "mean_repairs":np.mean([s["repairs"] for s in scores]).item(),
            "p95_ms":np.percentile([r["output"].get("latency_ms",0) for r in rows],95).item(),
            "mean_total_tokens":sum(sum(t.get("usage",{}).get("total_tokens",0) for t in r["output"].get("trace",[])) for r in rows)/len(rows)}

