"""Supplemental infeasible-case scoring: normalize bounds, row scaling and dominated parallel rows."""
import json
from fractions import Fraction
from pathlib import Path
from supply.ir import IR

def canonical(value):
    ir=IR.model_validate(value);rows={}
    def add(coefficients,rhs):
        vector={n:Fraction(str(v)) for n,v in coefficients.items() if v!=0}
        right=Fraction(str(rhs))
        if not vector:
            if right<0:rows[("constant_false",)]=Fraction(-1)
            return
        names=sorted(vector);scale=abs(vector[names[0]])
        key=tuple((n,vector[n]/scale) for n in names);bound=right/scale
        rows[key]=min(rows.get(key,bound),bound)
    for v in ir.variables:
        add({v.name:-1},-v.lower)
        if v.upper is not None:add({v.name:1},v.upper)
    for c in ir.constraints:
        if c.sense in ("<=","="):add(c.coefficients,c.rhs)
        if c.sense in (">=","="):add({k:-v for k,v in c.coefficients.items()},-c.rhs)
    objective={n:Fraction(str(v))*(1 if ir.objective_sense=="min" else -1) for n,v in ir.objective.items() if v!=0}
    if objective:
        scale=abs(objective[sorted(objective)[0]])
        objective={n:v/scale for n,v in objective.items()}
    return sorted((v.name,v.integer) for v in ir.variables),rows,objective

def equivalent(a,b):
    try:return canonical(a)==canonical(b)
    except Exception:return False

def audit(root):
    root=Path(root);project=Path(__file__).resolve().parents[1]
    gold={r["id"]:r for r in [json.loads(x) for x in (project/"data/test120.jsonl").read_text(encoding="utf-8").splitlines()]}
    report={"scope":"Supplemental exact rational canonical-row equivalence for S4, including variable bounds and objective direction. No claims of complete algebraic equivalence. Primary JSONL scores remain unchanged.","variants":{}}
    for folder in ("mkt","mkt_extra"):
        for path in sorted((root/folder).glob("*.jsonl")):
            rows=[json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
            rows=[r for r in rows if r.get("category") in ("S1","S2","S3","S4") and r.get("id") in gold and "score" in r]
            if not rows:continue
            rescues=[];invalidated=[];count=0;s4=[]
            for row in rows:
                old=bool(row["score"]["correct"]);new=old
                if row["category"]=="S4":
                    out=row["output"]
                    new=out.get("solution",{}).get("status")=="infeasible" and equivalent(out.get("ir"),gold[row["id"]]["reference_ir"])
                    s4.append({"id":row["id"],"primary_correct":old,"canonical_correct":new})
                count+=new
                if new and not old:rescues.append(row["id"])
                if old and not new:invalidated.append(row["id"])
            report["variants"][folder+"/"+path.stem]={"n":len(rows),"primary_correct":sum(r["score"]["correct"] for r in rows),"canonical_correct":count,
                "canonical_accuracy":count/len(rows),"rescued_ids":rescues,"invalidated_ids":invalidated,"S4":s4}
    (root/"canonical_infeasible_audit.json").write_text(json.dumps(report,indent=2))
    print(json.dumps({"canonical_variants":len(report["variants"])}))
if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument("--artifacts",required=True);audit(parser.parse_args().artifacts)

