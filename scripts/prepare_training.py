"""Create LLaMA-Factory data with independent instance splits and solver-checked preferences."""
import sys,json,copy,random,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from supply.dataset import ROOT,make_task
from supply.solver import solve,verify
SYSTEM="将供应链需求转为严格JSON整数线性规划。使用指定变量名。字段为objective_sense(min/max)、variables(name/lower/upper/integer)、objective(变量名:系数)、constraints(id/coefficients/sense/rhs)。所有硬约束均须保留。只输出JSON，不写解释或代码。"
def entry(row):
    return {"instruction":SYSTEM,"input":row["question"],"output":json.dumps(row["reference_ir"],ensure_ascii=False,separators=(",",":"))}
def main():
    dest=ROOT/"training/data";dest.mkdir(parents=True,exist_ok=True)
    manifest={}
    for source,target in (("train9000","sft_train"),("valid1000","sft_valid")):
        rows=[json.loads(x) for x in (ROOT/"data"/(source+".jsonl")).read_text(encoding="utf8").splitlines()]
        checked=[]
        for row in rows:
            result=solve(row["reference_ir"])
            if result["status"]!="optimal" or not verify(row["reference_ir"],result["values"])["passed"]:
                raise ValueError("Training oracle failed: "+row["id"])
            checked.append(entry(row))
        path=dest/(target+".json");path.write_text(json.dumps(checked,ensure_ascii=False),encoding="utf8")
        manifest[target]={"n":len(checked),"sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"oracle_checked":len(checked)}
    pairs=[];audit=[]
    # Preference examples are generated perturbations, explicitly not claimed to be model rollouts.
    for i in range(1200):
        row=make_task(("S1","S2","S3")[i%3],300000+i,split="preference")
        gold=row["reference_ir"];good=solve(gold)
        bad=copy.deepcopy(gold)
        if row["category"]=="S3":bad["constraints"]=[c for c in bad["constraints"] if c["id"]!="budget"]
        else:bad["constraints"]=[c for c in bad["constraints"] if c["sense"]!=">="]
        result=solve(bad)
        judged=verify(gold,result["values"])
        if good["status"]!="optimal" or judged["passed"]:continue
        pairs.append({"instruction":SYSTEM,"input":row["question"],"chosen":json.dumps(gold,separators=(",",":")),"rejected":json.dumps(bad,separators=(",",":"))})
        audit.append({"id":row["id"],"chosen_status":good["status"],"rejected_status":result["status"],"rejected_truth_violations":judged["violations"],"origin":"programmatic_constraint_removal","test_overlap":False})
        if len(pairs)==384:break
    if len(pairs)<200:raise ValueError("Insufficient verified preferences")
    (dest/"dpo_train.json").write_text(json.dumps(pairs,ensure_ascii=False),encoding="utf8")
    (dest/"dpo_audit.jsonl").write_text("".join(json.dumps(x)+"\n" for x in audit),encoding="utf8")
    infos={name:{"file_name":name+".json","columns":{"prompt":"instruction","query":"input","response":"output"}} for name in ("sft_train","sft_valid")}
    infos["dpo_train"]={"file_name":"dpo_train.json","ranking":True,"columns":{"prompt":"instruction","query":"input","chosen":"chosen","rejected":"rejected"}}
    infos["rft_train"]={"file_name":"rft_train.json","columns":{"prompt":"instruction","query":"input","response":"output"}}
    (dest/"dataset_info.json").write_text(json.dumps(infos,indent=2),encoding="utf8")
    manifest["dpo_train"]={"n":len(pairs),"origin":"solver-verified deterministic perturbations, not on-policy RL"}
    (dest/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf8")
    print(json.dumps(manifest))
if __name__=="__main__":main()

