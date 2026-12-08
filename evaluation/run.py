"""Actual per-case experiments. Gold models are accessed by scorer only, never inference."""
import argparse,asyncio,json,os,time,hashlib,itertools
from pathlib import Path
from supply.agent import run
from supply.mcp_client import tools_session
from supply.solver import solve,verify,conflict,relax
from supply.ir import IR
from supply.llm import append_jsonl,complete,parse_json
from .metrics import grade,summary
ROOT=Path(__file__).resolve().parents[1]
def read(name):return [json.loads(x) for x in (ROOT/"data"/name).read_text(encoding="utf8").splitlines()]
def stopped():
    return Path(os.getenv("STOP_FILE","/root/autodl-tmp/dual-agent-run/STOP_REQUESTED")).exists()
async def batch(variant,mode,repairs,output_dir,cases,limit=None,concurrency=4):
    Path(output_dir).mkdir(parents=True,exist_ok=True)
    path=Path(output_dir)/(variant+".jsonl")
    fingerprint={"model":os.getenv("MODEL_NAME","qwen-base"),"mode":mode,"repairs":repairs,"temperature":os.getenv("GEN_TEMPERATURE","0"),"seed":os.getenv("GEN_SEED","42"),"max_tokens":os.getenv("GEN_MAX_TOKENS","1536"),
        "dataset_sha256":hashlib.sha256(json.dumps(cases[:limit],sort_keys=True,ensure_ascii=False).encode()).hexdigest(),
        "source_sha256":{name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in ("supply/agent.py","supply/llm.py","supply/solver.py","supply/experience.py","evaluation/code_baseline.py")}}
    metadata=path.with_suffix(".meta.json")
    if metadata.exists() and json.loads(metadata.read_text(encoding="utf-8"))!=fingerprint:raise ValueError("Experiment configuration changed; use a new output directory")
    if path.exists() and not metadata.exists():raise ValueError("Existing rows have no configuration fingerprint")
    metadata.write_text(json.dumps(fingerprint,indent=2),encoding="utf8")
    existing=[json.loads(x) for x in path.read_text(encoding="utf8").splitlines()] if path.exists() else []
    completed={r["id"] for r in existing};sem=asyncio.Semaphore(concurrency)
    async with tools_session("supply.mcp_server") as session:
        async def one(task):
            async with sem:
                if task["id"] in completed or stopped():return
                start=time.perf_counter()
                try:
                    if mode=="code":
                        from .code_baseline import run_code
                        out=await run_code(task["question"])
                    else:out=await run(session,task["question"],task["id"] if task["split"]=="test" else None,mode,repairs)
                except Exception as exc:out={"status":"failed","error":type(exc).__name__,"ir":None,"solution":{},"latency_ms":(time.perf_counter()-start)*1000}
                row={"id":task["id"],"category":task["category"],"variant":variant,"model":os.getenv("MODEL_NAME","qwen-base"),"output":out,"score":grade(task,out)}
                append_jsonl(path,row)
        await asyncio.gather(*(one(t) for t in cases[:limit]))
    rows=[json.loads(x) for x in path.read_text(encoding="utf8").splitlines()] if path.exists() else []
    report=summary(rows)
    (Path(output_dir)/(variant+"_summary.json")).write_text(json.dumps(report,indent=2),encoding="utf8")
    print(variant,json.dumps(report),flush=True)
    return rows

def diagnose(output_dir):
    path=Path(output_dir)/"E2_iis.jsonl"
    rows=[json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []
    done={r["id"] for r in rows}
    for task in read("test120.jsonl"):
        if task["category"]!="S4":continue
        if task["id"] in done:continue
        start=time.perf_counter();ir=task["reference_ir"];iis=conflict(ir)
        found=set(iis["constraint_ids"]);gold=set(task["gold_conflict"])
        repaired=solve(relax(ir,["budget"],.25))
        # Original infeasible problem has no finite optimum: objective retention is undefined.
        row={"id":task["id"],"iis":iis,"f1":2*len(found&gold)/(len(found)+len(gold)),
             "one_relax_feasible":repaired["status"]=="optimal","latency_ms":(time.perf_counter()-start)*1000,
             "relaxed_objective":repaired["objective"],"original_objective_retention":None,
             "scope":"solver diagnosis on correct business IR; not LLM's inferred model"}
        append_jsonl(Path(output_dir)/"E2_iis.jsonl",row);rows.append(row)
    report={"n":len(rows),"iis_f1":sum(r["f1"] for r in rows)/len(rows),"one_relax_feasible":sum(r["one_relax_feasible"] for r in rows)/len(rows),"objective_retention":"undefined for infeasible original problems"}
    (Path(output_dir)/"E2_summary.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report))
async def main(args):
    output=Path(args.output);output.mkdir(parents=True,exist_ok=True)
    cases=read("test120.jsonl")
    if args.experiment=="E2":diagnose(output);return
    if args.experiment=="E1":
        for name,mode,repairs in [("E1_code","code",0),("E1_ir","ir",0),("E1_rag","rag",0),("E1_repair1","full",1),("E1_repair2","full",2),("E1_repair3","full",3)]:
            if stopped():break
            await batch(name,mode,repairs,output,cases,args.limit,args.concurrency)
    elif args.experiment=="E3":
        await batch("E3_"+args.model,"ir",0,output,cases,args.limit,args.concurrency)
        samples=[]
        for sample in range(3):
            if stopped():break
            os.environ["GEN_TEMPERATURE"]="0.6";os.environ["GEN_SEED"]=str(42+sample)
            samples.append(await batch("E3_"+args.model+"_sample"+str(sample),"ir",0,output,cases,args.limit,args.concurrency))
        os.environ.pop("GEN_TEMPERATURE",None);os.environ.pop("GEN_SEED",None)
        if len(samples)==3:
            maps=[{r["id"]:r["score"]["correct"] for r in rows} for rows in samples]
            common=set.intersection(*(set(m) for m in maps))
            report={"n":len(common),"temperature":.6,"sampled_pass1":sum(sum(m[k] for m in maps)/3 for k in common)/max(1,len(common)),"sampled_pass3":sum(any(m[k] for m in maps) for k in common)/max(1,len(common)),"definition":"at least one independently seeded correct sample out of 3; not greedy Pass@1"}
            (output/("E3_"+args.model+"_pass3.json")).write_text(json.dumps(report))
    elif args.experiment=="E4":
        await batch("E4_standard","ir",0,output,cases,args.limit or 30,args.concurrency)
        await batch("E4_guided","guided",0,output,cases,args.limit or 30,args.concurrency)
    elif args.experiment=="E5":
        os.environ["SUPPLY_EXPERIENCE_DB"]=str(output/"E5_memory.sqlite")
        hold=read("holdout25.jsonl")
        await batch("E5_no_memory","ir",0,output,hold,args.limit,args.concurrency)
        initial=await batch("E5_initial_examples","rag",0,output,hold,args.limit,args.concurrency)
        reference_accuracy=sum(r["score"]["correct"] for r in initial)/max(1,len(initial))
        # Replay approval in the simulator, not a claim of actual human annotation.
        import sqlite3
        path=Path(os.environ["SUPPLY_EXPERIENCE_DB"])
        with sqlite3.connect(path) as db:
            db.execute("CREATE TABLE IF NOT EXISTS experiences(id INTEGER PRIMARY KEY,question TEXT,ir TEXT,approved INTEGER,created REAL)")
            from supply.dataset import make_task
            gates=[]
            for memory_round in range(3):
                inserted=[]
                for offset in range(5):
                    task=make_task(("S1","S2","S3")[offset%3],500000+memory_round*5+offset,split="memory_correction")
                    cursor=db.execute("INSERT INTO experiences(question,ir,approved,created) VALUES(?,?,1,?)",(task["question"],json.dumps(task["reference_ir"]),time.time()))
                    inserted.append(cursor.lastrowid)
                    append_jsonl(output/"E5_corrections.jsonl",{"round":memory_round+1,"id":task["id"],"question":task["question"],"reference_ir":task["reference_ir"],"approval_actor":"test_harness_simulation"})
                db.commit()
                rows=await batch("E5_simulated_approval_round"+str(memory_round+1),"memory",0,output,hold,args.limit,args.concurrency)
                accuracy=sum(r["score"]["correct"] for r in rows)/max(1,len(rows));passed=accuracy>=reference_accuracy
                if not passed:
                    db.executemany("UPDATE experiences SET approved=0 WHERE id=?",[(i,) for i in inserted]);db.commit()
                gates.append({"round":memory_round+1,"baseline_accuracy":reference_accuracy,"candidate_accuracy":accuracy,"passed":passed,"status":"active" if passed else "rolled_back","memory_ids":inserted})
                if passed:reference_accuracy=accuracy
        (output/"E5_scope.json").write_text(json.dumps({"approval_actor":"test_harness_simulation","human_approval_claimed":False,"holdout_n":25,"gate_results":gates,"scope":"25-case regression gate queried each round; not untouched final test. Corrections use separate instance ids."}))
    elif args.experiment=="E6":
        async with tools_session("supply.mcp_server") as session:
            stratified=[r for kind in ("S1","S2","S3") for r in [c for c in cases if c["category"]==kind][:10]]
            sem=asyncio.Semaphore(getattr(args,"concurrency",4))
            async def sequence(task):
                async with sem:
                    if stopped():return
                    histories=[];base=IR.model_validate(task["reference_ir"]);updated=base.model_copy(deep=True)
                    for turn in range(3):
                        if turn==0:q=task["question"]
                        elif turn==1:
                            budget=next((c for c in updated.constraints if c.id=="budget"),None)
                            if budget:budget.rhs=round(budget.rhs*1.2,2);q=f"保持其他需求不变，把总预算上限改成{budget.rhs}元。"
                            else:
                                cap=updated.variables[0];cap.upper=max(cap.lower,(cap.upper or 20)-2);q=f"其他需求不变，变量{cap.name}的上限改为{cap.upper}。"
                        else:q="维持上一轮全部约束，再给出一遍可执行的优化模型。"
                        out=await run(session,q,None,"ir",1,histories)
                        reference={"reference_ir":updated.model_dump(),"reference_solution":solve(updated)}
                        append_jsonl(output/"E6_turns.jsonl",{"id":task["id"],"turn":turn,"output":out,"score":grade(reference,out)})
                        histories += [{"role":"user","content":q},{"role":"assistant","content":json.dumps(out.get("ir"))}]
            await asyncio.gather(*(sequence(task) for task in stratified[:args.limit or 30]))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--experiment",choices=["E1","E2","E3","E4","E5","E6"],required=True)
    p.add_argument("--model",default="qwen-base");p.add_argument("--output",default="reports");p.add_argument("--limit",type=int);p.add_argument("--concurrency",type=int,default=4)
    args=p.parse_args();os.environ["MODEL_NAME"]=args.model
    asyncio.run(main(args))

