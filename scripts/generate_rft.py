"""On-policy SFT rollouts filtered by an independent solver oracle on fresh training instances."""
import asyncio,json,os,argparse,hashlib
from pathlib import Path
from supply.dataset import make_task
from supply.agent import run
from supply.mcp_client import tools_session
from supply.solver import solve,verify
from evaluation.metrics import grade
from supply.llm import append_jsonl
ROOT=Path(__file__).resolve().parents[1]
async def main(args):
    output=ROOT/"training/data/rft_train.json";audit=ROOT/"training/data/rft_rollouts.jsonl"
    sem=asyncio.Semaphore(4);accepted=[]
    async with tools_session("supply.mcp_server") as session:
        async def one(i):
            async with sem:
                if Path(os.getenv("STOP_FILE","/root/autodl-tmp/dual-agent-run/STOP_REQUESTED")).exists():return
                task=make_task(("S1","S2","S3")[i%3],400000+i,split="rft")
                task["reference_solution"]=solve(task["reference_ir"])
                out=await run(session,task["question"],mode="ir",max_repairs=0)
                score=grade(task,out)
                append_jsonl(audit,{"id":task["id"],"source_model":os.environ.get("MODEL_NAME"),"output":out,"score":score})
                if score["correct"] and score["constraint_f1"]>=.99:
                    accepted.append({"instruction":"将业务需求转成标准JSON整数线性规划。","input":task["question"],"output":json.dumps(out["ir"],ensure_ascii=False)})
        await asyncio.gather(*(one(i) for i in range(args.n)))
    output.write_text(json.dumps(accepted,ensure_ascii=False),encoding="utf8")
    manifest={"attempted_budget":args.n,"accepted":len(accepted),"source":"real SFT model rollouts, solver filtered","scope":"RFT supervised training; not online RLVR",
        "sha256":hashlib.sha256(output.read_bytes()).hexdigest()}
    output.with_suffix(".manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf8");print(json.dumps(manifest))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--n",type=int,default=192);asyncio.run(main(p.parse_args()))

