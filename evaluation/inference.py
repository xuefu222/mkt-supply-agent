import asyncio,argparse,json,os,time
from pathlib import Path
import numpy as np
from jsonschema import validate as validate_json_schema
from supply.agent import SYSTEM
from supply.ir import IR
from supply.streaming import stream_complete
from supply.llm import append_jsonl,parse_json
ROOT=Path(__file__).resolve().parents[1]
async def main(args):
    rows=[json.loads(x) for x in (ROOT/"data/test120.jsonl").read_text(encoding="utf-8").splitlines()]
    cases=[c for kind in ("S1","S2","S3") for c in [r for r in rows if r["category"]==kind][:10]]
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    for mode in ("standard","guided"):
        path=out/f"E4_{args.cache}_{mode}_stream.jsonl";records=[]
        for c in cases:
            if Path(os.getenv("STOP_FILE","/root/autodl-tmp/dual-agent-run/STOP_REQUESTED")).exists():break
            start=time.perf_counter()
            try:
                r=await stream_complete(SYSTEM,c["question"],schema=IR.model_json_schema() if mode=="guided" else None)
                try:
                    parsed=parse_json(r["text"]);validate_json_schema(parsed,IR.model_json_schema());IR.model_validate(parsed);valid=True
                except Exception:valid=False
                record={"id":c["id"],"cache":args.cache,"mode":mode,"schema_valid":valid,**r}
            except Exception as exc:record={"id":c["id"],"schema_valid":False,"error":type(exc).__name__,"latency_ms":(time.perf_counter()-start)*1000}
            append_jsonl(path,record);records.append(record)
        ttft=[r["ttft_ms"] for r in records if r.get("ttft_ms") is not None]
        summary={"n":len(records),"schema_invalid_rate":sum(not r["schema_valid"] for r in records)/max(1,len(records)),
            "ttft_p50_ms":float(np.median(ttft)) if ttft else None,"ttft_p95_ms":float(np.percentile(ttft,95)) if ttft else None,
            "latency_p95_ms":float(np.percentile([r["latency_ms"] for r in records],95)) if records else None,
            "aggregate_output_tokens_per_second":sum(r.get("usage",{}).get("completion_tokens",0) for r in records)/(sum(r["latency_ms"] for r in records)/1000) if records else None,
            "cache_state":args.cache,"scope":"sequential warm service, same common system prefix, time-to-first nonempty SSE content; not browser page load"}
        path.with_suffix(".summary.json").write_text(json.dumps(summary,indent=2));print(json.dumps(summary),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--cache",choices=["off","on"],required=True);p.add_argument("--output",required=True);asyncio.run(main(p.parse_args()))

