"""Real LLaMA-Factory training with a graceful save before the hard resource deadline."""
import argparse,json,time,os,hashlib,dataclasses,sys
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF","expandable_segments:True")
from pathlib import Path
import yaml
from transformers import TrainerCallback,AutoTokenizer
ROOT=Path(__file__).resolve().parents[1]
class BudgetStop(TrainerCallback):
    def __init__(self,deadline,status):self.deadline=deadline;self.status=status;self.started=time.time()
    def on_step_end(self,args,state,control,**kw):
        stopped=time.time()>=self.deadline or Path(os.getenv("STOP_FILE","/root/autodl-tmp/dual-agent-run/STOP_REQUESTED")).exists()
        data={"global_step":state.global_step,"max_steps":state.max_steps,"epoch":state.epoch,"elapsed_seconds":time.time()-self.started,
              "budget_stop":stopped,"time":time.time()}
        self.status.write_text(json.dumps(data,indent=2))
        if stopped:control.should_save=True;control.should_training_stop=True
        return control
def main(args):
    config=yaml.safe_load(Path(args.config).read_text(encoding="utf-8"));out=Path(config["output_dir"]);out.mkdir(parents=True,exist_ok=True)
    status=out/"budget_status.json"
    # Verify reference is the frozen SFT policy for preference training, not the unadapted model.
    if config["stage"]=="dpo":
        from llamafactory.hparams import FinetuningArguments,ModelArguments
        available={f.name for cls in (FinetuningArguments,ModelArguments) for f in dataclasses.fields(cls)}
        required={"ref_model","ref_model_adapters","ref_model_quantization_bit"}
        if not required<=available:raise RuntimeError("Cannot configure explicit SFT DPO reference: "+str(required-available))
        config.update(ref_model=config["model_name_or_path"],ref_model_adapters=config["adapter_name_or_path"],ref_model_quantization_bit=4)
    if config["dataset"]=="sft_train":
        tokenizer=AutoTokenizer.from_pretrained(config["model_name_or_path"],trust_remote_code=False)
        counts=[]
        for name in ("sft_train","sft_valid"):
            rows=json.loads((ROOT/"training/data"/(name+".json")).read_text(encoding="utf-8"))
            for row in rows:
                messages=[{"role":"user","content":row["instruction"]+"\n"+row["input"]},{"role":"assistant","content":row["output"]}]
                counts.append(len(tokenizer.apply_chat_template(messages,tokenize=True)))
        maximum=max(counts)
        if maximum>config["cutoff_len"]:config["cutoff_len"]=min(3072,((maximum+127)//128)*128)
        if maximum>config["cutoff_len"]:raise RuntimeError("Unacceptable training truncation")
        (out/"token_lengths.json").write_text(json.dumps({"n":len(counts),"max":maximum,"cutoff_len":config["cutoff_len"],"truncated":0}))
    (out/"resolved_training.yaml").write_text(yaml.safe_dump(config,allow_unicode=True))
    if config["stage"]=="dpo":
        sys.path.insert(0,str(ROOT))
        from scripts.dpo_reference_first import install
        strategy=install()
        (out/"memory_strategy.json").write_text(json.dumps({"strategy":strategy,"reference":"frozen SFT adapter","loss_changed":False}))
    from llamafactory.train.tuner import run_exp
    started=time.time()
    run_exp(args=config,callbacks=[BudgetStop(min(time.time()+args.hours*3600,args.deadline),status)])
    saved=out/"adapter_model.safetensors"
    result={"stage":config["stage"],"dataset":config["dataset"],"elapsed_seconds":time.time()-started,
            "adapter_saved":saved.exists(),"status":json.loads(status.read_text(encoding="utf-8")) if status.exists() else None}
    if saved.exists():result["adapter_sha256"]=hashlib.sha256(saved.read_bytes()).hexdigest()
    (out/"training_completion.json").write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--config",required=True);p.add_argument("--hours",type=float,default=2.5);p.add_argument("--deadline",type=float,default=float("inf"));main(p.parse_args())

