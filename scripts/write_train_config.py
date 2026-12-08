import argparse,json
from pathlib import Path
import yaml
p=argparse.ArgumentParser();p.add_argument("--stage",choices=["sft","dpo","rft"],required=True);p.add_argument("--model",required=True);p.add_argument("--output-root",required=True);args=p.parse_args()
root=Path(__file__).resolve().parents[1]
out=Path(args.output_root);out.mkdir(parents=True,exist_ok=True)
config={"model_name_or_path":args.model,"trust_remote_code":False,"stage":"dpo" if args.stage=="dpo" else "sft","do_train":True,
    "finetuning_type":"lora","lora_rank":8,"lora_alpha":16,"lora_target":"q_proj,v_proj,k_proj,o_proj",
    "dataset_dir":str(root/"training/data"),"dataset":"dpo_train" if args.stage=="dpo" else "rft_train" if args.stage=="rft" else "sft_train",
    "template":"qwen","cutoff_len":1536,"overwrite_cache":True,"preprocessing_num_workers":4,
    "output_dir":str(out/args.stage),"logging_steps":5,"save_steps":250,"save_total_limit":1,"plot_loss":True,"overwrite_output_dir":False,
    "per_device_train_batch_size":1,"gradient_accumulation_steps":8,"learning_rate":5e-5 if args.stage=="sft" else 1e-5,
    "num_train_epochs":1.0,"lr_scheduler_type":"cosine","warmup_ratio":.03,"bf16":True,
    "gradient_checkpointing":True,"ddp_timeout":180000,"report_to":"none","seed":42,
    "quantization_bit":4,"quantization_method":"bitsandbytes","flash_attn":"sdpa","optim":"adamw_torch",
    "enable_liger_kernel":False}
if args.stage=="sft":
    config.update(eval_dataset="sft_valid",do_eval=True,eval_strategy="epoch",per_device_eval_batch_size=1)
if args.stage!="sft":config["adapter_name_or_path"]=str(out/"sft")
if args.stage=="dpo":config.update(pref_beta=.1,pref_loss="sigmoid")
path=out/(args.stage+".yaml");path.write_text(yaml.safe_dump(config,allow_unicode=True),encoding="utf8")
print(path)

