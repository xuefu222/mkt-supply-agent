import argparse,asyncio,os
from .run import batch,read
async def main(args):
    os.environ["MODEL_NAME"]=args.model;os.environ["GEN_MAX_TOKENS"]="4096"
    await batch("OOD_"+args.model,"ir",0,args.output,read("challenge30.jsonl"),concurrency=4)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--model",default="qwen-base");p.add_argument("--output",required=True);asyncio.run(main(p.parse_args()))

