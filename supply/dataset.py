"""Seeded, explicitly synthetic business tasks with solver-verified ground truth."""
import hashlib,json,random,sqlite3
from pathlib import Path
from .ir import IR
from .solver import solve,conflict

ROOT=Path(__file__).resolve().parents[1]
def make_task(kind,index,seed=20261206,split="test"):
    rng=random.Random(seed*100000+index)
    variables=[];objective={};constraints=[];facts=[]
    n=3 if kind!="S2" else 4
    if kind in ("S1","S4"):
        budget=0
        for j in range(n):
            name=f"x{j}";need=rng.randint(4,20);cost=rng.randint(8,30);cap=need+rng.randint(5,15)
            variables.append({"name":name,"lower":0,"upper":cap,"integer":True})
            objective[name]=cost
            constraints.append({"id":f"demand_{j}","coefficients":{name:1},"sense":">=","rhs":need})
            facts.append(f"SKU{j}用变量{name}表示补货件数，采购单价{cost}元，最低补货{need}件，上限{cap}件")
            budget+=cost*need
        bound=budget+rng.randint(40,150) if kind=="S1" else budget-rng.randint(15,40)
        constraints.append({"id":"budget","coefficients":objective.copy(),"sense":"<=","rhs":bound})
        facts.append(f"总采购预算{bound}元；最小化采购总成本。")
        sense="min"
    elif kind=="S2":
        supply=[rng.randint(18,30) for _ in range(2)]
        demands=[rng.randint(8,16) for _ in range(2)]
        for a in range(2):
            for b in range(2):
                name=f"x{a}{b}";cost=rng.randint(2,12);cap=rng.randint(17,24)
                variables.append({"name":name,"lower":0,"upper":cap,"integer":True})
                objective[name]=cost
                facts.append(f"源仓{a}到目的仓{b}每件费用{cost}元，线路容量{cap}件，变量{name}")
        for a,s in enumerate(supply):
            constraints.append({"id":f"supply_{a}","coefficients":{f"x{a}{b}":1 for b in range(2)},"sense":"<=","rhs":s})
        for b,d in enumerate(demands):
            constraints.append({"id":f"need_{b}","coefficients":{f"x{a}{b}":1 for a in range(2)},"sense":">=","rhs":d})
        facts.append(f"源仓供给上限分别{supply}；目的仓需求至少分别{demands}；最小化调拨成本。")
        sense="min"
    else:
        costs={};category={}
        for j in range(6):
            name=f"x{j}";cost=rng.randint(8,25);gain=rng.randint(25,70)
            variables.append({"name":name,"lower":0,"upper":1,"integer":True})
            objective[name]=gain;costs[name]=cost
            facts.append(f"营销活动{j}是否投放用{name}(0或1)，花费{cost}元，收益{gain}元")
        bound=sum(sorted(costs.values())[:3])+5
        constraints=[{"id":"budget","coefficients":costs,"sense":"<=","rhs":bound},
                     {"id":"mutex","coefficients":{"x0":1,"x1":1},"sense":"<=","rhs":1},
                     {"id":"coverage","coefficients":{"x2":1,"x3":1},"sense":">=","rhs":1}]
        facts.append(f"总预算{bound}元；活动0与1互斥；活动2与3至少选一项；最大化总收益。")
        sense="max"
    ir=IR.model_validate({"objective_sense":sense,"variables":variables,"objective":objective,"constraints":constraints}).model_dump()
    # Query contains all requirements but never embeds the gold IR or solver solution.
    question="请建立整数优化模型。所有变量非负整数。"+"；".join(facts)
    return {"id":f"{split}-{kind}-{index:05d}","category":kind,"split":split,"question":question,"reference_ir":ir,"generator_seed":seed,"instance_seed":index,"source":"synthetic_business_simulator"}

def write_jsonl(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text("".join(json.dumps(r,ensure_ascii=False,separators=(",",":"))+"\n" for r in rows),encoding="utf8")

def build():
    test=[];offset=0
    for kind,count in (("S1",30),("S2",35),("S3",35),("S4",20)):
        for i in range(count):
            row=make_task(kind,100000+offset+i)
            row["reference_solution"]=solve(row["reference_ir"])
            if kind=="S4":
                assert row["reference_solution"]["status"]=="infeasible"
                row["gold_conflict"]=conflict(row["reference_ir"])["constraint_ids"]
            else:assert row["reference_solution"]["status"]=="optimal"
            test.append(row)
        offset+=count
    holdout=[make_task(("S1","S2","S3")[i%3],200000+i,split="holdout") for i in range(25)]
    for row in holdout:row["reference_solution"]=solve(row["reference_ir"])
    train=[make_task(("S1","S2","S3")[i%3],i,split="train" if i<9000 else "valid") for i in range(10000)]
    for split,rows in (("test120",test),("holdout25",holdout),("train9000",train[:9000]),("valid1000",train[9000:])):
        write_jsonl(ROOT/"data"/(split+".jsonl"),rows)
    manifest={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/"data").glob("*.jsonl")}
    (ROOT/"data/manifest.json").write_text(json.dumps({"files":manifest,"source":"seeded synthetic; no company production data","split_rule":"disjoint numeric instance seeds; shared task families, NOT out-of-distribution generalization"},indent=2),encoding="utf8")
    db=sqlite3.connect(ROOT/"data/business.sqlite")
    db.execute("CREATE TABLE IF NOT EXISTS scenarios(id TEXT PRIMARY KEY, category TEXT, requirements TEXT)")
    db.executemany("INSERT OR REPLACE INTO scenarios VALUES(?,?,?)",[(r["id"],r["category"],r["question"]) for r in test])
    db.commit();db.close()
    return {"test":len(test),"train":9000,"valid":1000,"holdout":25}
if __name__=="__main__":print(build())

