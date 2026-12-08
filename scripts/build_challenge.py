"""Unseen-size business challenge, frozen separately from template-matched primary benchmark."""
import random,json,hashlib
from pathlib import Path
from supply.solver import solve,verify
ROOT=Path(__file__).resolve().parents[1]
def make(kind,i):
    rng=random.Random(2026120600+i);variables=[];objective={};constraints=[];facts=[]
    def var(name,upper,integer=True):variables.append({"name":name,"lower":0,"upper":upper,"integer":integer})
    def row(id,coef,sense,rhs):constraints.append({"id":id,"coefficients":coef,"sense":sense,"rhs":rhs})
    if kind=="larger_inventory":
        costs={};budget=0
        for j in range(6):
            need=rng.randint(8,25);cost=rng.randint(8,20);fixed=rng.randint(10,30);moq=rng.randint(3,7);cap=need+10;penalty=cost*rng.randint(2,4)
            var(f"x{j}",cap);var(f"s{j}",need);var(f"z{j}",1)
            objective.update({f"x{j}":cost,f"s{j}":penalty,f"z{j}":fixed});costs.update({f"x{j}":cost,f"z{j}":fixed})
            row(f"cover{j}",{f"x{j}":1,f"s{j}":1},">=",need)
            row(f"moq{j}",{f"x{j}":1,f"z{j}":-moq},">=",0)
            row(f"activate{j}",{f"x{j}":1,f"z{j}":-cap},"<=",0)
            budget+=cost*need+fixed
            facts.append(f"SKU{j}:补货x{j}上限{cap}，缺货s{j}上限{need}，开单标志z{j}是0/1。需求{need}，x{j}+s{j}至少满足需求；补货须在开单时进行，开单最小采购量{moq}。单价{cost}，开单固定费用{fixed}，每件缺货损失{penalty}。")
        budget=int(budget*.65);row("budget",costs,"<=",budget)
        facts.append(f"采购加开单费用预算{budget}元（缺货损失不占采购预算）。最小化采购、开单、缺货损失总和。");sense="min"
    elif kind=="larger_transport":
        demands=[rng.randint(18,30) for _ in range(3)];supplies=[45,45,45]
        for a in range(3):
            for b in range(3):
                name=f"x{a}{b}";cap=demands[b]+8 if a==b else rng.randint(0,25);cost=rng.randint(2,15)
                var(name,cap);objective[name]=cost
                facts.append(f"仓{a}到门店{b}运输量用{name}，每件运费{cost}，路线容量{cap}。")
        for a in range(3):row(f"supply{a}",{f"x{a}{b}":1 for b in range(3)},"<=",supplies[a])
        for b in range(3):row(f"demand{b}",{f"x{a}{b}":1 for a in range(3)},"=",demands[b])
        facts.append(f"三个仓的供给分别为{supplies}，三个门店的精确需求分别为{demands}。最小化运费，所有运输量均非负整数。");sense="min"
    else:
        costs={};min_budget=0
        for channel in range(4):
            base=rng.randint(15,30);gain=rng.randint(30,60);min_budget+=base
            choices={}
            for level in range(3):
                j=channel*3+level;cost=base*(level+1);benefit=round(gain*(1,1.65,2.1)[level])
                var(f"y{j}",1);costs[f"y{j}"]=cost;objective[f"y{j}"]=benefit;choices[f"y{j}"]=1
                facts.append(f"渠道{channel}档位{level}选择变量y{j}为0/1，成本{cost}、总收益{benefit}。")
            row(f"one_level{channel}",choices,"=",1)
        budget=min_budget+rng.randint(40,90);row("budget",costs,"<=",budget)
        facts.append(f"每个渠道必须且只能选择一个档位，总预算{budget}。最大化收益。");sense="max"
    ir={"variables":variables,"objective":objective,"objective_sense":sense,"constraints":constraints};solution=solve(ir)
    if solution["status"]!="optimal" or not verify(ir,solution["values"])["passed"]:raise ValueError("challenge oracle")
    return {"id":f"challenge-{i:02}","split":"challenge","category":kind,"question":"建立整数线性规划，使用指定变量名。"+"".join(facts),
        "reference_ir":ir,"reference_solution":solution,"source":"seeded unseen-size synthetic challenge"}
def main():
    rows=[make(kind,10*k+i) for k,kind in enumerate(("larger_inventory","larger_transport","larger_promotion")) for i in range(10)]
    path=ROOT/"data/challenge30.jsonl";path.write_text("\n".join(json.dumps(r,ensure_ascii=False) for r in rows)+"\n",encoding="utf8")
    manifest={"n":30,"sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"sizes":{"inventory_variables":18,"transport_variables":9,"promotion_variables":12},
        "scope":"unseen dimension and inventory fixed-order-cost/shortage structure; not used for training or selecting prompts"}
    (ROOT/"data/challenge_manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf8");print(json.dumps(manifest))
if __name__=="__main__":main()

