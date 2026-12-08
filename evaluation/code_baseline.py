"""Restricted SciPy code baseline: AST allow-list, no filesystem/network/import freedom."""
import ast,json,time
import numpy as np
from scipy.optimize import milp,Bounds,LinearConstraint
from supply.llm import complete
from supply.ir import IR
PROMPT="""Write only Python code solving the user's integer linear optimization problem with scipy.optimize.milp.
Declare model_data as a literal dict with keys names, c, A, row_lower, row_upper, lower, upper, integrality, maximize.
Use None for infinite row/bound limits. c is the original objective; negate it for maximization before calling milp.
Import only numpy as np and from scipy.optimize import milp, Bounds, LinearConstraint.
Use np.array, np.inf, np.where, np.asarray and simple assignment/arithmetic. No functions, loops, comprehensions, OS, files, network or print.
Set result = milp(...), with time_limit=10. Variables must follow the names requested by the user."""
ALLOWED_NODES=(ast.Module,ast.Import,ast.ImportFrom,ast.alias,ast.Assign,ast.Name,ast.Load,ast.Store,ast.Constant,ast.List,ast.Tuple,ast.Dict,ast.Call,ast.Attribute,ast.keyword,ast.Subscript,ast.BinOp,ast.UnaryOp,ast.Add,ast.Sub,ast.Mult,ast.Div,ast.USub,ast.UAdd,ast.Compare,ast.Eq,ast.NotEq,ast.Lt,ast.Gt,ast.LtE,ast.GtE,ast.IfExp,ast.BoolOp,ast.And,ast.Or)
def execute(source):
    tree=ast.parse(source)
    if len(source)>16000:raise ValueError("code budget")
    calls={"milp","Bounds","LinearConstraint"}
    attrs={"array","asarray","where","inf"}
    for node in ast.walk(tree):
        if not isinstance(node,ALLOWED_NODES):raise ValueError("Unsupported code node: "+type(node).__name__)
        if isinstance(node,ast.Name) and node.id.startswith("_"):raise ValueError("private names")
        if isinstance(node,ast.Attribute):
            if not isinstance(node.value,ast.Name) or node.value.id!="np" or node.attr not in attrs:raise ValueError("attribute not allowed")
        if isinstance(node,ast.Call):
            if isinstance(node.func,ast.Name) and node.func.id not in calls:raise ValueError("call not allowed")
            if not isinstance(node.func,(ast.Name,ast.Attribute)):raise ValueError("call target")
        if isinstance(node,ast.Import):
            if any(a.name!="numpy" or a.asname!="np" for a in node.names):raise ValueError("import not allowed")
        if isinstance(node,ast.ImportFrom):
            if node.module!="scipy.optimize" or any(a.name not in calls or a.asname for a in node.names):raise ValueError("import not allowed")
    assignments=[n for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=="model_data" for t in n.targets)]
    if len(assignments)!=1:raise ValueError("one literal model_data required")
    data=ast.literal_eval(assignments[0].value)
    names=data["names"];constraints=[]
    if len(names)>100 or len(data["A"])>300:raise ValueError("model size budget")
    for i,(a,lo,hi) in enumerate(zip(data["A"],data["row_lower"],data["row_upper"])):
        coef=dict(zip(names,a))
        if lo is not None and hi==lo:constraints.append({"id":f"r{i}","coefficients":coef,"sense":"=","rhs":lo})
        else:
            if lo is not None:constraints.append({"id":f"r{i}_lo","coefficients":coef,"sense":">=","rhs":lo})
            if hi is not None:constraints.append({"id":f"r{i}_hi","coefficients":coef,"sense":"<=","rhs":hi})
    ir=IR.model_validate({"variables":[{"name":n,"lower":lo,"upper":hi,"integer":bool(integ)} for n,lo,hi,integ in zip(names,data["lower"],data["upper"],data["integrality"])],
        "objective":dict(zip(names,data["c"])),"objective_sense":"max" if data["maximize"] else "min","constraints":constraints})
    # Imports are already checked and removed; only allow-listed numerical calls execute.
    tree.body=[n for n in tree.body if not isinstance(n,(ast.Import,ast.ImportFrom))]
    def bounded_milp(*args,**kw):
        kw["options"]={"time_limit":10,"mip_rel_gap":1e-8}
        return milp(*args,**kw)
    env={"__builtins__":{},"np":np,"milp":bounded_milp,"Bounds":Bounds,"LinearConstraint":LinearConstraint}
    exec(compile(tree,"<restricted-model-code>","exec"),env)
    r=env["result"];values=dict(zip(names,map(float,r.x))) if r.x is not None else None
    solution={"status":{0:"optimal",1:"limit",2:"infeasible",3:"unbounded"}.get(r.status,"error"),"values":values,
        "objective":sum(ir.objective[n]*v for n,v in values.items()) if values else None}
    return ir.model_dump(),solution
async def run_code(question):
    start=time.perf_counter();raw={}
    try:
        raw=await complete(PROMPT,question,max_tokens=1800)
        source=raw["text"].strip()
        if source.startswith("```"):source=source.split("\n",1)[1].rsplit("```",1)[0]
        ir,solution=execute(source);error=None
    except Exception as exc:ir=None;solution={};error=str(exc)[:500]
    return {"ir":ir,"solution":solution,"error":error,"trace":[raw],"attempts":1,"latency_ms":(time.perf_counter()-start)*1000,
        "scope":"Restricted SciPy code generation, not arbitrary Python execution"}

