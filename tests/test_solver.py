import pytest
from supply.dataset import make_task
from supply.ir import IR
from supply.solver import solve,verify,conflict,relax
@pytest.mark.parametrize("kind",["S1","S2","S3"])
def test_numeric_solver_independent_verification(kind):
    task=make_task(kind,13)
    result=solve(task["reference_ir"])
    assert result["status"]=="optimal"
    assert verify(task["reference_ir"],result["values"])["passed"]
def test_conflict_irreducible_and_relaxation():
    ir=IR.model_validate(make_task("S4",4)["reference_ir"])
    ids=conflict(ir)["constraint_ids"]
    assert ids and "budget" in ids
    sub=ir.model_copy(update={"constraints":[c for c in ir.constraints if c.id in ids]})
    for c in sub.constraints:
        trial=sub.model_copy(update={"constraints":[a for a in sub.constraints if a.id!=c.id]})
        if trial.constraints:assert solve(trial)["status"]!="infeasible"
    assert solve(relax(ir,["budget"],1))["status"]=="optimal"
def test_violation_not_silently_accepted():
    ir=make_task("S1",4)["reference_ir"]
    assert not verify(ir,{v["name"]:0 for v in ir["variables"]})["passed"]
def test_unknown_reference_rejected():
    ir=make_task("S1",4)["reference_ir"]
    ir["objective"]["unknown"]=1
    with pytest.raises(ValueError):IR.model_validate(ir)

