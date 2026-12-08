from copy import deepcopy
from evaluation.canonical_audit import equivalent
def example():
    return {"variables":[{"name":n,"lower":0,"upper":10,"integer":True} for n in ("x","y")],"objective":{"x":1,"y":1},"objective_sense":"min",
        "constraints":[{"id":"dx","coefficients":{"x":1},"sense":">=","rhs":3},{"id":"dy","coefficients":{"y":1},"sense":">=","rhs":2},{"id":"budget","coefficients":{"x":1,"y":1},"sense":"<=","rhs":4}]}
def test_bound_encoding_and_positive_scaling_are_equivalent():
    a=example();b=deepcopy(a);b["variables"][0]["lower"]=3;b["variables"][1]["lower"]=2
    b["constraints"]=[{"id":"b","coefficients":{"x":2,"y":2},"sense":"<=","rhs":8}]
    b["objective"]={"x":2,"y":2}
    assert equivalent(a,b)
def test_different_budget_and_missing_demand_are_not_equivalent():
    a=example();b=deepcopy(a);b["constraints"][-1]["rhs"]=5
    assert not equivalent(a,b)
    b=deepcopy(a);b["constraints"].pop(0)
    assert not equivalent(a,b)
def test_wrong_objective_direction_and_domain_are_rejected():
    a=example();b=deepcopy(a);b["objective_sense"]="max"
    assert not equivalent(a,b)
    b=deepcopy(a);b["variables"][0]["integer"]=False
    assert not equivalent(a,b)

