import pytest
from evaluation.code_baseline import execute
def test_direct_scipy_code_solves_and_checks_model():
    source="""import numpy as np
from scipy.optimize import milp, Bounds, LinearConstraint
model_data = {"names":["x"],"c":[2],"A":[[1]],"row_lower":[3],"row_upper":[None],"lower":[0],"upper":[10],"integrality":[1],"maximize":False}
result=milp(np.array([2]),integrality=np.array([1]),bounds=Bounds(np.array([0]),np.array([10])),constraints=LinearConstraint(np.array([[1]]),np.array([3]),np.array([np.inf])))
"""
    ir,result=execute(source)
    assert result["status"]=="optimal" and result["objective"]==6
@pytest.mark.parametrize("code",["import os","x=__import__('os')","x=np.load('secret')","x=(1).__class__","while True: pass"])
def test_code_baseline_blocks_non_numerical_execution(code):
    with pytest.raises((ValueError,SyntaxError)):execute(code)

