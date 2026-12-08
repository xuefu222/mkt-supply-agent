"""Deterministic dual MILP compiler and independent numeric verifier."""

import time
import numpy as np
from scipy.optimize import milp, Bounds, LinearConstraint
from .ir import IR


def solve(ir, backend="highs", time_limit=10, diagnose=False):
    if backend not in ("highs", "gurobi"):
        raise ValueError("backend must be highs or gurobi")
    ir = IR.model_validate(ir)
    started = time.perf_counter()
    names = [v.name for v in ir.variables]
    objective = np.array([ir.objective.get(n, 0) for n in names])
    sign = 1 if ir.objective_sense == "min" else -1
    A = np.array([[c.coefficients.get(n, 0) for n in names] for c in ir.constraints])
    low = np.array(
        [c.rhs if c.sense in (">=", "=") else -np.inf for c in ir.constraints]
    )
    high = np.array(
        [c.rhs if c.sense in ("<=", "=") else np.inf for c in ir.constraints]
    )
    lower = np.array([v.lower for v in ir.variables])
    upper = np.array([v.upper if v.upper is not None else np.inf for v in ir.variables])
    native_conflict = None
    if backend == "gurobi":
        import gurobipy as gp

        with gp.Env(empty=True) as env:
            env.setParam("OutputFlag", 0)
            env.start()
            with gp.Model(env=env) as model:
                model.Params.TimeLimit = time_limit
                x = model.addMVar(
                    len(names),
                    lb=lower,
                    ub=upper,
                    vtype=[
                        gp.GRB.INTEGER if v.integer else gp.GRB.CONTINUOUS
                        for v in ir.variables
                    ],
                )
                model.setObjective(sign * objective @ x, gp.GRB.MINIMIZE)
                for i, c in enumerate(ir.constraints):
                    expr = A[i] @ x
                    if c.sense == "<=":
                        model.addConstr(expr <= c.rhs, name=c.id)
                    elif c.sense == ">=":
                        model.addConstr(expr >= c.rhs, name=c.id)
                    else:
                        model.addConstr(expr == c.rhs, name=c.id)
                model.optimize()
                status = (
                    "optimal"
                    if model.Status == gp.GRB.OPTIMAL
                    else "infeasible"
                    if model.Status == gp.GRB.INFEASIBLE
                    else "limit"
                )
                values = dict(zip(names, map(float, x.X))) if model.SolCount else None
                gap = float(model.MIPGap) if model.SolCount and model.IsMIP else None
                if status == "infeasible" and diagnose:
                    model.computeIIS()
                    native_conflict = {
                        "status": "irreducible"
                        if model.IISMinimal
                        else "infeasible_subset",
                        "constraint_ids": [
                            c.ConstrName for c in model.getConstrs() if c.IISConstr
                        ],
                        "variable_bounds": [
                            {
                                "name": name,
                                "lower": bool(v.IISLB),
                                "upper": bool(v.IISUB),
                            }
                            for name, v in zip(names, model.getVars())
                            if v.IISLB or v.IISUB
                        ],
                        "method": "gurobi_computeIIS",
                        "minimum_cardinality_claimed": False,
                    }
    else:
        r = milp(
            sign * objective,
            integrality=[int(v.integer) for v in ir.variables],
            bounds=Bounds(lower, upper),
            constraints=LinearConstraint(A, low, high),
            options={"time_limit": time_limit, "mip_rel_gap": 1e-8},
        )
        status = {
            0: "optimal",
            1: "limit",
            2: "infeasible",
            3: "unbounded",
            4: "error",
        }.get(r.status, "error")
        values = dict(zip(names, map(float, r.x))) if r.x is not None else None
        gap = float(r.mip_gap) if getattr(r, "mip_gap", None) is not None else None
    return {
        "status": status,
        "values": values,
        "objective": sum(ir.objective.get(n, 0) * v for n, v in values.items())
        if values
        else None,
        "solver_gap": gap,
        "backend": backend,
        "latency_ms": (time.perf_counter() - started) * 1000,
        "native_conflict": native_conflict,
    }


def verify(ir, values, tolerance=1e-5):
    """Scalar arithmetic verifier, independent of SciPy's matrix compiler."""
    ir = IR.model_validate(ir)
    if values is None:
        return {
            "passed": False,
            "violations": ["missing_solution"],
            "checks": [],
            "objective": None,
        }
    checks = []
    for v in ir.variables:
        x = values.get(v.name)
        good = (
            x is not None
            and np.isfinite(x)
            and x >= v.lower - tolerance
            and (v.upper is None or x <= v.upper + tolerance)
            and (not v.integer or abs(x - round(x)) <= tolerance)
        )
        checks.append({"id": "bound:" + v.name, "passed": bool(good)})
    for row in ir.constraints:
        lhs = sum(coef * values.get(name, 0) for name, coef in row.coefficients.items())
        good = (
            lhs <= row.rhs + tolerance
            if row.sense == "<="
            else lhs >= row.rhs - tolerance
            if row.sense == ">="
            else abs(lhs - row.rhs) <= tolerance
        )
        checks.append({"id": row.id, "lhs": lhs, "rhs": row.rhs, "passed": bool(good)})
    return {
        "passed": all(r["passed"] for r in checks),
        "violations": [r["id"] for r in checks if not r["passed"]],
        "checks": checks,
        "objective": sum(
            coef * values.get(name, 0) for name, coef in ir.objective.items()
        ),
    }


def conflict(ir, backend="highs"):
    """Deletion-filter irreducible infeasible subset, not minimum-cardinality IIS."""
    ir = IR.model_validate(ir)
    if backend == "gurobi":
        result = solve(ir, backend="gurobi", diagnose=True)
        return result["native_conflict"] or {
            "status": "not_infeasible",
            "constraint_ids": [],
        }
    if solve(ir)["status"] != "infeasible":
        return {"status": "not_infeasible", "constraint_ids": []}
    active = list(ir.constraints)
    for row in list(active):
        trial = [c for c in active if c.id != row.id]
        if not trial:
            continue
        candidate = ir.model_copy(update={"constraints": trial})
        if solve(candidate)["status"] == "infeasible":
            active = trial
    return {
        "status": "irreducible",
        "constraint_ids": [c.id for c in active],
        "method": "deletion_filter",
    }


def relax(ir, ids, percentage=0.25):
    """Explicit user-approved RHS relaxation; constraints are never silently discarded."""
    ir = IR.model_validate(ir)
    if not np.isfinite(percentage) or not 0 < percentage <= 2:
        raise ValueError("percentage must be finite and in (0, 2]")
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("Select at least one distinct constraint ID")
    constraints = {c.id: c for c in ir.constraints}
    if set(ids) - constraints.keys():
        raise ValueError("Unknown constraint ID")
    if any(constraints[cid].sense == "=" for cid in ids):
        raise ValueError(
            "Equality constraints require explicit interval bounds; automatic relaxation is unsupported"
        )
    changed = ir.model_copy(deep=True)
    for c in changed.constraints:
        if c.id in ids:
            if c.sense == "<=":
                c.rhs += max(1, abs(c.rhs) * percentage)
            elif c.sense == ">=":
                c.rhs -= max(1, abs(c.rhs) * percentage)
    return changed


def constraint_f1(predicted, truth):
    """Coefficient-sensitive semantic coverage, invariant to constraint labels."""

    def key(c):
        return (
            tuple(sorted((n, v) for n, v in c.coefficients.items() if abs(v) > 1e-12)),
            c.sense,
            round(c.rhs, 6),
        )

    a = {key(c) for c in IR.model_validate(predicted).constraints}
    b = {key(c) for c in IR.model_validate(truth).constraints}
    return 2 * len(a & b) / (len(a) + len(b)) if a or b else 1.0
