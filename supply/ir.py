"""Typed linear/integer optimization IR; no executable code from model output."""

from typing import Literal
from pydantic import BaseModel, Field, ConfigDict, model_validator


class Variable(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(pattern=r"^[a-zA-Z][a-zA-Z0-9_]{0,50}$")
    lower: float = Field(default=0, allow_inf_nan=False)
    upper: float | None = Field(default=None, allow_inf_nan=False)
    integer: bool = True


class Constraint(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(min_length=1, max_length=80)
    coefficients: dict[str, float]
    sense: Literal["<=", ">=", "="]
    rhs: float = Field(allow_inf_nan=False)


class IR(BaseModel):
    model_config = ConfigDict(extra="forbid")
    objective_sense: Literal["min", "max"] = "min"
    variables: list[Variable] = Field(min_length=1, max_length=150)
    objective: dict[str, float]
    constraints: list[Constraint] = Field(min_length=1, max_length=300)

    @model_validator(mode="after")
    def validate_references(self):
        import math

        names = [v.name for v in self.variables]
        if len(set(names)) != len(names):
            raise ValueError("duplicate variable")
        ids = [c.id for c in self.constraints]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate constraint id")
        for row in [self.objective] + [c.coefficients for c in self.constraints]:
            if not set(row) <= set(names):
                raise ValueError("unknown variable reference")
            if not all(math.isfinite(v) for v in row.values()):
                raise ValueError("nonfinite coefficient")
        for v in self.variables:
            if v.upper is not None and v.lower > v.upper:
                raise ValueError("variable bounds conflict")
        return self
