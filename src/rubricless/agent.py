"""One YAML (or JSON) file per agent: what it does and what it may answer."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Literal, Union

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator


class Gate(BaseModel):
    """When a candidate may replace production. Decide it before you see results."""
    model_config = ConfigDict(frozen=True, extra="forbid")

    max_worse: float = Field(default=0.02, gt=0, lt=1)  # tolerated increase of the error rate (or mean cost)
    alpha: float = Field(default=0.05, gt=0, lt=1)      # chance of a wrong verdict, shared by all candidates
    costs: dict[str, dict[str, float]] = {}             # right label -> wrong answer -> cost; every other mistake costs 1


class AgentSpec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    agent: str = Field(min_length=1)
    description: str = Field(min_length=1)
    # labels, or labels with a short description each, or "text" when there is no single right answer
    output: Union[Literal["text"], list[str], dict[str, str]]
    principles: list[str] = []
    gate: Gate = Gate()

    @field_validator("output")
    @classmethod
    def _labels(cls, v):
        if v != "text":
            if len(v) < 2 or len({x.strip().lower() for x in v}) < len(v) or not all(x.strip() for x in v):
                raise ValueError("needs at least two different, non-empty labels, or the word text")
        return v

    @model_validator(mode="after")
    def _costs_name_labels(self) -> "AgentSpec":
        for right, row in self.gate.costs.items():
            for wrong, cost in row.items():
                if right not in self.labels or wrong not in self.labels or right == wrong or not 0 <= cost < 1000:
                    raise ValueError(f"gate.costs: {right} -> {wrong}: {cost} needs two different labels and a cost of 0 or more")
        return self

    @property
    def labels(self) -> dict[str, str]:
        """label -> description (may be empty). Empty for free text."""
        if self.output == "text":
            return {}
        return dict(self.output) if isinstance(self.output, dict) else {x: "" for x in self.output}


def load_agent(path: str | Path) -> AgentSpec:
    path = Path(path)
    text = path.read_text(encoding="utf-8-sig")
    try:
        if path.suffix.lower() == ".json":
            data = json.loads(text)
        else:
            try:
                import yaml
            except ImportError:
                raise ValueError("reading YAML needs PyYAML: pip install 'rubricless[yaml]' (or write the file as .json)") from None
            try:
                data = yaml.safe_load(text)
            except yaml.YAMLError as e:
                raise ValueError(str(e)) from None
        return AgentSpec.model_validate(data)
    except ValidationError as e:
        problems = "; ".join(f"{'.'.join(map(str, x['loc'][:2])) or 'file'}: {x['msg']}" for x in e.errors())
        hint = " (YAML reads yes, no, on, off and numbers as other types: put such labels in quotes)" if "string" in problems else ""
        raise ValueError(f"{path}: {problems}{hint}") from None
    except ValueError as e:
        raise ValueError(f"{path}: {e}") from None
