"""Golden dataset schema and loader."""

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator

DEFAULT_DATASET = Path(__file__).resolve().parent.parent / "golden-dataset" / "retrieval.json"


class GoldenCase(BaseModel):
    id: str
    category: Literal["answerable", "out_of_scope"]
    tags: list[str] = Field(default_factory=list)
    question: str = Field(min_length=1)
    relevant_doc_ids: list[str]
    required_facts: list[str]
    expected_output: str = Field(min_length=1)

    @model_validator(mode="after")
    def _labels_match_category(self) -> "GoldenCase":
        answerable = self.category == "answerable"
        if answerable != bool(self.relevant_doc_ids) or answerable != bool(self.required_facts):
            raise ValueError(f"{self.id}: answerable cases need doc ids and facts; out_of_scope cases none")
        return self


class GoldenDataset(BaseModel):
    version: int
    description: str
    cases: list[GoldenCase]

    @model_validator(mode="after")
    def _unique_ids(self) -> "GoldenDataset":
        ids = [case.id for case in self.cases]
        if len(ids) != len(set(ids)):
            raise ValueError("case ids must be unique")
        return self


def load_dataset(path: Path = DEFAULT_DATASET) -> GoldenDataset:
    return GoldenDataset.model_validate(json.loads(path.read_text(encoding="utf-8")))
