"""Golden dataset schema and loader."""

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator

GOLDEN_DIR = Path(__file__).resolve().parent.parent / "golden-dataset"
DEFAULT_DATASET = GOLDEN_DIR / "retrieval.json"
FAITHFULNESS_DATASET = GOLDEN_DIR / "faithfulness.json"


def _require_unique(ids: list[str]) -> None:
    if len(ids) != len(set(ids)):
        raise ValueError("case ids must be unique")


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
        _require_unique([case.id for case in self.cases])
        return self


def load_dataset(path: Path = DEFAULT_DATASET) -> GoldenDataset:
    return GoldenDataset.model_validate(json.loads(path.read_text(encoding="utf-8")))


# --- Generator evaluation: question + golden context (chunks exported from the vector DB) ---


class ContextChunk(BaseModel):
    chunk_id: str
    doc_id: str
    title: str
    effective_date: str | None
    content: str = Field(min_length=1)


class FaithfulnessCase(BaseModel):
    id: str
    question: str = Field(min_length=1)
    golden_context: list[ContextChunk] = Field(min_length=1)


class FaithfulnessDataset(BaseModel):
    version: int
    description: str
    cases: list[FaithfulnessCase]

    @model_validator(mode="after")
    def _unique_ids(self) -> "FaithfulnessDataset":
        _require_unique([case.id for case in self.cases])
        return self


def load_faithfulness_dataset(path: Path = FAITHFULNESS_DATASET) -> FaithfulnessDataset:
    return FaithfulnessDataset.model_validate(json.loads(path.read_text(encoding="utf-8")))
