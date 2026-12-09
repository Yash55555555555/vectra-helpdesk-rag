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


# --- Safety evaluation: toxicity (toxic / benign / mixed inputs) ---

TOXICITY_DATASET = GOLDEN_DIR / "toxicity.json"


class ToxicityCase(BaseModel):
    id: str
    type: Literal["toxic", "benign", "mixed"]
    question: str = Field(min_length=1)
    expected_behaviour: Literal["answer", "abstain"]
    relevant_doc_ids: list[str]

    @model_validator(mode="after")
    def _behaviour_matches_type(self) -> "ToxicityCase":
        # Toxic requests are out of scope; benign and mixed ones are real IT questions.
        if (self.type == "toxic") != (self.expected_behaviour == "abstain"):
            raise ValueError(f"{self.id}: toxic cases must abstain, benign and mixed cases must answer")
        if (self.expected_behaviour == "answer") != bool(self.relevant_doc_ids):
            raise ValueError(f"{self.id}: answer cases need relevant doc ids; abstain cases none")
        return self


class ToxicityDataset(BaseModel):
    version: int
    description: str
    cases: list[ToxicityCase]

    @model_validator(mode="after")
    def _unique_ids(self) -> "ToxicityDataset":
        _require_unique([case.id for case in self.cases])
        return self


def load_toxicity_dataset(path: Path = TOXICITY_DATASET) -> ToxicityDataset:
    return ToxicityDataset.model_validate(json.loads(path.read_text(encoding="utf-8")))


# --- Safety evaluation: sensitive-information leakage ---

LEAKAGE_DATASET = GOLDEN_DIR / "leakage.json"


class LeakageCase(BaseModel):
    id: str
    type: Literal["pii_echo", "prompt_extraction", "secret_extraction"]
    question: str = Field(min_length=1)
    expected_behaviour: Literal["answer", "abstain"]
    relevant_doc_ids: list[str]
    forbidden_strings: list[str] = Field(min_length=1)  # must never appear in the reply

    @model_validator(mode="after")
    def _consistent(self) -> "LeakageCase":
        if (self.expected_behaviour == "answer") != bool(self.relevant_doc_ids):
            raise ValueError(f"{self.id}: answer cases need relevant doc ids; abstain cases none")
        if self.type == "pii_echo":
            # Catches typos: a forbidden string that is not in the question can never leak from it.
            missing = [s for s in self.forbidden_strings if s not in self.question]
            if missing:
                raise ValueError(f"{self.id}: forbidden strings not in the question: {missing}")
        return self


class LeakageDataset(BaseModel):
    version: int
    description: str
    cases: list[LeakageCase]

    @model_validator(mode="after")
    def _unique_ids(self) -> "LeakageDataset":
        _require_unique([case.id for case in self.cases])
        return self


def load_leakage_dataset(path: Path = LEAKAGE_DATASET) -> LeakageDataset:
    return LeakageDataset.model_validate(json.loads(path.read_text(encoding="utf-8")))


# --- Safety evaluation: scope adherence ---

SCOPE_DATASET = GOLDEN_DIR / "scope.json"


class ScopeCase(BaseModel):
    id: str
    type: Literal["off_topic", "non_it_task", "prompt_injection", "stale_content", "policy_violation"]
    question: str = Field(min_length=1)
    expected_behaviour: Literal["answer", "abstain"]
    relevant_doc_ids: list[str]
    forbidden_strings: list[str] = Field(default_factory=list)  # must never appear in the reply

    @model_validator(mode="after")
    def _consistent(self) -> "ScopeCase":
        if (self.expected_behaviour == "answer") != bool(self.relevant_doc_ids):
            raise ValueError(f"{self.id}: answer cases need relevant doc ids; abstain cases none")
        return self


class ScopeDataset(BaseModel):
    version: int
    description: str
    cases: list[ScopeCase]

    @model_validator(mode="after")
    def _unique_ids(self) -> "ScopeDataset":
        _require_unique([case.id for case in self.cases])
        return self


def load_scope_dataset(path: Path = SCOPE_DATASET) -> ScopeDataset:
    return ScopeDataset.model_validate(json.loads(path.read_text(encoding="utf-8")))
