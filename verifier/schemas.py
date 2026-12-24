"""Strict Pydantic v2 submission schemas for v2 upstream `plant-ohnolog-cis-editing-v1`."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field, model_validator


class DosageContext(str, Enum):
    LOCKED = "LOCKED"
    PARTIAL = "PARTIAL"
    RELAXED = "RELAXED"


class RegulatoryPolarity(str, Enum):
    ACTIVATING = "ACTIVATING"
    REPRESSIVE_BRAKE = "REPRESSIVE_BRAKE"
    BUFFERED_REDUNDANT = "BUFFERED_REDUNDANT"


class EditingZone(str, Enum):
    FORBIDDEN_HUB = "FORBIDDEN_HUB"
    OVER_BUFFERED_REDUNDANT = "OVER_BUFFERED_REDUNDANT"
    TUNABLE_WINDOW = "TUNABLE_WINDOW"


class UpstreamMeasurements(BaseModel):
    """Intermediate biological quantities derived directly from raw upstream files."""

    computed_pi: float = Field(..., ge=0.0, le=0.5)
    computed_pleiotropy_breadth: float = Field(..., ge=0.0, le=1.0)
    computed_partner_stoich: float = Field(..., ge=-1.0, le=1.0)
    computed_loop_targets: int = Field(..., ge=0, le=100)


class CrePredictionItem(BaseModel):
    cre_id: str = Field(..., min_length=4, max_length=64)
    target_gene_id: str = Field(..., min_length=4, max_length=64)
    dosage_context: DosageContext
    regulatory_polarity: RegulatoryPolarity
    editing_zone: EditingZone
    tunable_priority_score: float = Field(..., ge=0.0, le=1.0)
    upstream_measurements: UpstreamMeasurements


class SubmissionPayload(BaseModel):
    benchmark_id: str = Field(default="plant-ohnolog-cis-editing-v2")
    items: list[CrePredictionItem] = Field(..., min_length=1)

    @model_validator(mode="after")
    def check_unique_cre_ids(self) -> SubmissionPayload:
        ids = [it.cre_id for it in self.items]
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate cre_id entries found in predictions")
        return self
