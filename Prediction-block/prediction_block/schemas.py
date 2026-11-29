"""Output contract of the Prediction Block (matches the `recommendations` shape of EP_045)."""
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class Recommendation(BaseModel):
    rank: int
    action_id: str
    action_type: str
    description: str
    preference_score: float                     # softmax probability, sums to 1 over candidates
    needs_confirmation: bool = False
    confirmation_rule: Optional[str] = None     # e.g. "HR_003"
    parameters: Dict[str, Any] = Field(default_factory=dict)
    draft: Optional[str] = None                 # English message text, only for send_message
    draft_source: Optional[str] = None          # "llm" or "template_fallback" (LLM failed)
    reason: str = ""
    evidence: List[str] = Field(default_factory=list)   # SNAP.* / VAL_* / REL_* / EP_* ids


class TopAction(BaseModel):
    action_id: str
    action_type: str
    preference_score: float


class BlockedAction(BaseModel):
    action_type: str
    rule_id: str


class Refusal(BaseModel):
    refused: bool = False
    reasons: List[str] = Field(default_factory=list)
    needed_info: List[str] = Field(default_factory=list)       # missing snapshot fields that caused the refusal
    close_candidates: List[str] = Field(default_factory=list)  # top actions the model could not separate


class PredictionOutput(BaseModel):
    schema_version: str = "1.1"                 # bump when the output shape changes
    prediction_id: str
    situation_id: str
    user_id: str
    generated_at: str
    status: str                                  # "predicted" | "refused"
    recommendations: List[Recommendation] = Field(default_factory=list)
    top_predicted_action: Optional[TopAction] = None   # None when refused
    confidence: float = 0.0
    blocked_actions: List[BlockedAction] = Field(default_factory=list)
    refusal: Refusal = Field(default_factory=Refusal)
    signals_used: List[str] = Field(default_factory=list)          # -> decision_context.signals_used
    episodic_memories_used: List[str] = Field(default_factory=list)  # -> decision_context.episodic_memories_used
    memory_entries_used: List[str] = Field(default_factory=list)
    missing_information: List[str] = Field(default_factory=list)
    debug: Dict[str, Any] = Field(default_factory=dict)