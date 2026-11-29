# COPY of the action block's schema file, used only to test that our output fits it.
# If the action block's schema changes, replace this file with the new version.
# validating the required fields from the schema

from pydantic import BaseModel, ConfigDict, Field, model_validator
from typing import Any, Literal
from enum import Enum, IntEnum

class AutonomyRung(IntEnum):
    IGNORE = 1
    ACT_SILENTLY = 2
    ACT_AND_NOTIFY = 3
    ASK_FIRST_AND_ACT = 4


class ApprovalStatus(str, Enum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    EXPIRED = "expired"


class SituationSnapshot(BaseModel):
    model_config = ConfigDict(extra="allow")

    schema_version: str
    situation_id: str
    user_id: str
    timestamps: dict[str, Any]
    trigger: dict[str, Any]
    perception: dict[str, Any]
    evidence: dict[str, Any]


class EpisodicMemory(BaseModel):
    model_config = ConfigDict(
        extra="allow",
        populate_by_name=True
    )

    id: str = Field(alias="_id")
    user_id: str
    situation_id: str
    timestamp: str
    entities_involved: list[str]
    context_summary: dict[str, Any]
    outcome: dict[str, Any]
    follow_up: dict[str, Any]
    memory_impact: dict[str, Any]


class RecommendedAction(BaseModel):
    model_config = ConfigDict(extra="allow")

    rank: Literal[1, 2, 3]

    action_id: str
    action_type: str
    description: str

    parameters: dict[str, Any]

    preference_score: float = Field(ge=0.0, le=1.0)

    reason: str


class RecommendedActionBatch(BaseModel):
    situation_id: str
    recommended_actions: list[RecommendedAction]

    @model_validator(mode="after")
    def validate_ranks(self):

        if len(self.recommended_actions) != 3:
            raise ValueError("Exactly 3 recommended actions are required")

        ranks = [action.rank for action in self.recommended_actions]

        if set(ranks) != {1, 2, 3}:
            raise ValueError("Action ranks must be unique and contain 1, 2, and 3")

        self.recommended_actions.sort(key=lambda action: action.rank)

        return self


class ActionInput(BaseModel):
    model_config = ConfigDict(extra="allow")

    situation_snapshot: SituationSnapshot

    episodic_memories: list[EpisodicMemory]

    recommended_actions: list[RecommendedAction]


class PreparedAction(BaseModel):
    model_config = ConfigDict(extra="allow")

    action_id: str
    action_type: str
    parameters: dict[str, Any]

    assigned_rung: AutonomyRung
    description: str


# ---------------- FEEDBACK SCHEMAS ----------------

class SignalUsed(BaseModel):
    signal_path: str
    source: str
    value: Any
    purpose: str


class EpisodicMemoryUsed(BaseModel):
    memory_id: str
    relevance: str


class DecisionContext(BaseModel):
    signals_used: list[SignalUsed] = Field(default_factory=list)
    episodic_memories_used: list[EpisodicMemoryUsed] = Field(
        default_factory=list
    )


class RecommendationFeedback(BaseModel):
    rank: Literal[1, 2, 3]
    action_id: str
    action_type: str
    description: str
    preference_score: float = Field(ge=0.0, le=1.0)
    reason: str
    selected: bool


class SelectedActionFeedback(BaseModel):
    rank: Literal[1, 2, 3]
    action_id: str
    action_type: str
    assigned_rung: AutonomyRung


class ExecutedActionFeedback(BaseModel):
    action_id: str
    action_type: str
    parameters: dict[str, Any]
    execution_status: str
    execution_message: str


class UserFeedback(BaseModel):
    score: int | None = Field(default=None, ge=0, le=5)
    comment: str | None = None


class FeedbackRecord(BaseModel):
    feedback_id: str
    situation_id: str
    user_id: str
    timestamp: str

    decision_context: DecisionContext

    recommendations: list[RecommendationFeedback]

    selected_action: SelectedActionFeedback

    executed_action: ExecutedActionFeedback

    user_feedback: UserFeedback

    @model_validator(mode="after")
    def validate_feedback_record(self):

        if len(self.recommendations) != 3:
            raise ValueError(
                "Exactly 3 recommendations must be recorded"
            )

        ranks = [item.rank for item in self.recommendations]

        if set(ranks) != {1, 2, 3}:
            raise ValueError(
                "Recommendation ranks must be 1, 2, and 3"
            )

        selected = [
            item for item in self.recommendations
            if item.selected
        ]

        if len(selected) != 1:
            raise ValueError(
                "Exactly one recommendation must be selected"
            )

        selected_recommendation = selected[0]

        if (
            selected_recommendation.action_id
            != self.selected_action.action_id
        ):
            raise ValueError(
                "Selected action does not match the recommendations"
            )

        if (
            self.executed_action.action_id
            != self.selected_action.action_id
        ):
            raise ValueError(
                "Executed action does not match selected action"
            )

        return self


class FeedbackFile(BaseModel):
    feedback_records: list[FeedbackRecord] = Field(
        default_factory=list
    )