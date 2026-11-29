"""Shapes a PredictionOutput for the action block.

The action block's schema (RecommendedActionBatch) wants EXACTLY 3 recommendations with ranks 1, 2, 3,
each with action_id, action_type, description, parameters (dict), preference_score (0-1) and reason.
Our predictor ranks 4 candidate actions, so this adapter keeps the top 3 and keeps everything else
(needs_confirmation, draft, evidence, ...) as extra fields, which the action block's
RecommendedAction accepts (extra="allow").

The action block has no field for "the predictor refused", so that goes in `prediction.status`.
The action block must NOT act on its own when prediction.status is "refused".
"""
from typing import Any, Dict, List

from prediction_block import snapshot_utils as su
from prediction_block.schemas import PredictionOutput

TOP_N = 3
NO_REASON = "No direct evidence for this action; ranked by the remaining probability."


def _signals_used(out: PredictionOutput, snapshot: Dict[str, Any]) -> List[Dict[str, Any]]:
    flat = su.flatten_snapshot(snapshot)
    why: Dict[str, str] = {}
    for c in out.debug.get("contributions", []):
        why.setdefault(c["id"], f"{c['direction']} {c['action']} ({c['strength']}): {c.get('why', '')}".strip())
    return [{"signal_path": sid[len("SNAP."):], "source": "situation_snapshot",
             "value": flat.get(sid), "purpose": why.get(sid, "used as evidence")}
            for sid in out.signals_used]


def _episodic_memories_used(out: PredictionOutput) -> List[Dict[str, str]]:
    by_id = {e["id"]: e for e in out.debug.get("episodes", [])}
    result = []
    for mid in out.episodic_memories_used:
        e = by_id.get(mid)
        if e:
            rating = f", rated {e['feedback']}/5" if e.get("feedback") is not None else ""
            rel = (f"retrieved as a similar past situation (similarity {e['similarity']:.2f}); "
                   f"the user chose {e.get('chosen_action')}{rating}")
        else:
            rel = "retrieved as a similar past situation"
        result.append({"memory_id": mid, "relevance": rel})
    return result


def to_action_block(out: PredictionOutput, snapshot: Dict[str, Any]) -> Dict[str, Any]:
    kept = out.recommendations[:TOP_N]
    actions = []
    for i, r in enumerate(kept, start=1):
        actions.append({
            "rank": i, "action_id": r.action_id, "action_type": r.action_type,
            "description": r.description, "parameters": dict(r.parameters),
            "preference_score": r.preference_score, "reason": r.reason or NO_REASON,
            # extras the action block can use (it accepts extra fields on each action)
            "needs_confirmation": r.needs_confirmation, "confirmation_rule": r.confirmation_rule,
            "draft": r.draft, "draft_source": r.draft_source, "evidence": r.evidence})
    return {
        "situation_id": out.situation_id,
        "recommended_actions": actions,
        "prediction": {
            "prediction_id": out.prediction_id, "schema_version": out.schema_version,
            "status": out.status,                      # "predicted" or "refused": do NOT auto-act when refused
            "actionable": len(actions) == TOP_N,       # False: fewer than 3 candidates, the action block cannot accept it
            "confidence": out.confidence,
            "top_predicted_action": out.top_predicted_action.model_dump() if out.top_predicted_action else None,
            "refusal": out.refusal.model_dump(),
            "blocked_actions": [b.model_dump() for b in out.blocked_actions],
            "missing_information": out.missing_information,
            "dropped_below_top_3": [r.action_type for r in out.recommendations[TOP_N:]]},
        "decision_context": {
            "signals_used": _signals_used(out, snapshot),
            "episodic_memories_used": _episodic_memories_used(out),
            "memory_entries_used": [m for m in out.memory_entries_used if not m.startswith("EP_")]},
    }