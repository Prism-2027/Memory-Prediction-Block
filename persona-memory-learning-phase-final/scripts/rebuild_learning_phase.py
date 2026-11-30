"""Build the LearningPhase database from PersonaMemory and PredictionLog.

The script never changes the source databases. It writes versioned learning
artifacts to LearningPhase and matching JSON files to output/learning_phase.
Run a preview first, then use --apply to write the same documents to MongoDB.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import urllib.error
import urllib.request
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pymongo import MongoClient, ReplaceOne


ROLE_PRIORS = {
    "parent": (0.95, 0.95, 1.00, 1.00),
    "sibling": (0.90, 0.90, 0.95, 0.90),
    "close_friend": (0.90, 0.85, 0.90, 0.85),
    "professor": (0.35, 0.75, 0.85, 0.85),
    "coworker": (0.50, 0.70, 0.75, 0.75),
    "friend": (0.70, 0.75, 0.70, 0.65),
    "unknown": (0.20, 0.30, 0.30, 0.30),
}
PASSIVE_ACTIONS = {"do_nothing", "defer_notification"}


def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return round(max(low, min(high, value)), 4)


def now_iso() -> str:
    return datetime.now(UTC).isoformat()


def json_default(value: Any) -> str:
    if isinstance(value, datetime):
        return value.isoformat()
    return str(value)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, default=json_default, indent=2) + "\n", encoding="utf-8")


def score_of_recommendation(recommendation: dict[str, Any]) -> float:
    return float(recommendation.get("preference_score") or 0.0)


def select_prediction(predictions: list[dict[str, Any]]) -> dict[str, Any]:
    """Use the highest confidence prediction, breaking ties by newest log time."""
    return max(
        predictions,
        key=lambda item: (
            float(item.get("prediction", {}).get("confidence") or 0.0),
            str(item.get("logged_at") or ""),
        ),
    )


def confidence_of_recommendation(recommendation: dict[str, Any], prediction_confidence: float) -> float:
    """Confidence of one recommendation.

    Uses the recommendation's own confidence when the Prediction Block provides it,
    otherwise falls back to its preference_score, then to the prediction-level confidence.
    """
    for key in ("confidence", "preference_score"):
        value = recommendation.get(key)
        if value is not None:
            return float(value)
    return prediction_confidence


def select_best_recommendation(prediction_log: dict[str, Any]) -> dict[str, Any] | None:
    """Choose the highest-confidence recommendation among ALL ranks (1-4) of the prediction."""
    prediction = prediction_log.get("prediction", {})
    prediction_confidence = float(prediction.get("confidence") or 0.0)
    options = [item for item in prediction.get("recommendations", []) if item.get("rank") is not None]
    if not options:
        return None
    # Ties go to the better (lower) rank.
    return max(
        options,
        key=lambda item: (confidence_of_recommendation(item, prediction_confidence), -int(item["rank"])),
    )


def snapshot_entities(prediction_log: dict[str, Any]) -> list[str]:
    people = prediction_log.get("snapshot", {}).get("entities", {}).get("people", [])
    return [person["person_id"] for person in people if person.get("person_id")]


def build_fallback_explanation(prediction_log: dict[str, Any], selected: dict[str, Any]) -> str:
    confidence = prediction_log.get("prediction", {}).get("confidence", 0.0)
    return (
        f"Merged the rank {selected['rank']} recommendation ({selected['action_type']}), the "
        f"highest-confidence option of the highest-confidence prediction for this situation (confidence {confidence})."
    )


def openrouter_explanation(prediction_log: dict[str, Any], selected: dict[str, Any]) -> str | None:
    """Optionally obtain a concise explanation. Formula calculations stay local."""
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        return None

    prompt = {
        "situation_id": prediction_log.get("situation_id"),
        "prediction_confidence": prediction_log.get("prediction", {}).get("confidence"),
        "selected_option": {
            key: selected.get(key)
            for key in ("rank", "action_type", "description", "reason", "preference_score")
        },
    }
    request = urllib.request.Request(
        "https://openrouter.ai/api/v1/chat/completions",
        data=json.dumps(
            {
                "model": os.environ.get("OPENROUTER_MODEL", "openai/gpt-4o-mini"),
                "messages": [
                    {
                        "role": "system",
                        "content": "Write one factual sentence. Do not invent events or personal details.",
                    },
                    {"role": "user", "content": json.dumps(prompt)},
                ],
                "temperature": 0,
                "max_tokens": 80,
            }
        ).encode(),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            data = json.loads(response.read())
        return data["choices"][0]["message"]["content"].strip()
    except (urllib.error.URLError, KeyError, IndexError, json.JSONDecodeError):
        return None


def build_updated_episode(
    prediction_log: dict[str, Any], base_episode: dict[str, Any] | None, selected: dict[str, Any]
) -> dict[str, Any]:
    """Create an append-only learning record; source episodic memory remains unchanged."""
    prediction = prediction_log["prediction"]
    situation_id = prediction_log["situation_id"]
    source_id = base_episode.get("_id") if base_episode else None
    result = copy.deepcopy(base_episode) if base_episode else {
        "user_id": prediction_log.get("user_id"),
        "situation_id": situation_id,
        "timestamp": prediction_log.get("logged_at"),
        "entities_involved": snapshot_entities(prediction_log),
        "context_summary": {
            "situation_type": prediction_log.get("snapshot", {}).get("perception", {}).get("situation_type"),
            "situation_subtype": prediction_log.get("snapshot", {}).get("perception", {}).get("situation_subtype"),
            "trigger_summary": prediction_log.get("snapshot", {}).get("trigger", {}).get("trigger_description"),
        },
        "decision_context": {},
        "decision_and_outcome": {},
    }
    result["_id"] = f"LP_EP_{prediction['prediction_id']}"
    result["entities_involved"] = sorted(set(result.get("entities_involved", []) + snapshot_entities(prediction_log)))
    result["decision_and_outcome"] = {
        **result.get("decision_and_outcome", {}),
        "recommendations": copy.deepcopy(prediction.get("recommendations", [])),
        "top_predicted_action": copy.deepcopy(prediction.get("top_predicted_action", {})),
        "selected_action": {
            "rank": selected["rank"],
            "action_id": selected.get("action_id"),
            "action_type": selected.get("action_type"),
            "selection_source": "highest_confidence_among_all_ranks",
        },
        "evaluation": {
            "prediction_confidence": prediction.get("confidence"),
            "emotional_valence": result.get("decision_and_outcome", {}).get("evaluation", {}).get("emotional_valence", "neutral"),
        },
    }
    result["prediction_merge"] = {
        "source_episode_id": source_id,
        "prediction_id": prediction["prediction_id"],
        "prediction_confidence": prediction.get("confidence"),
        "selected_candidate": copy.deepcopy(selected),
        "selection_rule": "highest-confidence prediction, then highest-confidence recommendation across all ranks",
        "explanation": openrouter_explanation(prediction_log, selected)
        or build_fallback_explanation(prediction_log, selected),
        "merged_at": now_iso(),
    }
    return result


def episode_signal(episodes: list[dict[str, Any]], person_id: str) -> tuple[float, float, float, float, list[str]]:
    relevant = [episode for episode in episodes if person_id in episode.get("entities_involved", [])]
    if not relevant:
        return 0.5, 0.5, 0.5, 0.0, []

    def evaluation(episode: dict[str, Any]) -> dict[str, Any]:
        return episode.get("decision_and_outcome", {}).get("evaluation", {})

    positive = sum(evaluation(item).get("emotional_valence") == "positive" for item in relevant) / len(relevant)
    clean = sum(evaluation(item).get("emotional_valence") != "negative" for item in relevant) / len(relevant)
    feedback = [float(evaluation(item)["user_feedback_score"]) / 5 for item in relevant if evaluation(item).get("user_feedback_score") is not None]
    feedback_quality = sum(feedback) / len(feedback) if feedback else 0.5
    priority = sum(
        item.get("decision_and_outcome", {}).get("selected_action", {}).get("action_type") not in PASSIVE_ACTIONS
        for item in relevant
    ) / len(relevant)
    return positive, clean, feedback_quality, priority, [item["_id"] for item in relevant]


def update_relationship(relationship: dict[str, Any], episodes: list[dict[str, Any]]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    updated = copy.deepcopy(relationship)
    person_id = updated["person_id"]
    stats = updated.get("interaction_stats", {})
    tie = updated.get("tie_state", {})
    frequency = min(float(stats.get("average_interactions_per_week") or 0) / 10, 1.0)
    response = 1 - min(float(stats.get("average_response_time_minutes") or 120) / 120, 1.0)
    reciprocity = clamp(1 - abs(
        float(stats.get("user_initiation_ratio") or 0) - float(stats.get("other_person_initiation_ratio") or 0)
    ))
    episodic_impact, clean_rate, feedback_quality, priority_rate, evidence_ids = episode_signal(episodes, person_id)
    tension_penalty = 0.15 if tie.get("recent_tension") else 0.0
    role = updated.get("identity", {}).get("role", "unknown")
    role_weight = ROLE_PRIORS.get(role, ROLE_PRIORS["unknown"])[3]
    calculated = {
        "closeness": clamp(0.35 * frequency + 0.25 * response + 0.25 * episodic_impact + 0.15 * reciprocity),
        "trust": clamp(0.45 * feedback_quality + 0.35 * clean_rate + 0.20 * reciprocity - tension_penalty),
        "importance": clamp(0.40 * role_weight + 0.35 * priority_rate + 0.25 * response),
    }
    confidence = min(0.50 + 0.03 * len(evidence_ids), 0.95)
    timestamp = now_iso()
    history = updated.setdefault("score_history", [])
    changes: list[dict[str, Any]] = []
    for metric, new_value in calculated.items():
        old_score = updated.setdefault("scores", {}).setdefault(metric, {})
        old_value = float(old_score.get("value") or 0)
        if round(old_value, 4) == new_value:
            continue
        reason = (
            f"Recalculated from {len(evidence_ids)} episodes using PDF formula "
            f"(F={frequency:.2f}, R={response:.2f}, E={episodic_impact:.2f}, B={reciprocity:.2f})."
        )
        entry = {
            "metric": metric,
            "old_value": old_value,
            "new_value": new_value,
            "reason": reason,
            "evidence_ids": evidence_ids,
            "timestamp": timestamp,
        }
        history.append(entry)
        changes.append(entry)
        updated["scores"][metric] = {
            "value": new_value,
            "source": "inferred",
            "confidence": confidence,
            "updated_at": timestamp,
            "evidence_ids": evidence_ids,
        }
    updated.setdefault("tie_state", {})["interaction_reciprocity"] = reciprocity
    updated["tie_state"]["source"] = "inferred"
    updated["tie_state"]["confidence"] = confidence
    updated["tie_state"]["evidence_ids"] = evidence_ids
    updated.setdefault("metadata", {})["updated_at"] = timestamp
    return updated, changes


def update_value_model(value: dict[str, Any], episodes: list[dict[str, Any]]) -> dict[str, Any]:
    """Recalculate only existing soft values; no value-change audit collection is made."""
    updated = copy.deepcopy(value)
    provenance = updated.setdefault("provenance", {})
    supporting = list(provenance.get("supporting_episodes", []))
    contradicting = list(provenance.get("contradicting_episodes", []))
    source = provenance.get("source", "inferred")
    support_count, contradict_count = len(supporting), len(contradicting)
    confidence = 1.0 if source == "stated" else clamp(0.50 + 0.08 * support_count - 0.12 * contradict_count, 0.10, 0.95)
    consistency = support_count / (support_count + contradict_count) if support_count + contradict_count else 1.0
    feedback_scores = []
    for episode in episodes:
        if episode["_id"] in supporting:
            score = episode.get("decision_and_outcome", {}).get("evaluation", {}).get("user_feedback_score")
            if score is not None:
                feedback_scores.append(float(score) / 5)
    feedback_quality = sum(feedback_scores) / len(feedback_scores) if feedback_scores else 0.80
    source_weight = 1.0 if source == "stated" else 0.60
    updated["priority_weight"] = clamp(0.45 * feedback_quality + 0.35 * consistency + 0.20 * source_weight, 0.10, 1.0)
    provenance["confidence"] = confidence
    provenance["last_validated_at"] = now_iso()
    updated["validation"] = {
        "status": "confirmed" if source == "stated" or confidence >= 0.85 else "provisional",
        "needs_user_confirmation": not (source == "stated" or confidence >= 0.85),
        "contradiction_count": contradict_count,
    }
    return updated


def build_run(client: MongoClient) -> dict[str, list[dict[str, Any]]]:
    persona = client["PersonaMemory"]
    prediction_log = client["PredictionLog"]
    episodes = list(persona["Episodic_Memory"].find({}))
    relationships = list(persona["Relationship_Memory"].find({}))
    values = list(persona["Value_Model"].find({}))
    predictions = list(prediction_log["Prediction_Log"].find({"type": "prediction"}))

    by_situation: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in predictions:
        if item.get("situation_id"):
            by_situation[item["situation_id"]].append(item)

    source_by_situation: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for episode in episodes:
        source_by_situation[episode.get("situation_id")].append(episode)

    updated_episodes = []
    diff = []
    for situation_id, situation_predictions in by_situation.items():
        chosen_prediction = select_prediction(situation_predictions)
        candidate = select_best_recommendation(chosen_prediction)
        if not candidate:
            diff.append({
                "_id": f"DIFF_{situation_id}",
                "situation_id": situation_id,
                "status": "skipped",
                "reason": "No recommendations in the highest-confidence prediction.",
            })
            continue
        base = max(source_by_situation.get(situation_id, []), key=lambda item: str(item.get("timestamp", "")), default=None)
        merged = build_updated_episode(chosen_prediction, base, candidate)
        updated_episodes.append(merged)
        diff.append({
            "_id": f"DIFF_{chosen_prediction['prediction']['prediction_id']}",
            "situation_id": situation_id,
            "prediction_id": chosen_prediction["prediction"]["prediction_id"],
            "prediction_confidence": chosen_prediction["prediction"].get("confidence"),
            "selected_rank": candidate["rank"],
            "selected_action": candidate.get("action_type"),
            "status": "merged",
        })

    learning_episodes = episodes + updated_episodes
    updated_relationships = []
    for relationship in relationships:
        updated, changes = update_relationship(relationship, learning_episodes)
        updated_relationships.append(updated)
        diff.extend({
            "_id": f"DIFF_{relationship['_id']}_{change['metric']}",
            "relationship_id": relationship["_id"],
            "status": "score_updated",
            **change,
        } for change in changes)
    updated_values = [update_value_model(value, learning_episodes) for value in values]

    return {
        "source_episodic_snapshot": episodes,
        "updated_episodic": updated_episodes,
        "updated_relationship_memories": updated_relationships,
        "updated_value_models": updated_values,
        "diff": diff,
    }


def replace_documents(database, collection_name: str, documents: list[dict[str, Any]]) -> None:
    if not documents:
        return
    database[collection_name].bulk_write([ReplaceOne({"_id": item["_id"]}, item, upsert=True) for item in documents])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="Write the generated artifacts to LearningPhase.")
    args = parser.parse_args()
    uri = os.environ.get("MONGODB_URI")
    if not uri:
        raise SystemExit("MONGODB_URI is not set. Add it to .env.")

    client = MongoClient(uri, serverSelectionTimeoutMS=10_000)
    try:
        client.admin.command("ping")
        artifacts = build_run(client)
        output = Path("output/learning_phase")
        for collection, documents in artifacts.items():
            write_json(output / f"{collection}.json", documents)
        write_json(output / "run_summary.json", {
            "generated_at": now_iso(),
            "mode": "apply" if args.apply else "preview",
            "counts": {name: len(documents) for name, documents in artifacts.items()},
        })

        if args.apply:
            target = client["LearningPhase"]
            for collection, documents in artifacts.items():
                replace_documents(target, collection, documents)
        print(json.dumps({name: len(documents) for name, documents in artifacts.items()}))
    finally:
        client.close()


if __name__ == "__main__":
    main()
