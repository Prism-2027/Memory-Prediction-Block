"""Orchestrates the whole Prediction Block:
snapshot -> memory -> hard rules -> LLM labels -> validate -> score -> predict or refuse."""
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from prediction_code import config
from prediction_code import retrieval
from prediction_code import rules
from prediction_code import schema_adapter as A
from prediction_code import scoring
from prediction_code import snapshot_utils as su
from prediction_code import validator
from prediction_code.schemas import (BlockedAction, PredictionOutput, Recommendation, Refusal, TopAction)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _channel(bundle: retrieval.MemoryBundle) -> str:
    """First text-capable channel in the relationship's preferred_channels, else the default."""
    prefs = A.get("relationship", bundle.relationship, "preferred_channels", []) if bundle.relationship else []
    return next((c for c in prefs or [] if str(c).lower() in config.TEXT_CHANNELS), config.DEFAULT_TEXT_CHANNEL)


def _params(action: Dict[str, Any], snapshot: Dict[str, Any], bundle: retrieval.MemoryBundle) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for p in action.get("params", []):
        if p == "recipient_id":
            out["recipient_id"] = bundle.person_id
        elif p == "channel":
            # a reply to a message goes out on the channel the message came in on
            reply_channel = su.message_channel(snapshot) if action["action_type"] == "draft_reply" else None
            out["channel"] = reply_channel or _channel(bundle)
        elif p in config.PARAM_FIELDS:                       # call_id, message_id, email_id, notification_id, ...
            out[p] = A.get("snapshot", snapshot, config.PARAM_FIELDS[p])
    return out


def _refused(snapshot, reasons, needed=None, **extra) -> PredictionOutput:
    snapshot = snapshot if isinstance(snapshot, dict) else {}
    return PredictionOutput(
        prediction_id=f"PRED_{uuid.uuid4().hex[:8]}",
        situation_id=str(A.get("snapshot", snapshot, "situation_id", "unknown")),
        user_id=str(A.get("snapshot", snapshot, "user_id", "unknown")), generated_at=_now_iso(),
        status="refused", refusal=Refusal(refused=True, reasons=reasons, needed_info=needed or []), **extra)


def predict(snapshot: Dict[str, Any], store, labeler, drafter=None) -> PredictionOutput:
    if not isinstance(snapshot, dict) or not A.get("snapshot", snapshot, "user_id") \
            or not A.get("snapshot", snapshot, "situation_id"):
        return _refused(snapshot, ["invalid_snapshot: user_id and situation_id are required"])

    flat = su.flatten_snapshot(snapshot)
    subtype = A.get("snapshot", snapshot, "situation_subtype")
    actions = config.ACTIONS.get(subtype)
    missing = su.missing_key_fields(snapshot)
    if not actions:
        return _refused(snapshot, [f"unsupported_situation_subtype: {subtype}"], missing_information=missing)

    now = su.snapshot_time(snapshot)
    bundle = retrieval.build_bundle(snapshot, store)

    # --- Step 3: hard rules
    rr = rules.apply_hard_rules(bundle.hard_rules, [a["action_type"] for a in actions])
    # --- Step 3b: permissions by who is calling (role_rules.json: role and/or closeness/trust/importance)
    rules.apply_role_rules(bundle.relationship, [a["action_type"] for a in actions], rr)
    candidates = [a for a in actions if a["action_type"] not in rr.banned]
    blocked = [BlockedAction(action_type=t, rule_id=r) for t, r in rr.banned.items()]
    if not candidates:
        return _refused(snapshot, ["all_actions_blocked_by_hard_rules"], blocked_actions=blocked,
                        missing_information=missing)
    types = [a["action_type"] for a in candidates]

    # --- Step 4 + 5: LLM labels, then validate (one retry with the error list)
    allowed = bundle.citable_ids() | set(flat.keys())
    errors: List[str] = []
    raw: Any = {}
    valid: List[Dict[str, Any]] = []
    for _ in range(2):
        try:
            raw = labeler.label(flat, bundle, candidates, list(rr.banned), errors or None)
            valid, errs = validator.validate_labels(raw, allowed, set(types), set(rr.banned))
        except Exception as exc:                     # network / JSON problems must never crash a prediction
            raw, valid, errs = {}, [], [f"labeler failed: {exc}"]
        errors = errs
        if valid or not errs:
            break
    raw = raw if isinstance(raw, dict) else {}

    # --- Step 1: contributions (reliability depends on the cited entry)
    rel_by_id: Dict[str, float] = {A.doc_id(v): scoring.reliability_value(v) for v in bundle.values}
    if bundle.relationship:
        rel_by_id[A.doc_id(bundle.relationship)] = scoring.reliability_relationship(bundle.relationship)
    snap_rel = scoring.reliability_snapshot(snapshot)
    contribs = []
    for e in valid:
        r = snap_rel if e["source"] == "snapshot" else rel_by_id[e["id"]]
        contribs.append({**e, "reliability": r,
                         "contribution": scoring.contribution(e["source"], e["strength"], e["direction"], r)})

    # --- Step 2-4: episodic score, totals, softmax
    E, ep_used = scoring.episodic_scores(bundle.episodes, types, now)
    S = scoring.total_scores(types, contribs, E)
    P = scoring.softmax(S)
    ranked = sorted(P, key=lambda a: -P[a])
    top = ranked[0]

    # --- Step 5-6: confidence and decision
    evidence_count = len(valid) + len(bundle.episodes)
    agr = scoring.agreement_for(top, contribs, E)
    gap = P[top] - (P[ranked[1]] if len(ranked) > 1 else 0.0)
    conf, parts = scoring.confidence(evidence_count, agr, gap, len(missing), len(su.key_fields(snapshot)))
    refused, reasons, _ = scoring.decide(P, conf, evidence_count, parts["completeness"])

    # --- Build output
    recs: List[Recommendation] = []
    by_type = {a["action_type"]: a for a in candidates}
    for i, t in enumerate(ranked, start=1):
        a = by_type[t]
        mine = sorted([c for c in contribs if c["action"] == t], key=lambda c: -abs(c["contribution"]))
        ep_ids = [A.doc_id(ep) for ep, _ in bundle.episodes if A.get("episode", ep, "chosen_action") == t]
        bits = [f"{c.get('why', 'no reason given')} [{c['id']}]" for c in mine[:2]]
        if E.get(t, 0) > 0 and ep_ids:
            bits.append("user chose this in similar past situations [" + ", ".join(ep_ids) + "]")
        recs.append(Recommendation(
            rank=i, action_id=a["action_id"], action_type=t, description=a["description"],
            preference_score=round(P[t], 4),
            needs_confirmation=t in rr.needs_confirmation, confirmation_rule=rr.needs_confirmation.get(t),
            parameters=_params(a, snapshot, bundle),
            reason="; ".join(bits), evidence=list(dict.fromkeys([c["id"] for c in mine] + ep_ids))))

    # --- English message for send_message / draft_reply (second LLM call, only if it ranks high enough)
    draft_problems: List[str] = []
    msg = next((r for r in recs if r.action_type in config.DRAFT_ACTION_TYPES), None)
    if drafter is not None and msg is not None and msg.rank <= config.DRAFT_IF_RANK_AT_MOST:
        try:
            d = drafter.draft(snapshot, bundle)
            msg.draft, msg.draft_source, draft_problems = d.text, d.source, d.problems
        except Exception as exc:                      # a drafter bug must never break the prediction
            draft_problems = [f"drafter crashed: {exc}"]

    top_rec = recs[0]
    used_mem = list(dict.fromkeys([c["id"] for c in contribs if not c["id"].startswith("SNAP.")] + ep_used))
    return PredictionOutput(
        prediction_id=f"PRED_{uuid.uuid4().hex[:8]}", situation_id=str(A.get("snapshot", snapshot, "situation_id")),
        user_id=str(A.get("snapshot", snapshot, "user_id")), generated_at=_now_iso(),
        status="refused" if refused else "predicted", recommendations=recs,
        top_predicted_action=None if refused else TopAction(
            action_id=top_rec.action_id, action_type=top_rec.action_type, preference_score=top_rec.preference_score),
        confidence=round(conf, 4), blocked_actions=blocked,
        refusal=Refusal(
            refused=refused, reasons=reasons,
            needed_info=missing if any(r.startswith(("no_evidence", "confidence_too_low", "too_many_missing"))
                                       for r in reasons) else [],
            close_candidates=ranked[:2] if any(r.startswith(("top_two_too_close", "top_probability_too_low"))
                                               for r in reasons) else []),
        signals_used=sorted({c["id"] for c in contribs if c["id"].startswith("SNAP.")}),
        episodic_memories_used=ep_used, memory_entries_used=used_mem, missing_information=missing,
        debug={"scores": {k: round(v, 4) for k, v in S.items()},
               "episodic_E": {k: round(v, 4) for k, v in E.items()},
               "confidence_parts": {k: round(v, 4) for k, v in parts.items()},
               "contributions": [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in c.items()}
                                 for c in contribs],
               "label_errors": errors, "draft_problems": draft_problems, "rules_applied": rr.applied, "rules_unmapped": rr.unmapped, "rules_principles": rr.principles,
                              "suppressed_values": bundle.suppressed_values,
               "episodes": [{"id": A.doc_id(ep), "similarity": round(sim, 4),
                             "chosen_action": A.get("episode", ep, "chosen_action"),
                             "feedback": A.get("episode", ep, "feedback")} for ep, sim in bundle.episodes]})