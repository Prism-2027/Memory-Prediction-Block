"""Steps 1-6 of the formula (pure functions, no LLM, no I/O)."""
import math
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from prediction_block import config
from prediction_block import schema_adapter as A
from prediction_block.snapshot_utils import parse_time


# ---------- Step 1: evidence contribution ----------
def contribution(source: str, strength: str, direction: str, reliability: float) -> float:
    sign = 1.0 if direction == "supports" else -1.0
    return config.SOURCE_WEIGHT[source] * config.STRENGTH[strength] * sign * reliability


def reliability_value(val: Dict[str, Any]) -> float:
    conf = A.num("value", val, "confidence", config.DEFAULT_CONFIDENCE)
    r = conf * A.num("value", val, "priority", 1.0)
    if A.get("value", val, "status") == "provisional":
        r *= config.PROVISIONAL_FACTOR
    return r


def reliability_relationship(rel: Dict[str, Any]) -> float:
    confs = [A.num("relationship", rel, k) for k in ("closeness_conf", "trust_conf", "importance_conf")]
    confs = [c for c in confs if c is not None]
    return sum(confs) / len(confs) if confs else config.DEFAULT_CONFIDENCE


def reliability_snapshot(snapshot: Dict[str, Any]) -> float:
    conf = A.num("snapshot", snapshot, "perception_confidence", config.DEFAULT_CONFIDENCE)
    q = {"good": 1.0, "medium": 0.8, "poor": 0.5}.get(A.get("snapshot", snapshot, "data_quality"), 0.8)
    return conf * q


# ---------- Step 2: episodic score ----------
def recency(ts: Optional[str], now: datetime) -> float:
    t = parse_time(ts)
    if t is None:
        return 0.5
    age_days = max(0.0, (now - t).total_seconds() / 86400.0)   # clamp: never "from the future"
    return 0.5 ** (age_days / config.RECENCY_HALF_LIFE_DAYS)


def episodic_scores(episodes: List[Tuple[Dict[str, Any], float]], action_types: List[str],
                    now: datetime) -> Tuple[Dict[str, float], List[str]]:
    num = {a: 0.0 for a in action_types}
    den = 0.0
    used: List[str] = []
    for ep, sim in episodes:
        rec = recency(A.get("episode", ep, "timestamp"), now)
        den += sim * rec
        chosen = A.get("episode", ep, "chosen_action")
        fb = A.num("episode", ep, "feedback", config.DEFAULT_FEEDBACK_SCORE) / 5.0
        fb = min(1.0, max(0.0, fb))
        if chosen in num:
            num[chosen] += sim * rec * fb
        used.append(A.doc_id(ep))
    return {a: num[a] / (den + 1.0) for a in action_types}, used


# ---------- Step 3 + 4: totals and softmax ----------
def total_scores(action_types: List[str], contributions: List[Dict[str, Any]],
                 E: Dict[str, float]) -> Dict[str, float]:
    S = {a: config.EPISODIC_FACTOR * E.get(a, 0.0) for a in action_types}
    for c in contributions:
        if c["action"] in S:
            S[c["action"]] += c["contribution"]
    return S


def softmax(S: Dict[str, float], temperature: float = config.SOFTMAX_TEMPERATURE) -> Dict[str, float]:
    if not S:
        return {}
    if temperature <= 0:
        raise ValueError("softmax temperature must be > 0")
    m = max(S.values())
    ex = {a: math.exp((s - m) / temperature) for a, s in S.items()}
    z = sum(ex.values())
    return {a: v / z for a, v in ex.items()}


# ---------- Step 5: confidence ----------
def confidence(evidence_count: int, agreement: float, gap: float,
               n_missing: int, n_key: int) -> Tuple[float, Dict[str, float]]:
    parts = {
        "coverage": min(1.0, evidence_count / config.COVERAGE_TARGET),
        "agreement": agreement,
        "margin": min(1.0, gap / config.MARGIN_SCALE),
        "completeness": 1.0 - (n_missing / n_key if n_key else 0.0),
    }
    c = sum(config.CONF_WEIGHTS[k] * v for k, v in parts.items())
    return c, parts


def agreement_for(action: str, contributions: List[Dict[str, Any]], E: Dict[str, float]) -> float:
    support = config.EPISODIC_FACTOR * E.get(action, 0.0)
    oppose = 0.0
    for c in contributions:
        if c["action"] == action:
            if c["contribution"] > 0:
                support += c["contribution"]
            else:
                oppose += -c["contribution"]
    return support / (support + oppose) if (support + oppose) > 0 else 0.0


# ---------- Step 6: predict or refuse ----------
def decide(P: Dict[str, float], conf: float, evidence_count: int,
           completeness: Optional[float] = None) -> Tuple[bool, List[str], float]:
    """Return (refused, reasons, gap)."""
    ranked = sorted(P.values(), reverse=True)
    p1 = ranked[0] if ranked else 0.0
    p2 = ranked[1] if len(ranked) > 1 else 0.0
    gap = p1 - p2
    reasons = []
    if evidence_count == 0:
        reasons.append("no_evidence")
    if p1 < config.MIN_TOP_PROB:
        reasons.append(f"top_probability_too_low ({p1:.2f} < {config.MIN_TOP_PROB})")
    if gap < config.MIN_GAP:
        reasons.append(f"top_two_too_close (gap {gap:.2f} < {config.MIN_GAP})")
    if conf < config.MIN_CONFIDENCE:
        reasons.append(f"confidence_too_low ({conf:.2f} < {config.MIN_CONFIDENCE})")
    if (config.MIN_COMPLETENESS is not None and completeness is not None
            and completeness < config.MIN_COMPLETENESS):
        reasons.append(f"too_many_missing_snapshot_fields (completeness {completeness:.2f} < {config.MIN_COMPLETENESS})")
    return bool(reasons), reasons, gap
