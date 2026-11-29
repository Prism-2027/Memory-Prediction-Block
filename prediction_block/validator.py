"""Step 5: reject anything the LLM cites that does not exist (no hallucinated evidence)."""
from typing import Any, Dict, List, Set, Tuple

from prediction_block import config
from prediction_block import schema_adapter as A
def source_of(evidence_id: str) -> str:
    kind = A.kind_of(evidence_id)
    return kind if kind in ("snapshot", "value", "relationship") else "unknown"


def validate_labels(raw: Any, allowed_ids: Set[str], candidate_types: Set[str],
                    banned: Set[str]) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Return (valid evidence items with `source` added, list of error strings)."""
    valid: List[Dict[str, Any]] = []
    errors: List[str] = []
    items = raw.get("evidence") if isinstance(raw, dict) else None
    if not isinstance(items, list):
        return [], ["output is not a JSON object with an 'evidence' list"]
    seen = set()
    for i, e in enumerate(items):
        if len(valid) >= config.MAX_EVIDENCE_ITEMS:
            errors.append(f"item {i}: too many items, only the first {config.MAX_EVIDENCE_ITEMS} are used")
            break
        if not isinstance(e, dict):
            errors.append(f"item {i}: not an object")
            continue
        eid, action = e.get("id"), e.get("action")
        if isinstance(eid, str) and A.kind_of(eid) == "episode":
            errors.append(f"item {i}: {eid} is an episode; episodes are scored by code, do not cite them")
        elif eid not in allowed_ids:
            errors.append(f"item {i}: id {eid!r} does not exist in the input")
        elif action not in candidate_types or action in banned:
            errors.append(f"item {i}: action {action!r} is not an allowed candidate")
        elif e.get("direction") not in ("supports", "opposes"):
            errors.append(f"item {i}: bad direction {e.get('direction')!r}")
        elif e.get("strength") not in config.STRENGTH:
            errors.append(f"item {i}: bad strength {e.get('strength')!r}")
        elif (eid, action) in seen:
            errors.append(f"item {i}: duplicate label for {eid} / {action}, ignored")
        else:
            seen.add((eid, action))
            valid.append({**e, "source": source_of(eid)})
    return valid, errors
