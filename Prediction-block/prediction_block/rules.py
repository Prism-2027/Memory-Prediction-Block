"""Step 3: hard-rule gate (plain code, no LLM)."""
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List

from prediction_block import config
from prediction_block import schema_adapter as A
@dataclass
class RuleResult:
    banned: Dict[str, str] = field(default_factory=dict)         # action_type -> rule_id
    needs_confirmation: Dict[str, str] = field(default_factory=dict)
    applied: List[str] = field(default_factory=list)
    unmapped: List[str] = field(default_factory=list)            # rules with no entry in HARD_RULE_EFFECTS or HARD_RULE_PRINCIPLES
    principles: List[str] = field(default_factory=list)          # behaviour rules (config.HARD_RULE_PRINCIPLES), no per-action effect


def apply_hard_rules(hard_rules: List[dict], candidate_types: List[str]) -> RuleResult:
    res = RuleResult()
    cands = set(candidate_types)
    for r in sorted(hard_rules, key=lambda x: str(A.get("hard_rule", x, "id"))):     # fixed order: the lowest rule id is the one reported
        rid = A.get("hard_rule", r, "id")
        eff = config.HARD_RULE_EFFECTS.get(rid)
        if eff is None:
            (res.principles if rid in config.HARD_RULE_PRINCIPLES else res.unmapped).append(str(rid))
            continue
        hit = False
        for t in eff.get("ban", []):
            if t in cands:
                res.banned.setdefault(t, rid)
                hit = True
        for t in eff.get("needs_confirmation", []):
            if t in cands:
                res.needs_confirmation.setdefault(t, rid)
                hit = True
        if hit:
            res.applied.append(rid)
    for t in res.banned:                      # a ban beats a confirmation
        res.needs_confirmation.pop(t, None)
    return res


def normalize_role(role) -> str:
    return str(role or "").strip().lower().replace(" ", "_").replace("-", "_")


_ALLOWED_KEYS = {"name", "roles", "min_closeness", "min_trust", "min_importance", "ban", "needs_confirmation"}
_SCORES = ("closeness", "trust", "importance")


def _all_action_types() -> set:
    return {a["action_type"] for acts in config.ACTIONS.values() for a in acts}


def validate_role_rules(data) -> List[dict]:
    """Checks the content of role_rules.json and returns the rule list. Raises ValueError with a clear message:
    a broken permission file must never silently switch the rules off."""
    if not isinstance(data, dict) or not isinstance(data.get("rules"), list):
        raise ValueError('role rules: the file must be a JSON object with a "rules" list')
    known, seen, out = _all_action_types(), set(), []
    for i, rule in enumerate(data["rules"], start=1):
        where = f"role rules: rule #{i}"
        if not isinstance(rule, dict):
            raise ValueError(f"{where} must be an object")
        extra = set(rule) - _ALLOWED_KEYS
        if extra:
            raise ValueError(f"{where} has unknown keys {sorted(extra)} (allowed: {sorted(_ALLOWED_KEYS)})")
        name = normalize_role(rule.get("name"))
        if not name or name in seen:
            raise ValueError(f'{where}: "name" is required and must be unique')
        seen.add(name)
        roles = rule.get("roles", [])
        if not isinstance(roles, list) or not all(isinstance(x, str) for x in roles):
            raise ValueError(f'{where} ({name}): "roles" must be a list of role names')
        for k in _SCORES:
            v = rule.get(f"min_{k}")
            if v is not None and not (isinstance(v, (int, float)) and 0 <= v <= 1):
                raise ValueError(f'{where} ({name}): "min_{k}" must be a number between 0 and 1')
        for k in ("ban", "needs_confirmation"):
            acts = rule.get(k, [])
            if not isinstance(acts, list) or any(a not in known for a in acts):
                bad = [a for a in (acts if isinstance(acts, list) else [acts]) if a not in known]
                raise ValueError(f'{where} ({name}): "{k}" has unknown actions {bad}; known: {sorted(known)}')
        if not roles and all(rule.get(f"min_{k}") is None for k in _SCORES):
            raise ValueError(f'{where} ({name}): give at least "roles" or a "min_..." score, otherwise it would hit every caller')
        if not rule.get("ban") and not rule.get("needs_confirmation"):
            raise ValueError(f'{where} ({name}): give "ban" and/or "needs_confirmation"')
        out.append(rule)
    return out


_cache: dict = {}


def load_role_rules(path: str = None) -> List[dict]:
    """Reads role_rules.json (next to this file, or the given path). A missing file means no role rules."""
    p = Path(path) if path else Path(__file__).resolve().parent.parent / "settings" / config.ROLE_RULES_FILE
    if not p.exists():
        return []
    key = (str(p), p.stat().st_mtime_ns)               # re-read automatically when the file is edited
    if key not in _cache:
        try:
            data = json.loads(p.read_text(encoding="utf-8-sig"))
        except ValueError as exc:
            raise ValueError(f"role rules: {p.name} is not valid JSON ({exc})") from exc
        _cache[key] = validate_role_rules(data)
    return _cache[key]


def role_rule_matches(rule: dict, relationship) -> bool:
    if not relationship:
        return False
    roles = {normalize_role(x) for x in rule.get("roles", [])}
    if roles and normalize_role(A.get("relationship", relationship, "role")) not in roles:
        return False
    for k in _SCORES:
        need = rule.get(f"min_{k}")
        if need is not None:
            have = A.num("relationship", relationship, k)
            if have is None or have < need:
                return False
    return True


def apply_role_rules(relationship, candidate_types: List[str], res: RuleResult, rule_list: List[dict] = None) -> RuleResult:
    """Permissions by who is calling (role_rules.json). Adds to `res`: an entry from a hard rule or an earlier
    role rule is kept (setdefault), and a ban still beats a confirmation. Id shown: ROLE_<name>."""
    rule_list = load_role_rules() if rule_list is None else rule_list
    cands = set(candidate_types)
    for rule in rule_list:
        if not role_rule_matches(rule, relationship):
            continue
        rid = f"ROLE_{normalize_role(rule['name'])}"
        hit = False
        for t in rule.get("ban", []):
            if t in cands:
                res.banned.setdefault(t, rid)
                hit = True
        for t in rule.get("needs_confirmation", []):
            if t in cands:
                res.needs_confirmation.setdefault(t, rid)
                hit = True
        if hit:
            res.applied.append(rid)
    for t in res.banned:
        res.needs_confirmation.pop(t, None)
    return res