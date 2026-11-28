"""Step 3: hard-rule gate (plain code, no LLM)."""
from dataclasses import dataclass, field
from typing import Dict, List

import config
import schema_adapter as A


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
