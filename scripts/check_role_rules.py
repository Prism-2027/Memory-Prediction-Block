"""Read-only: do the roles in role_rules.json match the roles that really exist in the Relationship memory?
  python scripts/check_role_rules.py --memory data/persona_A
  python scripts/check_role_rules.py --store mongo            (MONGODB_URI from .env)
Prints every relationship (id, name, role, scores) with the rules that hit it, then warns about rule roles that no
relationship has (usually a spelling difference) and about roles that have no rule at all."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # run from anywhere: finds the prediction_block package

import argparse
import sys

from dotenv import load_dotenv

from prediction_block import rules
from prediction_block import schema_adapter as A
def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--memory", default="")
    ap.add_argument("--store", choices=["json", "mongo"], default="json")
    ap.add_argument("--rules", default=None, help="path to another role rules file")
    a = ap.parse_args()
    load_dotenv()
    try:
        rule_list = rules.load_role_rules(a.rules)
        if a.store == "mongo":
            from prediction_block.memory_loader import MongoMemoryStore
            store = MongoMemoryStore()
        elif a.memory:
            from prediction_block.memory_loader import JsonMemoryStore
            store = JsonMemoryStore(a.memory)
        else:
            sys.exit("error: give --memory <folder> or --store mongo")
    except (OSError, ValueError, RuntimeError) as exc:
        sys.exit(f"error: {exc}")

    rels = store.relationships
    print(f"{len(rule_list)} role rule(s), {len(rels)} relationship(s)\n")
    seen_roles, rule_roles = {}, set()
    for rule in rule_list:
        rule_roles |= {rules.normalize_role(x) for x in rule.get("roles", [])}
    for r in rels:
        role = A.get("relationship", r, "role")
        seen_roles.setdefault(rules.normalize_role(role), role)
        hits = [f"ROLE_{rules.normalize_role(x['name'])}" for x in rule_list if rules.role_rule_matches(x, r)]
        sc = {k: A.num("relationship", r, k) for k in ("closeness", "trust", "importance")}
        print(f"  {A.doc_id(r):<26} {str(A.get('relationship', r, 'name')):<16} role={str(role):<16} "
              f"c={sc['closeness']} t={sc['trust']} i={sc['importance']}  ->  {', '.join(hits) or 'no role rule'}")
    missing = sorted(x for x in rule_roles if x not in seen_roles)
    if missing:
        print("\nWARNING: these roles are in role_rules.json but no relationship has them (spelling?):", ", ".join(missing))
        print("         roles that exist:", ", ".join(sorted(str(v) for v in seen_roles.values())))
    unruled = sorted(str(v) for k, v in seen_roles.items() if k not in rule_roles)
    if unruled:
        print("\nroles with no role rule (fine if the user may silence them):", ", ".join(unruled))


if __name__ == "__main__":
    main()