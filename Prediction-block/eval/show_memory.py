"""Read-only: print what is in MongoDB so you can decide expected_top_action for each scenario.
  python eval/show_memory.py"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from dotenv import load_dotenv

from prediction_block.memory_loader import MongoMemoryStore

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
load_dotenv(ROOT / ".env")
s = MongoMemoryStore()
print("VALUES")
for v in s.values:
    c = v.get("conditions", {})
    print(f"  {v['_id']} [{v.get('category')}] {v.get('value_name')}: prefers \"{v.get('behavioral_preference', {}).get('preferred_action')}\"")
    print(f"      roles={c.get('applies_to_roles')} min_closeness={c.get('min_closeness')} trigger={c.get('trigger')} exceptions={v.get('exceptions')}")
print("RELATIONSHIPS")
for r in s.relationships:
    pats = [p.get("pattern") for p in r.get("behavioral_patterns", {}).get("user_behavior", [])]
    print(f"  {r['person_id']} {r['identity']['name']} ({r['identity']['role']}) closeness={r['scores']['closeness']['value']} user_patterns={pats}")
