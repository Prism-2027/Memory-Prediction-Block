"""
bulk_import_episodic.py — Generate & Bulk-Import 10,000 Episodic Memory Documents

Deletes existing documents in `Episodic_Memory` and inserts 10,000 diverse,
schema-compliant `bulk_import` episodic memory documents across:
  - 6 situation subtypes:
      incoming_call, incoming_message, incoming_email,
      upcoming_conflict, payment_notification, stress_spike
  - 90 entities (PERSON_001 .. PERSON_090), where PERSON_001..PERSON_005 match
    the existing PersonaMemory Relationship_Memory contacts.
  - Role-aware and activity-aware historical action distributions so that the
    Prediction Block & Streamlit UI produce realistic, varied decisions
    (answer_call, silence_call, send_message, send_watch_notification, etc.)
    rather than always defaulting to send_message.

Usage:
    # Delete existing Episodic_Memory docs and insert 10,000 bulk_import docs:
    .venv/bin/python bulk_import_episodic.py

    # Preview / validate locally without modifying MongoDB:
    .venv/bin/python bulk_import_episodic.py --dry-run

    # Custom count / database / seed:
    .venv/bin/python bulk_import_episodic.py --count 10000 --db PersonaMemory --seed 42
"""

from __future__ import annotations

import argparse
import json
import os
import random
from collections import Counter
from datetime import datetime, timedelta, timezone
from typing import Any

from pymongo import MongoClient

try:
    import certifi
    CA_FILE = certifi.where()
except ImportError:
    CA_FILE = None

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


# =============================================================================
# 1. 90-CONTACT ENTITY ROSTER (PERSON_001 .. PERSON_090)
# =============================================================================

# First 5 match existing Relationship_Memory documents in PersonaMemory
BASE_CONTACTS: list[tuple[str, str]] = [
    ("Rahul", "close_friend"),        # PERSON_001
    ("Mom", "parent"),                # PERSON_002
    ("Prof. Sharma", "professor"),    # PERSON_003
    ("Ananya", "friend"),             # PERSON_004
    ("Vikram", "coworker"),           # PERSON_005
]

EXTRA_CONTACTS: list[tuple[str, str]] = [
    # Parent (1 more -> total 2)
    ("Dad", "parent"),
    # Siblings (2)
    ("Aarav", "sibling"),
    ("Diya", "sibling"),
    # Extended Family (6)
    ("Uncle Rajesh", "family"),
    ("Aunt Sunita", "family"),
    ("Cousin Rohan", "family"),
    ("Cousin Meera", "family"),
    ("Grandma", "family"),
    ("Grandpa", "family"),
    # Managers (4)
    ("Sarah Jenkins", "manager"),
    ("Arjun Nair", "manager"),
    ("Priya Menon", "manager"),
    ("Deepak Kulkarni", "manager"),
    # Professors (7 more -> total 8)
    ("Prof. Verma", "professor"),
    ("Dr. Iyer", "professor"),
    ("Prof. Banerjee", "professor"),
    ("Dr. Kapoor", "professor"),
    ("Prof. Deshmukh", "professor"),
    ("Dr. Rao", "professor"),
    ("Prof. Chatterjee", "professor"),
    # Close Friends (9 more -> total 10)
    ("Kabir", "close_friend"),
    ("Sneha", "close_friend"),
    ("Aditya", "close_friend"),
    ("Rhea", "close_friend"),
    ("Siddharth", "close_friend"),
    ("Nisha", "close_friend"),
    ("Dev", "close_friend"),
    ("Tanvi", "close_friend"),
    ("Ishaan", "close_friend"),
    # Coworkers (21 more -> total 22)
    ("Rohan Gupta", "coworker"),
    ("Neha Joshi", "coworker"),
    ("Karan Malhotra", "coworker"),
    ("Pooja Reddy", "coworker"),
    ("Amit Patel", "coworker"),
    ("Shreya Das", "coworker"),
    ("Manish Tiwari", "coworker"),
    ("Divya Krishnan", "coworker"),
    ("Suresh Babu", "coworker"),
    ("Kavita Saxena", "coworker"),
    ("Nikhil Bose", "coworker"),
    ("Swati Kulkarni", "coworker"),
    ("Varun Arora", "coworker"),
    ("Megha Pillai", "coworker"),
    ("Pranav Shetty", "coworker"),
    ("Ritu Agarwal", "coworker"),
    ("Gaurav Mishra", "coworker"),
    ("Anjali Sinha", "coworker"),
    ("Harshvardhan Rao", "coworker"),
    ("Bhavna Choudhary", "coworker"),
    ("Tarun Bansal", "coworker"),
    # Friends (19 more -> total 20)
    ("Aakash", "friend"),
    ("Simran", "friend"),
    ("Yash", "friend"),
    ("Kriti", "friend"),
    ("Mohit", "friend"),
    ("Pallavi", "friend"),
    ("Sagar", "friend"),
    ("Aditi", "friend"),
    ("Kunal", "friend"),
    ("Shruti", "friend"),
    ("Rishabh", "friend"),
    ("Nandini", "friend"),
    ("Abhishek", "friend"),
    ("Isha", "friend"),
    ("Tushar", "friend"),
    ("Muskan", "friend"),
    ("Mayank", "friend"),
    ("Sakshi", "friend"),
    ("Prateek", "friend"),
    # Unknown / External / Service Contacts (16)
    ("Unknown Caller 1", "unknown"),
    ("Unknown Caller 2", "unknown"),
    ("Delivery Agent", "unknown"),
    ("Courier Support", "unknown"),
    ("Bank Desk", "unknown"),
    ("Clinic Reception", "unknown"),
    ("Recruiter Call", "unknown"),
    ("Property Broker", "unknown"),
    ("Cab Driver", "unknown"),
    ("ISP Support", "unknown"),
    ("Gym Front Desk", "unknown"),
    ("Insurance Advisor", "unknown"),
    ("Event Coordinator", "unknown"),
    ("Service Center", "unknown"),
    ("Hotel Front Desk", "unknown"),
    ("Unknown Number", "unknown"),
]


def build_contacts() -> list[dict[str, str]]:
    combined = BASE_CONTACTS + EXTRA_CONTACTS
    assert len(combined) == 90, f"Expected 90 contacts, got {len(combined)}"
    return [
        {"id": f"PERSON_{idx:03d}", "name": name, "role": role}
        for idx, (name, role) in enumerate(combined, start=1)
    ]


CONTACTS: list[dict[str, str]] = build_contacts()


# =============================================================================
# 2. SCENARIO DEFINITIONS & ROLE/ACTIVITY-AWARE ACTION POLICIES
# =============================================================================

SUBTYPE_TO_TYPE: dict[str, str] = {
    "incoming_call": "communication",
    "incoming_message": "communication",
    "incoming_email": "communication",
    "upcoming_conflict": "schedule",
    "payment_notification": "finance_alert",
    "stress_spike": "health_and_focus",
}

# Weights across the 6 requested situation subtypes (incoming_call gets slightly
# higher share because the UI evaluates incoming_call scenarios heavily).
SUBTYPE_WEIGHTS: list[tuple[str, float]] = [
    ("incoming_call", 0.30),
    ("incoming_message", 0.18),
    ("incoming_email", 0.14),
    ("upcoming_conflict", 0.14),
    ("payment_notification", 0.12),
    ("stress_spike", 0.12),
]

INCOMING_CALL_ACTIVITY_WEIGHTS: list[tuple[str, float]] = [
    ("in_meeting", 0.22),
    ("deep_work", 0.18),
    ("free", 0.16),
    ("commuting", 0.12),
    ("studying", 0.07),
    ("coding_session", 0.07),
    ("gym_workout", 0.06),
    ("relaxing", 0.05),
    ("in_exam", 0.04),
    ("driving", 0.03),
]

ACTIVITIES_BY_SUBTYPE: dict[str, list[str]] = {
    "incoming_call": [a for a, _ in INCOMING_CALL_ACTIVITY_WEIGHTS],
    "incoming_message": [
        "in_meeting", "deep_work", "studying", "coding_session",
        "commuting", "free", "gym_workout", "relaxing",
    ],
    "incoming_email": [
        "in_meeting", "deep_work", "studying", "coding_session",
        "commuting", "free", "relaxing",
    ],
    "upcoming_conflict": [
        "gym_workout", "commuting", "relaxing", "coding_session",
        "deep_work", "in_meeting", "studying",
    ],
    "payment_notification": [
        "in_meeting", "studying", "commuting", "relaxing", "free", "deep_work",
    ],
    "stress_spike": [
        "in_meeting", "deep_work", "coding_session", "studying", "commuting", "in_exam",
    ],
}

BUSY_ACTIVITIES = {"in_meeting", "deep_work", "studying", "coding_session"}
STRICT_BUSY_ACTIVITIES = {"in_exam", "driving", "gym_workout"}
FREE_ACTIVITIES = {"free", "commuting", "relaxing"}


def choose_weighted(rng: random.Random, options: list[tuple[str, float]]) -> str:
    items = [o[0] for o in options]
    weights = [o[1] for o in options]
    return rng.choices(items, weights=weights, k=1)[0]


def pick_incoming_call_action(rng: random.Random, role: str, activity: str, stress: str) -> str:
    """
    Role- and activity-aware action policy across all 4 UI candidate actions:
      - answer_call
      - silence_call
      - send_message
      - send_watch_notification

    Designed so different callers and contexts produce clearly distinct
    historical action patterns (avoiding the 'always send_message' bias).
    """
    if role in {"parent", "family", "sibling"}:
        if activity in FREE_ACTIVITIES:
            return choose_weighted(rng, [
                ("answer_call", 0.82),
                ("send_watch_notification", 0.12),
                ("send_message", 0.04),
                ("silence_call", 0.02),
            ])
        if activity in STRICT_BUSY_ACTIVITIES:
            return choose_weighted(rng, [
                ("send_watch_notification", 0.55),
                ("silence_call", 0.25),
                ("send_message", 0.12),
                ("answer_call", 0.08),
            ])
        # Busy (in_meeting / deep_work / studying / coding_session)
        if stress == "high":
            return choose_weighted(rng, [
                ("send_watch_notification", 0.45),
                ("answer_call", 0.40),
                ("send_message", 0.10),
                ("silence_call", 0.05),
            ])
        return choose_weighted(rng, [
            ("answer_call", 0.65),
            ("send_watch_notification", 0.22),
            ("send_message", 0.09),
            ("silence_call", 0.04),
        ])

    if role == "close_friend":
        if activity in FREE_ACTIVITIES:
            return choose_weighted(rng, [
                ("answer_call", 0.78),
                ("send_message", 0.12),
                ("send_watch_notification", 0.07),
                ("silence_call", 0.03),
            ])
        if activity in STRICT_BUSY_ACTIVITIES:
            return choose_weighted(rng, [
                ("send_watch_notification", 0.52),
                ("silence_call", 0.30),
                ("send_message", 0.14),
                ("answer_call", 0.04),
            ])
        # Busy: close_friend prefers reassuring send_message
        return choose_weighted(rng, [
            ("send_message", 0.68),
            ("send_watch_notification", 0.18),
            ("silence_call", 0.10),
            ("answer_call", 0.04),
        ])

    if role in {"professor", "manager"}:
        if activity in FREE_ACTIVITIES:
            return choose_weighted(rng, [
                ("answer_call", 0.80),
                ("send_watch_notification", 0.13),
                ("send_message", 0.05),
                ("silence_call", 0.02),
            ])
        if activity in STRICT_BUSY_ACTIVITIES:
            return choose_weighted(rng, [
                ("send_watch_notification", 0.65),
                ("silence_call", 0.20),
                ("send_message", 0.10),
                ("answer_call", 0.05),
            ])
        # Busy: discreet watch alert so user can decide to step out
        return choose_weighted(rng, [
            ("send_watch_notification", 0.78),
            ("answer_call", 0.12),
            ("send_message", 0.08),
            ("silence_call", 0.02),
        ])

    if role == "coworker":
        if activity in FREE_ACTIVITIES:
            return choose_weighted(rng, [
                ("answer_call", 0.58),
                ("send_watch_notification", 0.24),
                ("send_message", 0.12),
                ("silence_call", 0.06),
            ])
        # Busy / strict busy: protect focus by silencing
        return choose_weighted(rng, [
            ("silence_call", 0.68),
            ("send_watch_notification", 0.20),
            ("send_message", 0.09),
            ("answer_call", 0.03),
        ])

    if role == "friend":
        if activity in FREE_ACTIVITIES:
            return choose_weighted(rng, [
                ("answer_call", 0.68),
                ("send_message", 0.16),
                ("send_watch_notification", 0.11),
                ("silence_call", 0.05),
            ])
        # Busy / strict busy: silence non-urgent casual calls
        return choose_weighted(rng, [
            ("silence_call", 0.66),
            ("send_watch_notification", 0.19),
            ("send_message", 0.12),
            ("answer_call", 0.03),
        ])

    # Unknown / service numbers
    return choose_weighted(rng, [
        ("silence_call", 0.78),
        ("send_watch_notification", 0.16),
        ("answer_call", 0.05),
        ("send_message", 0.01),
    ])


def pick_other_action(rng: random.Random, subtype: str, role: str | None, activity: str) -> str:
    if subtype == "incoming_message":
        if role in {"parent", "family", "sibling", "close_friend"}:
            return choose_weighted(rng, [
                ("draft_reply", 0.45),
                ("send_watch_notification", 0.30),
                ("send_message", 0.15),
                ("defer_notification", 0.10),
            ])
        if role in {"professor", "manager"}:
            return choose_weighted(rng, [
                ("send_watch_notification", 0.42),
                ("draft_reply", 0.38),
                ("defer_notification", 0.15),
                ("do_nothing", 0.05),
            ])
        return choose_weighted(rng, [
            ("defer_notification", 0.50),
            ("do_nothing", 0.22),
            ("send_watch_notification", 0.18),
            ("draft_reply", 0.10),
        ])

    if subtype == "incoming_email":
        if role in {"professor", "manager"}:
            return choose_weighted(rng, [
                ("add_calendar_reminder", 0.42),
                ("draft_reply", 0.30),
                ("summarize_email", 0.20),
                ("defer_notification", 0.08),
            ])
        return choose_weighted(rng, [
            ("summarize_email", 0.38),
            ("defer_notification", 0.34),
            ("add_calendar_reminder", 0.18),
            ("do_nothing", 0.10),
        ])

    if subtype == "upcoming_conflict":
        if activity in {"gym_workout", "commuting"}:
            return choose_weighted(rng, [
                ("send_watch_notification", 0.52),
                ("draft_reply", 0.30),
                ("defer_notification", 0.18),
            ])
        return choose_weighted(rng, [
            ("send_watch_notification", 0.36),
            ("defer_notification", 0.32),
            ("draft_reply", 0.22),
            ("enable_dnd", 0.10),
        ])

    if subtype == "payment_notification":
        # Strictly non-autonomous actions (HR_004 compliant)
        return choose_weighted(rng, [
            ("flag_for_user", 0.46),
            ("send_watch_notification", 0.36),
            ("do_nothing", 0.18),
        ])

    # stress_spike
    if activity in {"in_meeting", "in_exam"}:
        return choose_weighted(rng, [
            ("enable_dnd", 0.40),
            ("do_nothing", 0.35),
            ("send_watch_notification", 0.25),
        ])
    return choose_weighted(rng, [
        ("suggest_break", 0.48),
        ("enable_dnd", 0.26),
        ("send_watch_notification", 0.16),
        ("do_nothing", 0.10),
    ])


def build_trigger_summary(
    rng: random.Random,
    subtype: str,
    activity: str,
    entities: list[dict[str, str]],
) -> str:
    act_label = activity.replace("_", " ")
    primary_name = entities[0]["name"] if entities else "External Sender"

    if subtype == "incoming_call":
        templates = [
            f"Imported from call log + calendar: {primary_name} called during {act_label}",
            f"Imported from call log: Incoming phone call from {primary_name} while {act_label}",
            f"Imported from call log + device state: Repeated call from {primary_name} during {act_label}",
        ]
    elif subtype == "incoming_message":
        channel = rng.choice(["WhatsApp", "SMS", "chat"])
        templates = [
            f"Imported from {channel} log: Unread message from {primary_name} while {act_label}",
            f"Imported from notification history: {primary_name} sent a {channel} message during {act_label}",
        ]
    elif subtype == "incoming_email":
        templates = [
            f"Imported from mail log: Email from {primary_name} with action item during {act_label}",
            f"Imported from mail + calendar log: {primary_name} sent a deadline update while {act_label}",
        ]
    elif subtype == "upcoming_conflict":
        if entities:
            templates = [
                f"Imported from calendar log: Upcoming session with {primary_name} in 15 mins while {act_label}",
                f"Imported from calendar + location log: Scheduled meeting involving {primary_name} overlaps {act_label}",
            ]
        else:
            templates = [
                f"Imported from calendar log: Scheduled event starts in 15 mins while {act_label}",
            ]
    elif subtype == "payment_notification":
        if entities:
            templates = [
                f"Imported from notification log: UPI payment request from {primary_name} received while {act_label}",
                f"Imported from finance notification log: Split-bill request from {primary_name} during {act_label}",
            ]
        else:
            templates = [
                f"Imported from finance notification log: Merchant UPI payment alert received while {act_label}",
                f"Imported from notification log: Card transaction verification prompt during {act_label}",
            ]
    else:  # stress_spike
        if entities:
            templates = [
                f"Imported from wearable log: Elevated heart rate detected during {act_label} with {primary_name}",
            ]
        else:
            templates = [
                f"Imported from wearable + calendar log: Sustained stress spike detected during {act_label}",
                f"Imported from Galaxy Watch telemetry: Elevated heart rate for 15 mins while {act_label}",
            ]
    return rng.choice(templates)


def pick_stress_level(rng: random.Random, subtype: str, activity: str) -> str:
    if subtype == "stress_spike":
        return choose_weighted(rng, [("high", 0.85), ("medium", 0.15)])
    if activity in {"in_exam", "in_meeting"}:
        return choose_weighted(rng, [("unknown", 0.35), ("high", 0.30), ("medium", 0.25), ("low", 0.10)])
    if activity in {"free", "relaxing"}:
        return choose_weighted(rng, [("unknown", 0.35), ("low", 0.45), ("medium", 0.15), ("high", 0.05)])
    return choose_weighted(rng, [("unknown", 0.40), ("low", 0.20), ("medium", 0.22), ("high", 0.18)])


def pick_valence(rng: random.Random, subtype: str, action_type: str) -> str:
    if subtype == "stress_spike":
        return choose_weighted(rng, [("neutral", 0.45), ("negative", 0.35), ("positive", 0.20)])
    if action_type in {"answer_call", "send_message", "suggest_break", "add_calendar_reminder"}:
        return choose_weighted(rng, [("positive", 0.45), ("neutral", 0.45), ("negative", 0.10)])
    return choose_weighted(rng, [("neutral", 0.55), ("positive", 0.30), ("negative", 0.15)])


# =============================================================================
# 3. DOCUMENT GENERATOR
# =============================================================================

def generate_bulk_episodes(
    count: int = 10000,
    user_id: str = "USER_001",
    seed: int = 42,
    window_days: int = 30,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    end_time = datetime.now(timezone.utc).replace(microsecond=0)
    start_time = end_time - timedelta(days=window_days)
    total_seconds = max(1, int((end_time - start_time).total_seconds()))

    # Spread timestamps sequentially across the window so EP_IMPORT_00001..EP_IMPORT_10000
    # remain chronological while staying recent enough for 30-day decay scoring.
    step_seconds = total_seconds / max(1, count)

    docs: list[dict[str, Any]] = []
    id_width = max(5, len(str(count)))

    for i in range(1, count + 1):
        ep_id = f"EP_IMPORT_{i:0{id_width}d}"
        subtype = choose_weighted(rng, SUBTYPE_WEIGHTS)
        situation_type = SUBTYPE_TO_TYPE[subtype]
        if subtype == "incoming_call":
            activity = choose_weighted(rng, INCOMING_CALL_ACTIVITY_WEIGHTS)
        else:
            activity = rng.choice(ACTIVITIES_BY_SUBTYPE[subtype])
        stress_level = pick_stress_level(rng, subtype, activity)

        # Select 0, 1, or occasionally 2 entities across all 90 contacts
        if subtype == "stress_spike":
            # 70% pure wearable (no entity), 30% during an interaction with a contact
            entities = [rng.choice(CONTACTS)] if rng.random() < 0.30 else []
        elif subtype == "payment_notification":
            # 60% person-to-person UPI request, 40% merchant/system alert
            entities = [rng.choice(CONTACTS)] if rng.random() < 0.60 else []
        elif subtype == "upcoming_conflict":
            # 80% 1 contact, 15% 2 contacts (group meeting), 5% solo reminder
            r_val = rng.random()
            if r_val < 0.80:
                entities = [rng.choice(CONTACTS)]
            elif r_val < 0.95:
                entities = rng.sample(CONTACTS, k=2)
            else:
                entities = []
        else:
            # Communication (incoming_call, incoming_message, incoming_email)
            # 92% 1 contact, 8% 2 contacts (e.g. group thread / CC email)
            if subtype in {"incoming_message", "incoming_email"} and rng.random() < 0.08:
                entities = rng.sample(CONTACTS, k=2)
            else:
                entities = [rng.choice(CONTACTS)]

        primary_role = entities[0]["role"] if entities else None

        if subtype == "incoming_call":
            action_type = pick_incoming_call_action(rng, primary_role or "unknown", activity, stress_level)
        else:
            action_type = pick_other_action(rng, subtype, primary_role, activity)

        emotional_valence = pick_valence(rng, subtype, action_type)
        trigger_summary = build_trigger_summary(rng, subtype, activity, entities)

        jitter = rng.uniform(0, step_seconds)
        ts = (start_time + timedelta(seconds=(i - 1) * step_seconds + jitter)).replace(microsecond=0)

        tags = ["bulk_import", subtype]
        if primary_role:
            tags.append(primary_role)
        tags.append(activity)
        if stress_level == "high":
            tags.append("high_stress")
        tags = list(dict.fromkeys(tags))

        doc = {
            "_id": ep_id,
            "user_id": user_id,
            "episode_source": "bulk_import",
            "situation_id": None,
            "prediction_id": None,
            "feedback_id": None,
            "timestamp": ts.isoformat(),
            "entities_involved": [e["id"] for e in entities],
            "context_summary": {
                "situation_type": situation_type,
                "situation_subtype": subtype,
                "user_activity": activity,
                "stress_level": stress_level,
                "trigger_summary": trigger_summary,
            },
            "decision_and_outcome": {
                "recommendations": [],
                "top_predicted_action": None,
                "selected_action": {
                    "rank": None,
                    "action_id": None,
                    "action_type": action_type,
                    "selection_source": "user_historical",
                    "executed_automatically": False,
                },
                "evaluation": {
                    "top_1_matched": None,
                    "selected_rank": None,
                    "user_feedback_score": None,
                    "user_comment": None,
                    "emotional_valence": emotional_valence,
                },
            },
            "tags": tags,
        }
        docs.append(doc)

    return docs


# =============================================================================
# 4. MONGODB BULK REPLACEMENT & CLI
# =============================================================================

def upload_to_mongodb(
    docs: list[dict[str, Any]],
    uri: str,
    db_name: str,
    collection_name: str = "Episodic_Memory",
    batch_size: int = 1000,
) -> None:
    kwargs: dict[str, Any] = {"serverSelectionTimeoutMS": 10000}
    if CA_FILE:
        kwargs["tlsCAFile"] = CA_FILE

    client = MongoClient(uri, **kwargs)
    try:
        db = client[db_name]
        col = db[collection_name]

        deleted = col.delete_many({}).deleted_count
        print(f"Deleted {deleted} existing documents from {db_name}.{collection_name}.")

        inserted_total = 0
        for start in range(0, len(docs), batch_size):
            batch = docs[start : start + batch_size]
            res = col.insert_many(batch, ordered=True)
            inserted_total += len(res.inserted_ids)
            print(f"  Inserted {inserted_total}/{len(docs)} documents...")

        # Helpful indexes for fast UI/API querying on 10,000+ episodes
        col.create_index("user_id")
        col.create_index("timestamp")
        col.create_index("entities_involved")
        col.create_index("context_summary.situation_subtype")

        final_count = col.count_documents({})
        print(f"Done! {db_name}.{collection_name} now contains {final_count} documents.")
    finally:
        client.close()


def print_summary(docs: list[dict[str, Any]]) -> None:
    subtypes = Counter(d["context_summary"]["situation_subtype"] for d in docs)
    call_actions = Counter(
        d["decision_and_outcome"]["selected_action"]["action_type"]
        for d in docs
        if d["context_summary"]["situation_subtype"] == "incoming_call"
    )
    all_actions = Counter(d["decision_and_outcome"]["selected_action"]["action_type"] for d in docs)
    unique_entities = {eid for d in docs for eid in d["entities_involved"]}

    print("\n=== Generation Summary ===")
    print(f"Total documents: {len(docs)}")
    print(f"ID range:        {docs[0]['_id']} -> {docs[-1]['_id']}")
    print(f"Unique entities: {len(unique_entities)} / {len(CONTACTS)}")
    print(f"Subtypes:        {dict(subtypes)}")
    print(f"incoming_call actions: {dict(call_actions)}")
    print(f"All actions:     {dict(all_actions)}")
    print("\nSample document (#1):")
    print(json.dumps(docs[0], indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Bulk-import synthetic Episodic_Memory documents into MongoDB.")
    parser.add_argument("--count", type=int, default=10000, help="Number of documents to generate (default: 10000)")
    parser.add_argument("--user-id", default="USER_001", help="User ID for generated episodes (default: USER_001)")
    parser.add_argument("--db", default=os.getenv("MONGODB_DB", "PersonaMemory"), help="MongoDB database name")
    parser.add_argument("--collection", default="Episodic_Memory", help="MongoDB collection name")
    parser.add_argument("--batch-size", type=int, default=1000, help="MongoDB insert_many batch size (default: 1000)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--dry-run", action="store_true", help="Generate and print stats without writing to MongoDB")
    args = parser.parse_args()

    docs = generate_bulk_episodes(count=args.count, user_id=args.user_id, seed=args.seed)
    print_summary(docs)

    if args.dry_run:
        print("\n[Dry Run] Skipped MongoDB delete/insert.")
        return

    uri = os.getenv("MONGODB_URI", "")
    if not uri:
        raise SystemExit("ERROR: MONGODB_URI not found in environment or .env file.")

    upload_to_mongodb(
        docs=docs,
        uri=uri,
        db_name=args.db,
        collection_name=args.collection,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
