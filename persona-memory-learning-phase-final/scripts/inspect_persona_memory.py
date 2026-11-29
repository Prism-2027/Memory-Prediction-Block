import os
from collections import Counter

from pymongo import MongoClient


TARGETS = {
    "PersonaMemory": ["Episodic_Memory", "Value_Model", "Relationship_Memory", "Hard_Rules"],
    "LearningPhase": [
        "updated_value_models",
        "diff",
        "orginal_episodic",
        "updated_relationship_memories",
        "updated_episodic",
    ],
    "PredictionLog": ["Prediction_Log"],
}


def describe_collection(collection):
    fields = Counter()
    sampled = 0
    for document in collection.find({}, limit=20):
        sampled += 1
        fields.update(key for key in document if key != "_id")

    field_summary = ", ".join(sorted(fields)) or "(no non-ID fields sampled)"
    print(f"{collection.database.name}.{collection.name}: {collection.count_documents({})} documents; fields: {field_summary}")


uri = os.environ.get("MONGODB_URI")
if not uri:
    raise RuntimeError("MONGODB_URI is not set.")

client = MongoClient(uri, serverSelectionTimeoutMS=10_000)
try:
    client.admin.command("ping")
    for database_name, collection_names in TARGETS.items():
        database = client[database_name]
        for collection_name in collection_names:
            describe_collection(database[collection_name])
finally:
    client.close()
