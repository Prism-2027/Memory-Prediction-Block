import os

from pymongo import MongoClient

uri = os.environ.get("MONGODB_URI")

if not uri:
    raise RuntimeError("MONGODB_URI is not set. Add it to .env before running this script.")

client = MongoClient(uri, serverSelectionTimeoutMS=10_000)
try:
    client.admin.command("ping")
    database_names = client.list_database_names()
    user_databases = [name for name in database_names if name not in {"admin", "config", "local"}]

    for database_name in user_databases:
        collection_names = client[database_name].list_collection_names()
        collections = ", ".join(collection_names) if collection_names else "(no collections)"
        print(f"{database_name}: {collections}")
finally:
    client.close()
