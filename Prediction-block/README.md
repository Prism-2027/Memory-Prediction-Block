# Prediction Block (RAG + LLM)

Samsung PRISM, Challenge 2. Given a Situation Snapshot and the Persona Memory, predict what the
user will do: a ranked list of actions with probabilities, confidence, evidence citations, an
honest refusal when the evidence is thin, and an English message when a text should be sent.

## How it works

```
snapshot -> retrieval --------------------------------------------  retrieval.py, memory_loader.py
            relationship + matching values (code)
            similar past episodes  (RAG: local embeddings + structured match)
         -> hard-rule gate (ban / needs approval)                    rules.py
         -> role rules: permissions by who is calling                rules.py, role_rules.json
         -> LLM call 1: label evidence (supports/opposes, strength)  labeler.py
         -> validator drops ids the LLM invented                     validator.py
         -> formula: evidence + episodes -> scores -> probabilities  scoring.py
         -> confidence -> predict or refuse                          scoring.py, predict.py
         -> LLM call 2: English message, only if send_message ranks  drafter.py
            #1 or #2; facts and callback time come from code; code
            rejects invented times/places; plain fallback if the LLM fails
```

The LLM never outputs probabilities. Code does the math. Nothing is sent: HR_003 makes the
action block ask the user to approve the message first.

## Setup (Windows, VS Code terminal)

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

Put in `.env`:

| Key | Needed for | Notes |
|---|---|---|
| `OPENROUTER_API_KEY` | always | key for the LLM calls |
| `PREDICTOR_MODEL` | always | model id that worked in your first call (default `openai/gpt-4o-mini`) |
| `EMBEDDER` | api.py | `local` or `none` |
| `MONGODB_URI` | MongoDB memory and/or MongoDB prediction log | never commit the real value |
| `MONGODB_DB` | `--store mongo` | memory database, default `PersonaMemory` |
| `PREDICTION_LOG_DB` | prediction log | default `PredictionLog` |
| `LOG_TO_MONGO` | api.py | `1` = save every `/predict` call to MongoDB |

The first run with `--embedder local` downloads a ~90 MB embedding model.

## Run

```
python scripts/run_demo.py --snapshot data/snapshots/snapshot_busy.json --memory data/persona_A
python scripts/explain.py  --snapshot data/snapshots/snapshot_busy.json --memory data/persona_A   # WHY it came out so
python scripts/run_demo.py ... --embedder none      # skip RAG (structured episode matching only)
python scripts/run_demo.py ... --json               # full output incl. debug
python scripts/run_demo.py ... --store mongo        # read memory from MongoDB instead of JSON files
python scripts/export_action.py --snapshot data/snapshots/snapshot_busy.json --memory data/persona_A   # output for the action block
python scripts/inspect_mongo.py                     # read-only look at the memory database
python scripts/check_role_rules.py --store mongo    # do role_rules.json and the roles in memory match?
python -m pytest -q                         # tests use stand-ins from tests/fakes.py, no API key needed
python eval/run_eval.py                     # mini evaluation with the real LLM
uvicorn prediction_block.api:app --port 8010                 # server for the action block (see API below)
python scripts/try_api.py                           # with the server running: one /predict and one /outcome call
```

## API (`api.py`)

| Endpoint | What it does |
|---|---|
| `GET /health` | `{"ok": true}` |
| `POST /predict` | body `{"snapshot": {...}}` returns `PredictionOutput`. With `LOG_TO_MONGO=1` the prediction is also saved to MongoDB; a logging failure never breaks the response. |
| `POST /outcome` | body `{"prediction_id": "...", "selected_action_type": "...", "user_feedback_score": 1-5 (optional), "comment": "..." (optional)}`. The action block calls it when it knows what the user actually did. 404 = unknown `prediction_id`. |

`api.py` reads `STORE` (json|mongo, default json), `MEMORY_DIR` (json only, default `data/persona_A`),
`EMBEDDER` (local|none, default local) and `LOG_TO_MONGO`. Restart the server after changing `.env`
or `role_rules.json`.

## Output

`PredictionOutput` in `schemas.py` (schema_version 1.1). `recommendations` follows EP_045:
`rank, action_id, action_type, preference_score, parameters, reason, evidence`, plus
`needs_confirmation` / `confirmation_rule`, and for `send_message`: `parameters.channel`
(first text channel in the relationship's preferred_channels), `draft` (English) and
`draft_source` ("llm" or "template_fallback"). When `status` is "refused" there is no
`top_predicted_action`; `refusal.close_candidates` names the actions it could not separate.
`blocked_actions` lists actions removed before scoring and the rule that removed them
(`HR_xxx` for a hard rule, `ROLE_<name>` for a role rule).

## Handing over to the action block (`export_action.py`)

`export_action.py` runs one prediction and writes, into `output/`:

- `prediction_output.json`: the full `PredictionOutput`
- `action_block_input.json`: the same prediction shaped for the action block (top 3 actions + extras)
- `predictions.jsonl`: append-only log of every run (`--no-log` to skip)

Add `--mongo-log` to also save the run to MongoDB, and `--schema-module <name>` to validate the payload
against the action block's schema file. `output/` is git-ignored because the log contains personal data.

## Permissions by who is calling (role rules)

Before scoring, `role_rules.json` can remove an action or require approval depending on the caller's
relationship (for example: a friend's call may be silenced, a manager's call must reach the user).
The team edits the file, no code change is needed:

```json
{ "rules": [
  { "name": "work_superiors", "roles": ["manager", "boss"], "ban": ["silence_call"] },
  { "name": "very_important", "min_importance": 0.9, "ban": ["silence_call"] }
] }
```

- `roles`: values of `identity.role` in Relationship_Memory (case, spaces and `-` are ignored). Any role name works.
- `min_closeness`, `min_trust`, `min_importance` (0 to 1): use scores instead of, or together with, roles. All conditions of a rule must hold.
- `ban`: the action is removed and appears in `blocked_actions` as `ROLE_<name>`. `needs_confirmation`: the action stays, the user must approve it.
- A hard rule (HR_xxx) on the same action wins the label; a ban beats a confirmation.
- A wrong file (unknown action, bad JSON, rule that would hit every caller) raises an error instead of silently switching rules off.
- `python scripts/check_role_rules.py --store mongo` lists every relationship, the rules that hit it, and warns about roles in the file that no relationship has (usually a spelling difference).

These role rules are separate from the soft preferences in Value Memory (for example VAL_003), which only push the ranking.

## Prediction log in MongoDB

The memory database (`PersonaMemory`) is read-only. Predictions go to a separate database:

- Database `PredictionLog`, collection `Prediction_Log` (database name via `PREDICTION_LOG_DB`).
- One document per prediction, `_id = prediction_id`, with `snapshot`, `prediction`, `action_block_input`,
  `run` (store, embedder, model, schema_version) and an `outcomes` array.
- `outcomes` is filled by `POST /outcome` (or `MongoPredictionLog.record_outcome`). It stays empty until the
  action block reports what the user did.
- A document is about 7 to 13 KB (average ~11 KB).
- The user needs `readWrite` on the `PredictionLog` database. Indexes: `situation_id`, `user_id`, `logged_at`.
- The action block's FeedbackRecord has no `prediction_id`, so it must send the `prediction_id` it got from
  `/predict`; otherwise outcomes can only be matched through `situation_id`.

## When the memory model changes

Field renames go in `schema_adapter.PATHS`, new value conditions in `retrieval.CONDITION_CHECKS`,
triggers/flags in `snapshot_utils`, hard rules in `config.HARD_RULE_EFFECTS`, role rules in
`role_rules.json`, weights in `config.py`.

## Known limits

1. Real LLM quality has not been measured here: tests mock the HTTP layer. Run `explain.py`
   on your scenarios and tune the prompt and `config.py`.
2. The English check is by rules (non-Latin letters, emoji, invented words/times). It cannot
   detect Hinglish written in Latin letters; that relies on the prompt.
3. The message is only a proposal; `[time]`-style placeholders are never produced, the time
   comes from the calendar event's end time, or no time is mentioned.
4. Constants (weights, thresholds) are guesses; tune them on labelled scenarios in `eval/`.
5. `MongoMemoryStore` reads memory from MongoDB once at start-up (restart to pick up changes);
   ChromaDB is not used. `MongoPredictionLog` has no automated test yet, only manual runs.
6. Only `incoming_call` is supported.
7. The same snapshot can give a different top action between runs, because the LLM labels the
   evidence slightly differently each time.
8. Role rules only know the roles that exist in Relationship_Memory; a caller with no relationship
   record gets no role rule.