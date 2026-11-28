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

Put in `.env`: `OPENROUTER_API_KEY=...` and `PREDICTOR_MODEL=<the model id that worked in your first call>`.
The first run with `--embedder local` downloads a ~90 MB embedding model.

## Run

```
python run_demo.py --snapshot data/snapshots/snapshot_busy.json --memory data/persona_A
python explain.py  --snapshot data/snapshots/snapshot_busy.json --memory data/persona_A   # WHY it came out so
python run_demo.py ... --embedder none      # skip RAG (structured episode matching only)
python run_demo.py ... --json               # full output incl. debug
python -m pytest -q                         # tests use stand-ins from tests/fakes.py, no API key needed
python eval/run_eval.py                     # mini evaluation with the real LLM
uvicorn api:app --port 8010                 # POST /predict for the action block
```

## Output

`PredictionOutput` in `schemas.py` (schema_version 1.1). `recommendations` follows EP_045:
`rank, action_id, action_type, preference_score, parameters, reason, evidence`, plus
`needs_confirmation` / `confirmation_rule`, and for `send_message`: `parameters.channel`
(first text channel in the relationship's preferred_channels), `draft` (English) and
`draft_source` ("llm" or "template_fallback"). When `status` is "refused" there is no
`top_predicted_action`; `refusal.close_candidates` names the actions it could not separate.

## When the memory model changes

See the table in the previous README: field renames go in `schema_adapter.PATHS`, new value
conditions in `retrieval.CONDITION_CHECKS`, triggers/flags in `snapshot_utils`, hard rules in
`config.HARD_RULE_EFFECTS`, weights in `config.py`.

## Known limits

1. Real LLM quality has not been measured here: tests mock the HTTP layer. Run `explain.py`
   on your scenarios and tune the prompt and `config.py`.
2. The English check is by rules (non-Latin letters, emoji, invented words/times). It cannot
   detect Hinglish written in Latin letters; that relies on the prompt.
3. The message is only a proposal; `[time]`-style placeholders are never produced, the time
   comes from the calendar event's end time, or no time is mentioned.
4. Constants (weights, thresholds) are guesses; tune them on labelled scenarios in `eval/`.
5. `MongoChromaMemoryStore` is still an untested skeleton.
6. Only `incoming_call` is supported.