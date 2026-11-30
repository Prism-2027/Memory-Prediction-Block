# PersonaMemory learning-phase reconstruction

This project reads `PersonaMemory` and `PredictionLog`, then writes derived
artifacts into `LearningPhase`. Source collections are never changed.

## Setup

1. Create and activate a local virtual environment:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

2. Copy `.env.example` to `.env` and set `MONGODB_URI`.
3. Optionally set `OPENROUTER_API_KEY`. Without it, deterministic explanations
   are used; scoring never depends on an LLM.
4. Preview the run:

```sh
source .venv/bin/activate
set -a; source .env; set +a
python scripts/rebuild_learning_phase.py
```

4. Apply it to MongoDB:

```sh
source .venv/bin/activate
set -a; source .env; set +a
python scripts/rebuild_learning_phase.py --apply
```

The run writes these collections and matching JSON files in `output/learning_phase`:

- `source_episodic_snapshot`
- `updated_episodic`
- `updated_relationship_memories`
- `updated_value_models`
- `diff`

The MongoDB source endpoints are `PersonaMemory` and `PredictionLog`; the
derived endpoint is `LearningPhase`.

## Read-only HTTP endpoints

Start the API after loading `.env`:

```sh
source .venv/bin/activate
set -a; source .env; set +a
python -m uvicorn scripts.api_server:app --reload
```

- `GET /persona-memory/{episodic|relationships|values|hard-rules}` reads the PersonaMemory source.
- `GET /prediction-log/{situation_id}/best` returns the highest-confidence prediction and the selected rank-3/4 option.
