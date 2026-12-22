# PersonaMemory — Memory & Prediction Block (Samsung PRISM)

An explainable, real-time personal digital twin engine built for **Samsung PRISM**. PersonaMemory ingests live situational context from a Perception Module, retrieves hybrid episodic/relationship/value memories from MongoDB Atlas, applies hard-rule and role-based guardrails, logs ranked predictions for an external **Action Block**, and updates long-term memory automatically via **MongoDB Atlas Change Streams** when the Action Block executes an action and writes feedback.

---

## System Architecture

```mermaid
flowchart LR
    P["Perception Module / UI Trigger"] --> A["Phase A: Perception + Prediction Block"]
    A --> DB1[("PersonaMemory.Perception")]
    A --> DB2[("PersonaMemory.Prediction_Log<br/>(awaiting_feedback)")]
    DB2 --> AB["External Action Block Team"]
    AB --> DB3[("PersonaMemory.Feedback<br/>(actual executed_action)")]
    DB3 -- "Real-time Change Stream (<300ms)" --> L["feedback_listener.py"]
    L --> B["Phase B: Atomic Feedback Processor"]
    B --> DB4[("PersonaMemory.Episodic_Memory")]
    B --> DB5[("PersonaMemory.Relationship_Memory<br/>(Live EMA Updates)")]
    B --> DB6[("PersonaMemory.Value_Model<br/>(Live S/K Attribution)")]
    B --> DB2
```

---

## Repository Structure

```text
PersonaMemory-PRISM/
├── run_all.py                       # Unified single-command launcher (Listener + API + UI)
├── UI.py                            # Streamlit Control Center & 9:16 Galaxy S25 Simulator
├── api.py                           # HTTP Perception Endpoint (Starlette + Uvicorn, :8000)
├── feedback_listener.py             # Real-time MongoDB Change Stream worker
├── engine.py                        # Compatibility facade re-exporting `core/*`
├── core/
│   ├── __init__.py                  # Package exports
│   ├── config.py                    # Env vars, canonical actions, role priors, guardrails & prompts
│   ├── db.py                        # MongoDB client, schema helpers, normalizer & action builders
│   ├── retrieval.py                 # MiniLM Hybrid RAG, value pre-filtering & role rules
│   ├── predictor.py                 # Hard rules, LLM/heuristic evidence labeler & Softmax scoring
│   ├── memory_updates.py            # Live EMA Relationship_Memory & Value_Model S/K updates
│   └── pipeline.py                  # Phase A, atomic Phase B processor & autopilot flows
├── scripts/
│   ├── bulk_import_episodic.py      # Generates 10,000 bulk episodic memory records (90 contacts)
│   ├── bulk_import_relationships.py # Generates 90 contact relationship memory documents
│   └── bulk_import_values.py        # Generates 40 soft value model documents
├── settings/
│   └── role_rules.json              # Configurable role-based guardrail overrides
├── .streamlit/
│   └── config.toml                  # Streamlit theme configuration
├── requirements.txt
├── .env.example
└── .gitignore
```

---

## Quick Start

### 1. Create Virtual Environment & Install Dependencies
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure Environment Variables
```bash
cp .env.example .env
# Edit .env and add your MongoDB Atlas MONGODB_URI (and optional OPENROUTER_API_KEY)
```

### 3. Run Everything Together (Recommended)
Start the **Change Stream Listener**, **Perception HTTP API (`:8000`)**, and **Streamlit Control Center (`:8501`)** with one command:

```bash
python run_all.py
```

Optional flags:
```bash
python run_all.py --api-port 8000 --ui-port 8501
python run_all.py --no-api         # Run only Change Stream Listener + Streamlit UI
python run_all.py --no-ui          # Run headless backend (Listener + Perception API)
```

Press `Ctrl+C` once to stop all services cleanly.

---

## Running Services Individually (Optional)

| Service | Command | Default Endpoint / Role |
|---|---|---|
| **Change Stream Listener** | `python feedback_listener.py` | Watches `PersonaMemory.Feedback` for Action Block inserts (`--once` for catch-up sweep only) |
| **Perception HTTP API** | `uvicorn api:app --host 0.0.0.0 --port 8000` | `POST http://localhost:8000/predict`, `GET /health` |
| **Control Center UI** | `streamlit run UI.py` | `http://localhost:8501` |

---

## Seeding Synthetic Data (Optional)

Run the bulk seeders inside `scripts/` to initialize a fresh `PersonaMemory` database with 90 contacts, 10,000 varied episodes across 6 situation types, and 40 soft values:

```bash
python scripts/bulk_import_episodic.py
python scripts/bulk_import_relationships.py
python scripts/bulk_import_values.py
```

---

## Key Capabilities

- **6 Supported Situation Types:** `incoming_call`, `incoming_message`, `incoming_email`, `upcoming_conflict`, `payment_notification`, and `stress_spike`.
- **2-Ring Call Frequency Gate:** Single-ring calls (`call_frequency == 1`) log Perception with no autonomous intervention; calls with `call_frequency >= 2` trigger prediction and Action Block handoff at Ring 2.
- **Hybrid RAG & Guardrails:** Local `all-MiniLM-L6-v2` semantic + structured retrieval with value exception filtering, hard-rule bans/confirmations (`Hard_Rules`), and `settings/role_rules.json`.
- **Decoupled Action Block Integration:** Phase A writes ranked suggestions to `PersonaMemory.Prediction_Log` (`lifecycle_status: "awaiting_feedback"`). When the Action Block inserts the executed action into `PersonaMemory.Feedback` matching `situation_id`, `feedback_listener.py` wakes via Change Streams, atomically locks the record (`processed: true`), creates the live `Episodic_Memory` document, and updates `Relationship_Memory` (EMA) and `Value_Model` ($S$/$K$).
