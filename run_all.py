"""run_all.py — Unified Launcher for PersonaMemory (Samsung PRISM).

Starts and coordinates all 3 services in a single command:
  1. [LISTENER]  feedback_listener.py   — Real-time MongoDB Atlas Change Stream worker for Action Block Feedback
  2. [API]       uvicorn api:app        — Perception Module HTTP API endpoint (default: http://localhost:8000)
  3. [UI]        streamlit run UI.py    — PersonaMemory Control Center & 9:16 Galaxy Simulator (default: http://localhost:8501)

Press Ctrl+C once to gracefully stop all running services together.

Usage:
    python run_all.py
    python run_all.py --api-port 8000 --ui-port 8501
    python run_all.py --no-api            # Start only Change Stream Listener + Streamlit UI
"""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent

ANSI_COLORS = {
    "LISTENER": "\033[96m",  # Cyan
    "API": "\033[93m",       # Yellow
    "UI": "\033[92m",        # Green
    "RESET": "\033[0m",
}


def _stream_output(tag: str, proc: subprocess.Popen[str]) -> None:
    color = ANSI_COLORS.get(tag, "")
    reset = ANSI_COLORS["RESET"]
    assert proc.stdout is not None
    for line in proc.stdout:
        print(f"{color}[{tag:8s}]{reset} {line}", end="", flush=True)


def _check_env_file() -> None:
    env_path = ROOT_DIR / ".env"
    if not env_path.exists():
        print(
            "[LAUNCHER] WARNING: `.env` not found in project root.\n"
            "           Copy `.env.example` to `.env` and set your `MONGODB_URI` before running.",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch all PersonaMemory services together.")
    parser.add_argument("--api-port", type=int, default=8000, help="Port for Perception API server (default: 8000)")
    parser.add_argument("--ui-port", type=int, default=8501, help="Port for Streamlit Control Center (default: 8501)")
    parser.add_argument("--no-listener", action="store_true", help="Skip starting feedback_listener.py")
    parser.add_argument("--no-api", action="store_true", help="Skip starting api.py (Uvicorn)")
    parser.add_argument("--no-ui", action="store_true", help="Skip starting UI.py (Streamlit)")
    args = parser.parse_args()

    _check_env_file()

    py = sys.executable
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"

    services: list[tuple[str, list[str]]] = []
    if not args.no_listener:
        services.append(("LISTENER", [py, str(ROOT_DIR / "feedback_listener.py")]))
    if not args.no_api:
        services.append(
            ("API", [py, "-m", "uvicorn", "api:app", "--host", "0.0.0.0", "--port", str(args.api_port)])
        )
    if not args.no_ui:
        services.append(
            (
                "UI",
                [
                    py,
                    "-m",
                    "streamlit",
                    "run",
                    str(ROOT_DIR / "UI.py"),
                    "--server.port",
                    str(args.ui_port),
                ],
            )
        )

    if not services:
        raise SystemExit("Nothing to launch — remove at least one --no-* flag.")

    print("=" * 72, flush=True)
    print("  Samsung PRISM • PersonaMemory Unified Launcher", flush=True)
    print("=" * 72, flush=True)
    if not args.no_listener:
        print("  • Change Stream Listener : Watching PersonaMemory.Feedback (real-time)", flush=True)
    if not args.no_api:
        print(f"  • Perception HTTP API    : http://localhost:{args.api_port}/predict", flush=True)
    if not args.no_ui:
        print(f"  • Control Center UI      : http://localhost:{args.ui_port}", flush=True)
    print("  Press Ctrl+C to stop all services cleanly.", flush=True)
    print("=" * 72, flush=True)

    procs: list[tuple[str, subprocess.Popen[str]]] = []
    stop_event = threading.Event()

    def _shutdown(signum: int, _frame: object) -> None:
        if stop_event.is_set():
            return
        stop_event.set()
        print(f"\n[LAUNCHER] Caught signal {signum}. Stopping all services...", flush=True)
        for tag, p in procs:
            if p.poll() is None:
                print(f"[LAUNCHER] Terminating {tag} (pid={p.pid})...", flush=True)
                p.terminate()

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    try:
        for tag, cmd in services:
            p = subprocess.Popen(
                cmd,
                cwd=str(ROOT_DIR),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            procs.append((tag, p))
            t = threading.Thread(target=_stream_output, args=(tag, p), daemon=True)
            t.start()
            time.sleep(0.4)

        while not stop_event.is_set():
            alive = False
            for tag, p in procs:
                rc = p.poll()
                if rc is None:
                    alive = True
                elif not stop_event.is_set():
                    print(f"[LAUNCHER] Service {tag} exited unexpectedly (code={rc}).", flush=True)
                    stop_event.set()
                    for otag, op in procs:
                        if op.poll() is None:
                            op.terminate()
                    break
            if not alive:
                break
            time.sleep(0.5)
    finally:
        for tag, p in procs:
            if p.poll() is None:
                try:
                    p.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    print(f"[LAUNCHER] Force-killing {tag} (pid={p.pid})...", flush=True)
                    p.kill()
        print("[LAUNCHER] All PersonaMemory services stopped.", flush=True)


if __name__ == "__main__":
    main()
