from __future__ import annotations

import atexit
import os
import signal
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
API_URL = "http://127.0.0.1:8000"
STREAMLIT_URL = "http://127.0.0.1:8501"
SERVICE_PORTS = {8000, 8501}

children: list[tuple[str, subprocess.Popen[bytes]]] = []
cleaning_up = False


def start_process(name: str, args: list[str]) -> subprocess.Popen[bytes]:
    env = os.environ.copy()
    env.setdefault("API_BASE_URL", API_URL)
    process = subprocess.Popen(args, cwd=ROOT, env=env)
    children.append((name, process))
    print(f"{name} started, pid={process.pid}", flush=True)
    return process


def terminate_process(name: str, process: subprocess.Popen[bytes]) -> None:
    if process.poll() is not None:
        return

    print(f"Stopping {name}, pid={process.pid}", flush=True)
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/PID", str(process.pid), "/T", "/F"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
    else:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()


def stop_existing_listeners() -> None:
    if os.name != "nt":
        return
    result = subprocess.run(
        ["netstat", "-ano"],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        check=False,
    )
    current_pid = os.getpid()
    pids: set[int] = set()
    for line in result.stdout.splitlines():
        parts = line.split()
        if len(parts) < 5 or parts[0].upper() != "TCP":
            continue
        local_address = parts[1]
        state = parts[3].upper()
        if state != "LISTENING":
            continue
        try:
            port = int(local_address.rsplit(":", 1)[1])
            pid = int(parts[4])
        except Exception:
            continue
        if port in SERVICE_PORTS and pid != current_pid:
            pids.add(pid)

    for pid in sorted(pids):
        print(f"Stopping existing listener on service port, pid={pid}", flush=True)
        subprocess.run(
            ["taskkill", "/PID", str(pid), "/T", "/F"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )


def cleanup() -> None:
    global cleaning_up
    if cleaning_up:
        return
    cleaning_up = True
    for name, process in reversed(children):
        terminate_process(name, process)


def handle_exit_signal(signum: int, _frame: object) -> None:
    print(f"Received signal {signum}; stopping services...", flush=True)
    cleanup()
    raise SystemExit(0)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    atexit.register(cleanup)
    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, handle_exit_signal)

    stop_existing_listeners()
    api_process = start_process("FastAPI", [sys.executable, str(ROOT / "scripts" / "run_api.py")])
    time.sleep(1.5)
    streamlit_process = start_process(
        "Streamlit",
        [sys.executable, "-m", "streamlit", "run", str(ROOT / "frontend" / "streamlit_app.py")],
    )

    print(f"FastAPI:   {API_URL}", flush=True)
    print(f"Streamlit: {STREAMLIT_URL}", flush=True)
    print("Press Ctrl+C in this window, or use the sidebar stop button, to stop both services.", flush=True)

    while True:
        if api_process.poll() is not None:
            print(f"FastAPI exited with code {api_process.returncode}", flush=True)
            break
        if streamlit_process.poll() is not None:
            print(f"Streamlit exited with code {streamlit_process.returncode}", flush=True)
            break
        time.sleep(0.5)


if __name__ == "__main__":
    try:
        main()
    finally:
        cleanup()
