"""One-command launcher for Heart Disease Risk Classification."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

REQUIRED_MODULES: dict[str, str] = {
    "numpy": "numpy",
    "pandas": "pandas",
    "sklearn": "scikit-learn",
    "scipy": "scipy",
    "matplotlib": "matplotlib",
    "seaborn": "seaborn",
    "ucimlrepo": "ucimlrepo",
    "joblib": "joblib",
    "fastapi": "fastapi",
    "uvicorn": "uvicorn",
    "pydantic": "pydantic",
}


def check_dependencies() -> None:
    """Verify required packages are installed, exiting with pip install instructions if not."""
    missing = [
        pkg_name
        for import_name, pkg_name in REQUIRED_MODULES.items()
        if importlib.util.find_spec(import_name) is None
    ]
    if missing:
        req_path = PROJECT_ROOT / "requirements.txt"
        print("Missing required packages:", ", ".join(missing))
        print("Install all dependencies with:")
        print(f"    {sys.executable} -m pip install -r \"{req_path}\"")
        print("Or simply:")
        print("    pip install -r requirements.txt")
        sys.exit(1)


def is_port_in_use(host: str, port: int) -> bool:
    """Check whether another process is already accepting connections or bound on host:port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.settimeout(0.3)
        if probe.connect_ex((host, port)) == 0:
            return True

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        try:
            sock.bind((host, port))
            return False
        except OSError:
            return True


def find_available_port(host: str = "127.0.0.1", start_port: int = 8000, max_tries: int = 100) -> int:
    """Find the first free TCP port starting at start_port."""
    for port in range(start_port, start_port + max_tries):
        if not is_port_in_use(host, port):
            return port
    raise RuntimeError(f"Could not find an available port between {start_port} and {start_port + max_tries - 1}.")


def ensure_models_trained() -> None:
    """Train models and generate evaluation figures if artifacts are missing."""
    from main import run_pipeline
    from predict import models_exist
    from src.config import FIGURES_DIR, MODELS_DIR

    missing_models = not models_exist(MODELS_DIR)
    missing_figures = not FIGURES_DIR.exists() or not any(FIGURES_DIR.glob("*.png"))
    if missing_models or missing_figures:
        print("Trained models or charts not found yet. Running training pipeline once...", flush=True)
        run_pipeline()
        print("Training complete.\n", flush=True)


def wait_for_health(
    url: str,
    process: subprocess.Popen[bytes] | subprocess.Popen[str],
    timeout_sec: float = 60.0,
) -> bool:
    """Poll /health until ready with models loaded, or return False on timeout/exit."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    deadline = time.monotonic() + timeout_sec

    while time.monotonic() < deadline:
        if process.poll() is not None:
            return False
        try:
            with opener.open(f"{url}/health", timeout=2.0) as resp:
                if resp.status == 200:
                    payload = json.loads(resp.read().decode("utf-8"))
                    if payload.get("status") == "ok" and payload.get("models_loaded") is True:
                        return True
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
            pass
        time.sleep(0.25)
    return False


def stop_process_cleanly(process: subprocess.Popen[bytes] | subprocess.Popen[str]) -> None:
    """Terminate the uvicorn child process gracefully."""
    if process.poll() is not None:
        return
    print("\nShutting down server...")
    process.terminate()
    try:
        process.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=3.0)
    print("Server stopped cleanly.")


def parse_args() -> argparse.Namespace:
    """Parse optional CLI flags for the one-command launcher."""
    parser = argparse.ArgumentParser(
        description="Train models if needed, start the web server, and open the browser."
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Preferred starting port (default: 8000; increments if busy).",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Host interface to bind locally (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Start the server without opening the default web browser.",
    )
    return parser.parse_args()


def main() -> None:
    """Run dependency checks, auto-training, uvicorn startup, health wait, and browser open."""
    args = parse_args()
    check_dependencies()
    ensure_models_trained()

    port = find_available_port(host=args.host, start_port=args.port)
    if port != args.port:
        print(f"Port {args.port} is busy; using free port {port} instead.")

    url = f"http://{args.host}:{port}"
    print(f"Starting FastAPI server on {url} ...")

    env = os.environ.copy()
    env["PYTHONPATH"] = (
        f"{PROJECT_ROOT}{os.pathsep}{env['PYTHONPATH']}"
        if env.get("PYTHONPATH")
        else str(PROJECT_ROOT)
    )

    cmd = [
        sys.executable,
        "-m",
        "uvicorn",
        "api:app",
        "--host",
        args.host,
        "--port",
        str(port),
    ]
    process = subprocess.Popen(cmd, cwd=str(PROJECT_ROOT), env=env)

    try:
        ready = wait_for_health(url, process, timeout_sec=60.0)
        if not ready:
            print("Error: Server failed to become ready in time.")
            stop_process_cleanly(process)
            sys.exit(1)

        print(f"Server ready at {url}")
        print("Press Ctrl+C to stop.")

        if not args.no_browser and os.environ.get("HEART_NO_BROWSER") != "1":
            webbrowser.open(url)

        exit_code = process.wait()
        if exit_code not in (0, None):
            sys.exit(exit_code)
    except KeyboardInterrupt:
        stop_process_cleanly(process)


if __name__ == "__main__":
    main()
