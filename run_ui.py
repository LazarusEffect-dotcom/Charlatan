"""
Master Launcher for Affective LLM Web Studio & Training Platform
Starts the FastAPI + WebSocket backend and opens the browser interface automatically.
"""

import os
import sys
import socket
import argparse
import webbrowser
import threading
import time
import uvicorn

# Resolve data files, checkpoints, and templates relative to this project even
# when VS Code launches the script with a different current working directory.
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(PROJECT_DIR)

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')


def is_port_available(port: int, host: str = "127.0.0.1") -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind((host, port))
            return True
        except socket.error:
            return False


def find_available_port(preferred: int = 8000, max_attempts: int = 15) -> int:
    for p in range(preferred, preferred + max_attempts):
        if is_port_available(p):
            return p
    return preferred


def open_browser_delayed(url: str, delay: float = 1.2):
    time.sleep(delay)
    try:
        webbrowser.open(url)
    except Exception as e:
        print(f"[Launcher] Could not automatically open browser ({e}). Please visit {url}")


def main():
    parser = argparse.ArgumentParser(description="Affective LLM Web Studio & Real-World Training Platform")
    parser.add_argument("--port", type=int, default=8000, help="Port to bind server (default: 8000)")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Host interface (default: 127.0.0.1)")
    parser.add_argument("--no-browser", action="store_true", help="Do not automatically launch web browser")
    args = parser.parse_args()

    port = args.port if is_port_available(args.port, args.host) else find_available_port(args.port)
    url = f"http://{args.host}:{port}"

    print("=" * 86)
    print("      AFFECTIVE LLM NEURAL STUDIO & REAL-WORLD TRAINING PLATFORM")
    print("=" * 86)
    print(f"  * Web UI Interface      : {url}")
    print(f"  * Receptor ODE Core     : Portable RK4 ODE (opt-in neural_core.dll SIMD)")
    print(f"  * Neural Affect Head    : AffectiveANNModel (Continuous 8-Receptor ODE)")
    print(f"  * Real-World Datasets   : Incidents, Hacker News API, Scrapers & Feedback")
    print(f"  * Zero-Disk Streaming   : HuggingFace & Kaggle direct in-memory dataset streaming")
    print(f"  * Kaggle Cloud Trainer  : GPU-accelerated trainer (.ipynb / .py) + 1-click hot-reload")
    print(f"  * Conversational Engine : Emotion-Steered Generation (Builtin / Local Transformer / Ollama / OpenAI)")
    print("=" * 86)
    print("Starting server... Press Ctrl+C to stop.\n")

    if not args.no_browser:
        threading.Thread(target=open_browser_delayed, args=(url,), daemon=True).start()

    from web_ui_app import app
    uvicorn.run(app, host=args.host, port=port, log_level="info")


if __name__ == "__main__":
    main()
