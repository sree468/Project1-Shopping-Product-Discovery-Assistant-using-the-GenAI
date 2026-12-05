"""Bootloader for the EComKart Gemini Shopping & Product Discovery Assistant."""

import importlib.util
import os
import subprocess
import sys

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)


def _resolve_python_executable() -> str:
    """Always prefers the project's .venv interpreter when present."""
    venv_py = os.path.join(ROOT_DIR, ".venv", "Scripts", "python.exe")
    if os.path.exists(venv_py):
        return venv_py

    required = ("streamlit", "pandas", "sentence_transformers", "google.genai", "dotenv")
    if all(importlib.util.find_spec(mod) is not None for mod in required):
        return sys.executable
    return sys.executable


def main() -> None:
    """Validates dataset files without mutating them and launches the Streamlit UI."""
    python_exe = _resolve_python_executable()
    if os.path.normcase(python_exe) != os.path.normcase(sys.executable):
        print(f"Switching to project virtual environment: {python_exe}")
        result = subprocess.run([python_exe, os.path.abspath(__file__)], check=False)
        sys.exit(result.returncode)

    print("--- [EComKart Gemini GenAI System Bootloader] ---")
    from src.data_manager import DataManager

    dm = DataManager()
    status = dm.verify_data_files()
    missing = [name for name, exists in status.items() if not exists]
    if missing:
        print(f"ERROR: Missing required dataset files in data/: {missing}")
        sys.exit(1)

    print("All 7 CSV datasets verified. Launching Streamlit interface...")
    subprocess.run(
        [
            python_exe,
            "-m",
            "streamlit",
            "run",
            os.path.join(ROOT_DIR, "app.py"),
            "--browser.gatherUsageStats",
            "false",
        ],
        check=False,
    )


if __name__ == "__main__":
    main()
