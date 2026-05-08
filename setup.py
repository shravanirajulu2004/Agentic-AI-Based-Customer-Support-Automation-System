"""
setup.py – One-command setup: installs deps, creates .env, initialises DB, indexes KB.
"""

import os
import sys
import subprocess
import shutil


def run(cmd: str) -> None:
    print(f"\n▶  {cmd}")
    result = subprocess.run(cmd, shell=True)
    if result.returncode != 0:
        print(f"✗  Command failed: {cmd}")
        sys.exit(1)


def create_env() -> None:
    if not os.path.exists(".env"):
        if os.path.exists(".env.example"):
            shutil.copy(".env.example", ".env")
            print("✓  Created .env from .env.example — add your GROQ_API_KEY!")
        else:
            with open(".env", "w") as f:
                f.write("GROQ_API_KEY=gsk_...\n")
            print("✓  Created blank .env — add your GROQ_API_KEY!")
    else:
        print("✓  .env already exists")


def init_db() -> None:
    print("\n▶  Initialising SQLite database…")
    # Import after deps install
    from memory.context_store import ContextStore
    store = ContextStore()
    store.init_db()
    print("✓  Database initialised")


def build_kb() -> None:
    print("\n▶  Building knowledge base (TF-IDF index)…")
    from tools.vector_store import VectorStore
    vs = VectorStore()
    vs.build_from_directory()
    print(f"✓  Knowledge base ready ({len(vs.documents)} chunks indexed)")


if __name__ == "__main__":
    print("=" * 55)
    print("  Customer Support Agent – Setup")
    print("=" * 55)

    run(f"{sys.executable} -m pip install -r requirements.txt -q")
    create_env()
    init_db()
    build_kb()

    print("\n" + "=" * 55)
    print("  Setup complete!")
    print("  1. Edit .env and add your GROQ_API_KEY")
    print("  2. Run:  streamlit run main.py")
    print("=" * 55)
