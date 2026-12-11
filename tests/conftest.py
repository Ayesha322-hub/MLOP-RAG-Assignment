import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "libs" / "ragcommon"))
sys.path.insert(0, str(ROOT / "services" / "ingestion"))

# services under test run with offline backends
os.environ.setdefault("LLM_PROVIDER", "mock")
os.environ.setdefault("EMBEDDING_BACKEND", "hash")
os.environ.setdefault("REDIS_URL", "")
