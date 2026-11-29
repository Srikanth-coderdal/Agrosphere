"""Point the app at a throwaway SQLite file before any test imports it, and reset test state cleanly."""
import os
import sys
import tempfile
from pathlib import Path

_TEST_DB_DIR = tempfile.mkdtemp(prefix="agrosphere_test_")
_TEST_DB_PATH = os.path.join(_TEST_DB_DIR, "test.db").replace("\\", "/")
os.environ["AGROSPHERE_DB_URL"] = "sqlite:///" + _TEST_DB_PATH

REPO_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import pytest
from services.quota_manager import reset_all_quotas_and_breakers
from services.rag_guardrail import clear_answer_cache


@pytest.fixture(autouse=True)
def clean_test_isolation_state():
    """Autouse fixture resetting answer cache, quota ledger, and circuit breaker between tests."""
    clear_answer_cache()
    reset_all_quotas_and_breakers()
    yield
    clear_answer_cache()
    reset_all_quotas_and_breakers()
