"""Settings, read from environment variables or a .env file."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS = ROOT / "artifacts"
RESULTS = ROOT / "results"
POLICIES = ROOT / "policies"

env_file = ROOT / ".env"
if env_file.exists():
    for line in env_file.read_text().splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip())

LLM_BASE_URL = os.getenv("LLM_BASE_URL", "http://localhost:11434/v1")
LLM_API_KEY = os.getenv("LLM_API_KEY", "none")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:4b-instruct-2507-q4_K_M")
LLM_REQUESTS_PER_MINUTE = float(os.getenv("LLM_REQUESTS_PER_MINUTE", "0"))      # 0 means no limit
LLM_PRICE_IN = float(os.getenv("LLM_PRICE_IN", "0"))
LLM_PRICE_OUT = float(os.getenv("LLM_PRICE_OUT", "0"))

EMBED_BASE_URL = os.getenv("EMBED_BASE_URL", "http://localhost:11434/v1")
EMBED_API_KEY = os.getenv("EMBED_API_KEY", "none")
EMBED_MODEL = os.getenv("EMBED_MODEL", "embeddinggemma")

DB_ADMIN_URL = os.getenv("DB_ADMIN_URL", "postgresql://fraud_admin:fraud_admin@localhost:5432/fraud")
DB_AGENT_URL = os.getenv("DB_AGENT_URL", "postgresql://fraud_agent:fraud_agent@localhost:5432/fraud")
