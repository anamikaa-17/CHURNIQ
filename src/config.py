"""Design tokens, application constants, and filesystem paths for ChurnIQ."""

from pathlib import Path

APP_NAME = "ChurnIQ"
APP_TAGLINE = "Understand Customers. Predict Churn. Improve Retention."
APP_VERSION = "1.0.0"

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
DEFAULT_DATASET_FILENAME = "WA_Fn-UseC_-Telco-Customer-Churn.csv"
DEFAULT_DATASET_PATH = DATA_DIR / DEFAULT_DATASET_FILENAME

PALETTE = {
    "bg": "#0B1120",
    "sidebar": "#080E1B",
    "card": "#111B32",
    "card_alt": "#17243D",
    "purple": "#8B5CF6",
    "blue": "#3B82F6",
    "green": "#22C55E",
    "amber": "#F59E0B",
    "red": "#EF4444",
    "text": "#F8FAFC",
    "text_muted": "#94A3B8",
    "border": "#26344F",
}

HIGH_RISK_THRESHOLD = 0.70
MEDIUM_RISK_THRESHOLD = 0.40

SUPPORTED_LLM_PROVIDERS = {
    "Rule-Based Analytics Engine (Built-in, No API Key)": {
        "id": "rule_based",
        "default_model": "churniq-deterministic-v1",
        "env_vars": [],
    },
    "OpenAI": {
        "id": "openai",
        "default_model": "gpt-4o-mini",
        "env_vars": ["OPENAI_API_KEY", "CHURNIQ_API_KEY"],
        "base_url": "https://api.openai.com/v1",
    },
    "Google Gemini": {
        "id": "gemini",
        "default_model": "gemini-2.0-flash",
        "env_vars": ["GEMINI_API_KEY", "GOOGLE_API_KEY", "CHURNIQ_API_KEY"],
    },
    "Anthropic Claude": {
        "id": "anthropic",
        "default_model": "claude-3-5-sonnet-latest",
        "env_vars": ["ANTHROPIC_API_KEY", "CHURNIQ_API_KEY"],
    },
    "OpenAI-Compatible Endpoint": {
        "id": "openai_compatible",
        "default_model": "gpt-4o-mini",
        "env_vars": ["CHURNIQ_API_KEY", "OPENAI_API_KEY"],
        "base_url": "https://api.openai.com/v1",
    },
}
