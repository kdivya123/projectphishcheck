"""Configuration settings for PhishCheck."""

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
UPLOADS_DIR = DATA_DIR / "uploads"
MODELS_DIR = BASE_DIR / "models"

SAMPLE_DATASET_PATH = DATA_DIR / "uci_phishing_urls_sample.csv"
MODEL_PATH = MODELS_DIR / "phish_rf.joblib"
METRICS_PATH = MODELS_DIR / "metrics.json"
DATABASE_PATH = Path(os.environ.get("PHISHCHECK_DB_PATH", DATA_DIR / "phishcheck.db"))

SECRET_KEY = os.environ.get("PHISHCHECK_SECRET_KEY", "phishcheck-local-inspector-key")
MAX_CONTENT_LENGTH = 25 * 1024 * 1024  # 25 MB upload limit

# Well-known brands frequently spoofed in phishing links
PROTECTED_BRANDS = {
    "paypal": ["paypal.com"],
    "google": ["google.com", "accounts.google.com"],
    "microsoft": ["microsoft.com", "live.com", "outlook.com", "office.com"],
    "apple": ["apple.com", "icloud.com"],
    "amazon": ["amazon.com", "amazon.in", "aws.amazon.com"],
    "netflix": ["netflix.com"],
    "facebook": ["facebook.com", "fb.com"],
    "instagram": ["instagram.com"],
    "linkedin": ["linkedin.com"],
    "github": ["github.com"],
    "dropbox": ["dropbox.com"],
    "chase": ["chase.com"],
    "wellsfargo": ["wellsfargo.com"],
    "bankofamerica": ["bankofamerica.com"],
    "hdfc": ["hdfcbank.com"],
    "sbi": ["onlinesbi.sbi", "sbi.co.in"],
    "icici": ["icicibank.com"],
}

SHORTENER_DOMAINS = {
    "bit.ly",
    "tinyurl.com",
    "t.co",
    "goo.gl",
    "ow.ly",
    "is.gd",
    "buff.ly",
    "rb.gy",
    "cutt.ly",
    "tiny.cc",
}

RISKY_TLDS = {
    "tk",
    "ml",
    "ga",
    "cf",
    "gq",
    "xyz",
    "top",
    "click",
    "work",
    "support",
    "zip",
    "mov",
    "buzz",
    "rest",
    "cam",
}

SUSPICIOUS_KEYWORDS = [
    "login",
    "signin",
    "verify",
    "update",
    "secure",
    "account",
    "password",
    "confirm",
    "banking",
    "wallet",
    "suspended",
    "unlock",
    "webscr",
    "urgent",
    "recover",
]
