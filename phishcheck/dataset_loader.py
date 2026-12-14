"""UCI-compatible phishing URL dataset builder and Pandas loader."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Tuple

import pandas as pd

from config import SAMPLE_DATASET_PATH
from phishcheck.inspector import FEATURE_COLUMNS, inspect_url_details


def ensure_sample_uci_dataset(target_path: Path | None = None) -> Path:
    """Create a realistic UCI-style labeled phishing URL CSV if not already present."""
    path = target_path or SAMPLE_DATASET_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return path

    rng = random.Random(42)
    rows: list[dict[str, object]] = []

    legit_domains = [
        "google.com",
        "github.com",
        "wikipedia.org",
        "python.org",
        "microsoft.com",
        "apple.com",
        "amazon.com",
        "paypal.com",
        "stackoverflow.com",
        "nytimes.com",
        "bbc.co.uk",
        "mit.edu",
        "stanford.edu",
        "mozilla.org",
        "cloudflare.com",
        "linkedin.com",
        "dropbox.com",
        "chase.com",
        "hdfcbank.com",
        "onlinesbi.sbi",
        "netlify.app",
        "readthedocs.io",
        "kaggle.com",
        "archive.ics.uci.edu",
    ]
    legit_paths = [
        "",
        "/docs/getting-started",
        "/about",
        "/pricing",
        "/blog/security-update-2026",
        "/search?q=python+tutorial",
        "/products/laptops?page=2&sort=rating",
        "/signin",
        "/account/settings",
        "/help/articles/1024",
        "/datasets/phishing",
        "/courses/cs101/syllabus.html",
    ]

    for i in range(260):
        dom = legit_domains[i % len(legit_domains)]
        sub = "www." if i % 3 == 0 else ("docs." if i % 7 == 0 else "")
        p = legit_paths[i % len(legit_paths)]
        scheme = "https" if i % 15 != 0 else "http"
        url = f"{scheme}://{sub}{dom}{p}"
        rows.append({"URL": url, "label": "legitimate"})

    # Diverse phishing patterns modeled on public UCI phishing URL repositories
    phishing_templates = [
        "http://{ip}/paypal-login/verify-account.php?session={tok}",
        "https://{brand}.com.verify-security-check.{tld}/signin?id={tok}",
        "http://{leet}-{word}.{tld}/account/confirm?user={tok}",
        "https://secure-login-{word}-{brand}.{tld}/update/password.html",
        "http://www.{brand}-support-helpdesk.{tld}/unlock?ref={tok}",
        "https://login.microsoftonline.auth-verify.{tld}/oauth2/authorize?client={tok}",
        "http://192.168.{o1}.{o2}:8080/webscr/cmd=_login-run&dispatch={tok}",
        "https://bit.ly/3x{tok}Verify",
        "http://accounts.google.com@evil-login-{word}.{tld}/signin",
        "https://xn--pypal-4ve.{tld}/login/verify",
        "http://{word}-{word2}-{brand}.{tld}//redirect/http://collect-{word}.{tld}/login",
        "https://tinyurl.com/secure-{word}-{tok}",
    ]

    brands = ["paypal", "apple", "amazon", "microsoft", "google", "netflix", "chase", "hdfc", "sbi"]
    leets = ["paypa1", "app1e", "arnazon", "micros0ft", "g00gle", "netf1ix", "faceb00k"]
    words = ["verify", "secure", "account", "suspended", "urgent", "confirm", "unlock", "update"]
    words2 = ["portal", "billing", "alert", "session", "service", "auth"]
    tlds = ["tk", "ml", "ga", "xyz", "top", "click", "work", "support", "gq"]

    for i in range(260):
        tmpl = phishing_templates[i % len(phishing_templates)]
        url = tmpl.format(
            ip=f"{rng.randint(11, 223)}.{rng.randint(0, 255)}.{rng.randint(0, 255)}.{rng.randint(1, 254)}",
            o1=rng.randint(1, 254),
            o2=rng.randint(1, 254),
            brand=brands[i % len(brands)],
            leet=leets[i % len(leets)],
            word=words[i % len(words)],
            word2=words2[(i * 3) % len(words2)],
            tld=tlds[i % len(tlds)],
            tok=f"{rng.randint(10000, 99999)}ab{i}",
        )
        rows.append({"URL": url, "label": "phishing"})

    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
    return path


def _parse_phishing_label(series: pd.Series) -> pd.Series:
    """Normalize diverse public phishing dataset labels into 1 (phishing) / 0 (legitimate)."""
    str_vals = series.astype(str).str.strip().str.lower()
    unique_vals = set(str_vals.unique())

    # String labels
    phish_tokens = {"phishing", "bad", "malicious", "phish", "spam", "true", "yes"}
    legit_tokens = {"legitimate", "good", "benign", "safe", "normal", "false", "no"}
    if unique_vals & (phish_tokens | legit_tokens):
        return str_vals.apply(lambda v: 1 if v in phish_tokens or v == "1" else 0)

    # Numeric labels: classic UCI uses -1 (phish) and 1 (legit); PhiUSIIL uses 0 (phish) and 1 (legit)
    numeric = pd.to_numeric(series, errors="coerce").fillna(0)
    num_set = set(numeric.unique())
    if -1 in num_set:
        return (numeric == -1).astype(int)
    # If values are 0 and 1, assume 1=phishing unless column explicitly named differently
    return (numeric == 1).astype(int)


def load_uci_url_dataset(csv_path: Path | str, max_rows: int = 10000) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Load a UCI phishing URL CSV into (feature_df, target_series, raw_df)."""
    df = pd.read_csv(csv_path, nrows=max_rows, low_memory=False)
    if df.empty:
        raise ValueError("The uploaded dataset CSV is empty.")

    df.columns = [str(c).strip() for c in df.columns]
    lowered = {c.lower(): c for c in df.columns}

    url_col = next(
        (lowered[cand] for cand in ("url", "link", "domain", "website") if cand in lowered),
        None,
    )
    label_col = next(
        (lowered[cand] for cand in ("label", "result", "status", "class", "is_phishing") if cand in lowered),
        None,
    )

    if not url_col or not label_col:
        raise ValueError(
            "Dataset CSV must contain a URL column ('URL') and a label column ('label' or 'Result')."
        )

    clean_df = df[[url_col, label_col]].dropna().copy()
    clean_df.columns = ["URL", "raw_label"]

    # Handle PhiUSIIL numeric convention (where label=1 is legitimate and label=0 is phishing)
    # by checking whether known benign domains like google.com/github.com are labeled 1
    y = _parse_phishing_label(clean_df["raw_label"])
    sample_lower = clean_df["URL"].astype(str).str.lower()
    known_safe_mask = sample_lower.str.contains(r"https?://(?:www\.)?(?:google\.com|github\.com|wikipedia\.org|microsoft\.com)/", regex=True)
    if known_safe_mask.any() and y[known_safe_mask].mean() > 0.7:
        # Numeric 1 represented legitimate in this dataset (PhiUSIIL style) -> flip to 1=phishing
        y = 1 - y

    feature_rows = []
    valid_indices = []
    for idx, url_val in enumerate(clean_df["URL"].astype(str)):
        try:
            details = inspect_url_details(url_val)
            feature_rows.append(details["features"])
            valid_indices.append(idx)
        except ValueError:
            continue

    if len(feature_rows) < 20:
        raise ValueError("Not enough valid URLs in dataset to train the classifier (need at least 20).")

    x_df = pd.DataFrame(feature_rows)[FEATURE_COLUMNS]
    y_series = y.iloc[valid_indices].reset_index(drop=True)
    raw_valid = clean_df.iloc[valid_indices].reset_index(drop=True)
    raw_valid["is_phishing"] = y_series
    return x_df, y_series, raw_valid
