# PhishCheck — Plain-Language URL Security-Mark Inspector

**PhishCheck** inspects web links the way you check a currency note for security marks. Instead of showing only an opaque score, it rates every link **SAFE**, **SUSPICIOUS**, or **DANGEROUS**, highlights the **real owner domain**, walks through **8 plain-language security marks**, and combines those checks with a **Scikit-learn Random Forest** classifier trained on a UCI-format phishing URL dataset.

## Key Features

- **Currency-Note Security Marks (8 Plain-Language Checks)**:
  - Brand Watermark & Lookalike Detection (catches subdomain spoofing like `paypal.com.verify.tk` and leetspeak like `paypa1`)
  - Registered Name vs. Raw IP Address & Unusual TLD check
  - HTTPS Connection Lock check
  - Address Cleanliness (extra subdomain layers & dashes)
  - Hidden `@` / `//` Redirect & Unusual Port traps
  - Punycode / Homograph Character check (`xn--`)
  - Urgency & Login Bait keyword inspection
  - Destination Transparency (URL shorteners & excessive length)
- **URL Anatomy Visualizer**: Clearly separates `Protocol`, `Prefix / Subdomain`, **Real Owner Domain**, and `Page Path & Query` so non-experts can see who actually owns the link.
- **Scikit-learn Random Forest + Pandas**: Trains a `RandomForestClassifier` on 18 URL features extracted via Pandas from a UCI-compatible phishing URL dataset (and lets you upload your own public UCI phishing URL CSV, e.g. *PhiUSIIL*, to retrain in-app).
- **Bulk Link Scanner & SQLite History**: Scan up to 50 links at once, record user verification feedback (`Confirm Phishing` / `Mark Safe`), and filter saved reports in SQLite.

## Tech Stack

- **Language**: Python
- **Machine Learning**: Scikit-learn (`RandomForestClassifier`), Pandas
- **Web App**: Flask, HTML, CSS
- **Database**: SQLite
- **Dataset**: Public UCI phishing URL dataset format (bundled sample + CSV upload)
- **Version Control**: Git, GitHub

## Quick Start

```powershell
pip install -r requirements.txt
python app.py
```

Open **http://127.0.0.1:5000** in your browser.

Run automated tests:

```powershell
python -m pytest -v
```
