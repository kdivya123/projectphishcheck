"""URL anatomy parser, ML feature extractor, and currency-note security mark inspector."""

from __future__ import annotations

import ipaddress
import re
from typing import Any
from urllib.parse import parse_qs, urlsplit

from config import (
    PROTECTED_BRANDS,
    RISKY_TLDS,
    SHORTENER_DOMAINS,
    SUSPICIOUS_KEYWORDS,
)

FEATURE_COLUMNS = [
    "url_length",
    "domain_length",
    "path_length",
    "subdomain_count",
    "dot_count",
    "hyphen_count",
    "digit_count",
    "digit_ratio",
    "uses_https",
    "has_ip_address",
    "has_at_symbol",
    "has_double_slash_redirect",
    "query_param_count",
    "suspicious_keyword_count",
    "is_shortener",
    "risky_tld",
    "brand_spoof_flag",
    "has_punycode",
]

FEATURE_HUMAN_NAMES = {
    "url_length": "Overall link length",
    "domain_length": "Website address length",
    "path_length": "Page path & parameter length",
    "subdomain_count": "Extra prefix layers (subdomains)",
    "dot_count": "Number of dots in the address",
    "hyphen_count": "Dashes (-) in the website name",
    "digit_count": "Numbers inside the website name",
    "digit_ratio": "Proportion of numbers in the link",
    "uses_https": "HTTPS encryption lock",
    "has_ip_address": "Raw numeric IP instead of a name",
    "has_at_symbol": "Hidden '@' redirect trick",
    "has_double_slash_redirect": "Embedded '//' redirect",
    "query_param_count": "Tracking / query parameters",
    "suspicious_keyword_count": "Urgent login/account words",
    "is_shortener": "Shortened link hiding destination",
    "risky_tld": "High-abuse domain ending (TLD)",
    "brand_spoof_flag": "Fake brand lookalike / impersonation",
    "has_punycode": "Encoded lookalike characters (Punycode)",
}

_SECOND_LEVEL_SUFFIXES = {
    "co.uk",
    "org.uk",
    "ac.uk",
    "co.in",
    "org.in",
    "net.in",
    "com.au",
    "net.au",
    "co.jp",
    "com.br",
}

_LEET_TABLE = str.maketrans({"0": "o", "1": "l", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a"})


def normalize_url(raw_url: str) -> tuple[str, bool]:
    """Ensure a URL has a scheme so urllib can parse it reliably."""
    cleaned = (raw_url or "").strip()
    if not cleaned:
        raise ValueError("Please enter a URL to inspect.")
    has_scheme = bool(re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", cleaned))
    if not has_scheme:
        return f"http://{cleaned}", False
    return cleaned, True


def _is_ip_host(host: str) -> bool:
    candidate = host.strip("[]")
    try:
        ipaddress.ip_address(candidate)
        return True
    except ValueError:
        return False


def _split_domain(host: str) -> tuple[str, str, str]:
    """Return (subdomain, registered_domain, tld) for a hostname."""
    if not host or _is_ip_host(host):
        return "", host, ""

    labels = [lbl for lbl in host.lower().split(".") if lbl]
    if len(labels) <= 1:
        return "", host.lower(), ""

    last_two = ".".join(labels[-2:])
    if last_two in _SECOND_LEVEL_SUFFIXES and len(labels) >= 3:
        reg_domain = ".".join(labels[-3:])
        sub = ".".join(labels[:-3])
        tld = last_two
    else:
        reg_domain = last_two
        sub = ".".join(labels[:-2])
        tld = labels[-1]
    return sub, reg_domain, tld


def _deleet(text: str) -> str:
    return text.lower().translate(_LEET_TABLE).replace("rn", "m")


def _detect_brand_spoof(
    registered_domain: str,
    subdomain: str,
    path_and_query: str,
) -> tuple[bool, str | None, str | None]:
    """Check if a known brand is impersonated in subdomain, path, or typosquatted domain."""
    reg_lower = registered_domain.lower()
    reg_base = reg_lower.split(".")[0] if reg_lower else ""
    reg_deleet = _deleet(reg_base)
    sub_lower = subdomain.lower()
    path_lower = path_and_query.lower()

    for brand, official_domains in PROTECTED_BRANDS.items():
        if reg_lower in official_domains:
            continue

        # 1. Brand keyword inside subdomain (e.g. paypal.com.verify-login.tk)
        if brand in sub_lower or brand in _deleet(sub_lower):
            return True, brand, f"Uses '{brand}' in the prefix before the real owner '{reg_lower}'"

        # 2. Brand keyword inside a non-official domain or lookalike spelling (e.g. paypa1-secure.com)
        if brand in reg_base or brand in reg_deleet:
            return (
                True,
                brand,
                f"Domain '{reg_lower}' mimics '{brand}' (official site: {official_domains[0]})",
            )

        # 3. Brand keyword inside path/query alongside sensitive/login cues on a third-party domain
        if brand in path_lower and any(kw in path_lower for kw in ("login", "signin", "verify", "account", "secure")):
            return (
                True,
                brand,
                f"Mentions '{brand}' in the link path while hosted on unrelated domain '{reg_lower}'",
            )

    return False, None, None


def inspect_url_details(raw_url: str) -> dict[str, Any]:
    """Parse URL anatomy, extract ML features, and evaluate currency-note security marks."""
    normalized, had_explicit_scheme = normalize_url(raw_url)
    parsed = urlsplit(normalized)

    scheme = parsed.scheme.lower()
    netloc = parsed.netloc
    # Handle userinfo@host trick safely
    has_at_symbol = "@" in netloc or "@" in parsed.path
    host_part = netloc.split("@")[-1]
    host = host_part.split(":")[0].lower() if ":" in host_part and not host_part.startswith("[") else host_part.lower()
    port = parsed.port

    if not host:
        raise ValueError("Could not find a valid website address in that link.")

    is_ip = _is_ip_host(host)
    subdomain, registered_domain, tld = _split_domain(host)
    sub_labels = [s for s in subdomain.split(".") if s and s != "www"]
    subdomain_count = len(sub_labels)

    path_and_query = f"{parsed.path or ''}{'?' + parsed.query if parsed.query else ''}"
    query_params = parse_qs(parsed.query, keep_blank_values=True)

    uses_https = 1 if scheme == "https" else 0
    has_double_slash = 1 if "//" in (parsed.path + parsed.query) else 0
    hyphen_count = host.count("-")
    dot_count = host.count(".")
    digit_count = sum(ch.isdigit() for ch in host)
    total_digits = sum(ch.isdigit() for ch in normalized)
    digit_ratio = round(total_digits / max(len(normalized), 1), 4)

    lower_full = normalized.lower()
    matched_keywords = [kw for kw in SUSPICIOUS_KEYWORDS if kw in lower_full]
    is_shortener = 1 if (registered_domain in SHORTENER_DOMAINS or host in SHORTENER_DOMAINS) else 0
    risky_tld = 1 if tld in RISKY_TLDS else 0
    has_punycode = 1 if ("xn--" in host or any(ord(ch) > 127 for ch in host)) else 0

    brand_spoof, spoofed_brand, spoof_reason = _detect_brand_spoof(
        registered_domain=registered_domain,
        subdomain=subdomain,
        path_and_query=path_and_query,
    )

    features = {
        "url_length": len(normalized),
        "domain_length": len(host),
        "path_length": len(path_and_query),
        "subdomain_count": subdomain_count,
        "dot_count": dot_count,
        "hyphen_count": hyphen_count,
        "digit_count": digit_count,
        "digit_ratio": digit_ratio,
        "uses_https": uses_https,
        "has_ip_address": 1 if is_ip else 0,
        "has_at_symbol": 1 if has_at_symbol else 0,
        "has_double_slash_redirect": has_double_slash,
        "query_param_count": len(query_params),
        "suspicious_keyword_count": len(matched_keywords),
        "is_shortener": is_shortener,
        "risky_tld": risky_tld,
        "brand_spoof_flag": 1 if brand_spoof else 0,
        "has_punycode": has_punycode,
    }

    # Build currency-note style Security Marks Checklist
    marks: list[dict[str, str]] = []

    # Mark 1: Brand Impersonation / Lookalike Watermark
    if brand_spoof:
        marks.append(
            {
                "id": "brand_watermark",
                "title": "Brand Watermark Check",
                "status": "FAIL",
                "badge_label": "Impersonation Found",
                "plain_explanation": (
                    f"{spoof_reason}. Like a counterfeit bill with a smudged watermark, "
                    "scammers place familiar brand names in fake addresses to trick you."
                ),
                "technical_clue": f"Registered owner: {registered_domain} (spoofing {spoofed_brand})",
            }
        )
    else:
        marks.append(
            {
                "id": "brand_watermark",
                "title": "Brand Watermark Check",
                "status": "PASS",
                "badge_label": "No Brand Spoofing",
                "plain_explanation": (
                    f"No well-known brand name is being imitated around '{registered_domain}'."
                ),
                "technical_clue": f"Owner domain: {registered_domain}",
            }
        )

    # Mark 2: Real Domain vs Raw IP Address
    if is_ip:
        marks.append(
            {
                "id": "domain_identity",
                "title": "Registered Name Check",
                "status": "FAIL",
                "badge_label": "Raw IP Address",
                "plain_explanation": (
                    f"This link goes straight to a raw computer number ({host}) instead of a real website name. "
                    "Legitimate banks, shops, and services almost never ask you to sign in via an IP address."
                ),
                "technical_clue": f"Host is IPv4/IPv6 literal: {host}",
            }
        )
    elif risky_tld:
        marks.append(
            {
                "id": "domain_identity",
                "title": "Registered Name Check",
                "status": "WARN",
                "badge_label": f"Unusual Ending (.{tld})",
                "plain_explanation": (
                    f"The website ends in '.{tld}', a low-cost ending frequently abused for disposable scam pages. "
                    "Double-check who owns it before entering any password."
                ),
                "technical_clue": f"Registered domain: {registered_domain}",
            }
        )
    else:
        marks.append(
            {
                "id": "domain_identity",
                "title": "Registered Name Check",
                "status": "PASS",
                "badge_label": "Standard Domain",
                "plain_explanation": (
                    f"The real owner of this link is '{registered_domain}', using a standard domain name."
                ),
                "technical_clue": f"Registered domain: {registered_domain}",
            }
        )

    # Mark 3: HTTPS Security Lock
    if uses_https:
        marks.append(
            {
                "id": "https_lock",
                "title": "Connection Lock (HTTPS)",
                "status": "PASS",
                "badge_label": "Encrypted (HTTPS)",
                "plain_explanation": (
                    "The link uses HTTPS encryption. (Note: HTTPS protects data in transit, "
                    "so still verify the domain name—phishing sites can have HTTPS too.)"
                ),
                "technical_clue": "Scheme: https://",
            }
        )
    else:
        status = "FAIL" if matched_keywords or not had_explicit_scheme else "WARN"
        marks.append(
            {
                "id": "https_lock",
                "title": "Connection Lock (HTTPS)",
                "status": status,
                "badge_label": "Not Encrypted (HTTP)",
                "plain_explanation": (
                    "This link uses plain HTTP without encryption, meaning passwords or personal info "
                    "sent here are exposed and the site lacks standard HTTPS verification."
                ),
                "technical_clue": "Scheme: http:// (unencrypted)",
            }
        )

    # Mark 4: Domain Layers & Dash Clutter
    if subdomain_count >= 3 or hyphen_count >= 3 or len(host) > 42:
        marks.append(
            {
                "id": "structure",
                "title": "Address Cleanliness",
                "status": "WARN" if subdomain_count < 3 else "FAIL",
                "badge_label": "Overly Complex Address",
                "plain_explanation": (
                    f"The address has {subdomain_count} extra prefix layer(s) and {hyphen_count} dash(es). "
                    "Attackers stack extra words and dashes before the real domain to push the true owner out of sight."
                ),
                "technical_clue": f"Subdomains: {subdomain or 'none'} | Hyphens: {hyphen_count} | Host length: {len(host)}",
            }
        )
    else:
        marks.append(
            {
                "id": "structure",
                "title": "Address Cleanliness",
                "status": "PASS",
                "badge_label": "Clean Structure",
                "plain_explanation": "The website name is short and clean without suspicious extra layers or dashes.",
                "technical_clue": f"Host length: {len(host)} chars | Hyphens: {hyphen_count}",
            }
        )

    # Mark 5: Redirect & '@' Trap Check
    if has_at_symbol or has_double_slash or (port is not None and port not in (80, 443)):
        clues = []
        if has_at_symbol:
            clues.append("contains '@' which makes browsers ignore everything before '@'")
        if has_double_slash:
            clues.append("contains an embedded '//' redirect inside the path")
        if port is not None and port not in (80, 443):
            clues.append(f"uses non-standard port :{port}")
        marks.append(
            {
                "id": "redirect_traps",
                "title": "Hidden Redirect Check",
                "status": "FAIL",
                "badge_label": "Deceptive Trick Found",
                "plain_explanation": (
                    f"Warning: this link {' and '.join(clues)}. That is a classic disguise to send you somewhere unexpected."
                ),
                "technical_clue": f"netloc={netloc} port={port or 'default'}",
            }
        )
    else:
        marks.append(
            {
                "id": "redirect_traps",
                "title": "Hidden Redirect Check",
                "status": "PASS",
                "badge_label": "No Redirect Tricks",
                "plain_explanation": "No hidden '@' tricks, embedded '//' redirects, or unusual port numbers were found.",
                "technical_clue": "Standard routing syntax",
            }
        )

    # Mark 6: Punycode / Hidden Characters
    if has_punycode:
        marks.append(
            {
                "id": "homograph",
                "title": "Character Authenticity",
                "status": "FAIL",
                "badge_label": "Encoded / Lookalike Chars",
                "plain_explanation": (
                    "The domain uses special encoded characters ('xn--' or non-standard letters) that can "
                    "visually imitate normal English letters."
                ),
                "technical_clue": f"Host: {host}",
            }
        )
    else:
        marks.append(
            {
                "id": "homograph",
                "title": "Character Authenticity",
                "status": "PASS",
                "badge_label": "Standard Characters",
                "plain_explanation": "Uses ordinary standard letters without hidden lookalike character encoding.",
                "technical_clue": "ASCII standard domain",
            }
        )

    # Mark 7: Urgent / Password Bait Words
    if len(matched_keywords) >= 2:
        marks.append(
            {
                "id": "bait_words",
                "title": "Urgency & Login Bait",
                "status": "WARN" if not brand_spoof and uses_https else "FAIL",
                "badge_label": f"{len(matched_keywords)} Sensitive Words",
                "plain_explanation": (
                    f"The link packs multiple sensitive action words ({', '.join(matched_keywords[:4])}). "
                    "Phishing messages often push urgency like 'verify account' or 'suspended' to rush you."
                ),
                "technical_clue": f"Matched keywords: {', '.join(matched_keywords)}",
            }
        )
    elif len(matched_keywords) == 1:
        marks.append(
            {
                "id": "bait_words",
                "title": "Urgency & Login Bait",
                "status": "PASS" if (uses_https and not brand_spoof and not is_ip and not risky_tld) else "WARN",
                "badge_label": f"Mentions '{matched_keywords[0]}'",
                "plain_explanation": (
                    f"Contains the word '{matched_keywords[0]}'. Normal sign-in pages use this too, "
                    "so check the registered owner domain carefully."
                ),
                "technical_clue": f"Matched keyword: {matched_keywords[0]}",
            }
        )
    else:
        marks.append(
            {
                "id": "bait_words",
                "title": "Urgency & Login Bait",
                "status": "PASS",
                "badge_label": "No Bait Language",
                "plain_explanation": "No urgent password, verification, or suspension bait words appear in the link.",
                "technical_clue": "0 sensitive keywords",
            }
        )

    # Mark 8: Link Shortener / Length Check
    if is_shortener:
        marks.append(
            {
                "id": "visibility",
                "title": "Destination Transparency",
                "status": "WARN",
                "badge_label": "Shortened Link",
                "plain_explanation": (
                    f"Uses a link shortener ({registered_domain}) that hides where you will actually land. "
                    "Only click shortened links from people you directly trust."
                ),
                "technical_clue": f"Shortener host: {registered_domain}",
            }
        )
    elif len(normalized) > 85:
        marks.append(
            {
                "id": "visibility",
                "title": "Destination Transparency",
                "status": "WARN",
                "badge_label": f"Very Long ({len(normalized)} chars)",
                "plain_explanation": (
                    "The link is unusually long, which can bury suspicious redirects or tracking payloads at the end."
                ),
                "technical_clue": f"Total length: {len(normalized)} characters",
            }
        )
    else:
        marks.append(
            {
                "id": "visibility",
                "title": "Destination Transparency",
                "status": "PASS",
                "badge_label": "Clear Destination",
                "plain_explanation": "The link shows its direct destination cleanly and is a normal length.",
                "technical_clue": f"Length: {len(normalized)} characters",
            }
        )

    return {
        "raw_url": raw_url.strip(),
        "normalized_url": normalized,
        "anatomy": {
            "scheme": scheme,
            "subdomain": subdomain,
            "registered_domain": registered_domain,
            "tld": tld,
            "port": port,
            "path_and_query": path_and_query or "/",
            "is_ip": is_ip,
        },
        "features": features,
        "marks": marks,
        "fail_count": sum(1 for m in marks if m["status"] == "FAIL"),
        "warn_count": sum(1 for m in marks if m["status"] == "WARN"),
        "pass_count": sum(1 for m in marks if m["status"] == "PASS"),
    }
