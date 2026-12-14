"""Tests for URL anatomy parsing, security marks, and lookalike detection."""

from __future__ import annotations

import pytest

from phishcheck.inspector import inspect_url_details


def test_genuine_url_passes_all_security_marks():
    res = inspect_url_details("https://docs.github.com/en/get-started")
    assert res["anatomy"]["registered_domain"] == "github.com"
    assert res["anatomy"]["subdomain"] == "docs"
    assert res["fail_count"] == 0
    assert res["warn_count"] == 0
    assert res["features"]["brand_spoof_flag"] == 0


def test_brand_spoof_in_subdomain_and_leetspeak():
    sub_spoof = inspect_url_details("http://paypal.com.verify-login.tk/signin")
    assert sub_spoof["anatomy"]["registered_domain"] == "verify-login.tk"
    assert sub_spoof["features"]["brand_spoof_flag"] == 1
    assert sub_spoof["fail_count"] >= 2

    leet_spoof = inspect_url_details("https://paypa1-support.com/login")
    assert leet_spoof["features"]["brand_spoof_flag"] == 1
    brand_mark = next(m for m in leet_spoof["marks"] if m["id"] == "brand_watermark")
    assert brand_mark["status"] == "FAIL"


def test_raw_ip_and_at_redirect_tricks():
    ip_res = inspect_url_details("http://192.168.10.50:8080/login/verify.php")
    assert ip_res["features"]["has_ip_address"] == 1
    assert ip_res["anatomy"]["is_ip"] is True
    assert ip_res["fail_count"] >= 2

    at_res = inspect_url_details("http://accounts.google.com@evil-phish.xyz/signin")
    assert at_res["features"]["has_at_symbol"] == 1
    assert at_res["anatomy"]["registered_domain"] == "evil-phish.xyz"


def test_empty_url_raises_value_error():
    with pytest.raises(ValueError):
        inspect_url_details("   ")
