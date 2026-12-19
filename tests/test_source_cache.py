"""Persistent raw-source reuse and strict local parsing contracts."""

import copy
import json
from unittest.mock import patch

import pytest

from sec_financial_data.sec_financial_data import SECHelper, SECSourceCacheMiss


class MemorySources:
    def __init__(self):
        self.latest = {}
        self.history = []

    def get(self, key, max_age_seconds=None):
        return self.latest.get(key)

    def put(self, key, content):
        self.history.append((key, content))
        self.latest[key] = content


def _raw():
    def fact(value):
        return {
            "val": value,
            "start": "2018-01-01",
            "end": "2018-12-31",
            "filed": "2019-02-20",
            "form": "10-K",
            "fy": 2018,
            "fp": "FY",
        }

    return {
        "cik": 1,
        "facts": {
            "us-gaap": {
                "Revenues": {"units": {"USD": [fact(100)]}},
                "NetIncomeLoss": {"units": {"USD": [fact(10)]}},
                "EarningsPerShareBasic": {"units": {"USD/shares": [fact(1)]}},
                "EarningsPerShareDiluted": {"units": {"USD/shares": [fact(1)]}},
            }
        },
    }


def test_one_download_serves_symbol_cik_and_new_offline_helper():
    sources = MemorySources()
    helper = SECHelper(source_cache=sources)
    with patch(
        "sec_financial_data.sec_financial_data._get_company_facts_request",
        return_value=_raw(),
    ) as fetch:
        assert helper.get_company_all_facts("ABC") == _raw()
        assert helper.get_company_all_facts("0000000001") == _raw()
        replay = SECHelper(source_cache=sources, offline=True)
        assert replay.get_company_all_facts("ABC") == _raw()
        assert replay.get_cik_for_symbol("ABC") == "0000000001"
        assert fetch.call_count == 1
        assert replay.last_source_hash == helper.last_source_hash


def test_explicit_refresh_replaces_pointer_and_retains_source_versions():
    sources = MemorySources()
    helper = SECHelper(source_cache=sources)
    newer = copy.deepcopy(_raw())
    newer["entityName"] = "New disclosure"
    with patch(
        "sec_financial_data.sec_financial_data._get_company_facts_request",
        side_effect=[_raw(), newer],
    ) as fetch:
        helper.get_company_all_facts("ABC")
        helper.get_company_all_facts("ABC", force_refresh=True)
        assert fetch.call_count == 2
    revisions = [
        json.loads(body)
        for key, body in sources.history
        if key.startswith("companyfacts:")
    ]
    assert revisions == [_raw(), newer]
    assert helper.get_company_all_facts("ABC") == newer


def test_offline_misses_fail_without_attempting_any_fetch():
    helper = SECHelper(source_cache=MemorySources(), offline=True)
    with patch(
        "sec_financial_data.sec_financial_data._get_company_facts_request",
        side_effect=AssertionError("network"),
    ), patch(
        "sec_financial_data.sec_financial_data._fetch_sec_bytes",
        side_effect=AssertionError("network"),
    ):
        with pytest.raises(SECSourceCacheMiss):
            helper.get_company_all_facts("ABC")
        with pytest.raises(SECSourceCacheMiss):
            helper._fetch_source_bytes(
                "https://www.sec.gov/Archives/edgar/data/1/filing.xml"
            )


def test_filing_bytes_survive_helper_recreation():
    sources = MemorySources()
    helper = SECHelper(source_cache=sources)
    url = "https://www.sec.gov/Archives/edgar/data/1/filing.xml"
    with patch(
        "sec_financial_data.sec_financial_data._fetch_sec_bytes",
        return_value=b"<root />",
    ) as fetch:
        assert helper._fetch_source_bytes(url) == b"<root />"
        assert (
            SECHelper(source_cache=sources, offline=True)._fetch_source_bytes(url)
            == b"<root />"
        )
        assert fetch.call_count == 1


def test_malformed_filing_response_is_not_archived():
    sources = MemorySources()
    helper = SECHelper(source_cache=sources)
    url = "https://www.sec.gov/Archives/edgar/data/1/index.json"
    with patch(
        "sec_financial_data.sec_financial_data._fetch_sec_bytes",
        return_value=b"access denied",
    ):
        with pytest.raises(ValueError):
            helper._fetch_source_bytes(url)
    assert sources.get(url) is None


def test_local_parse_applies_explicit_splits_and_preserves_raw_input():
    raw = _raw()
    original = copy.deepcopy(raw)
    helper = SECHelper(source_cache=MemorySources(), offline=True)
    with patch(
        "sec_financial_data.sec_financial_data._fetch_sec_bytes",
        side_effect=AssertionError("network"),
    ), patch(
        "sec_financial_data.sec_financial_data._get_company_facts_request",
        side_effect=AssertionError("network"),
    ):
        rows = helper.parse_company_facts(
            raw,
            "ABC",
            "income_statement",
            report_type="10-K",
            split_data=[{"date": "2020-01-01", "ratio": 2}],
        )
    assert raw == original
    assert rows[0]["revenue"] == 100
    assert rows[0]["eps"] == 0.5
