"""10-Q facts dated on a 10-K's period end are comparatives, not quarters."""

from sec_financial_data.sec_financial_data import _get_financial_statement_data

B = 1_000_000_000
CIK = "0000000001"


def _instant(val, end, form, filed, fy, fp):
    return {"val": val, "end": end, "form": form, "filed": filed, "fy": fy, "fp": fp}


def _duration(val, start, end, form, filed, fy, fp):
    return {**_instant(val, end, form, filed, fy, fp), "start": start}


def _statement(facts, statement_type, report_type):
    company_facts = {
        "facts": {
            "us-gaap": {tag: {"units": {"USD": rows}} for tag, rows in facts.items()}
        }
    }
    return _get_financial_statement_data(
        CIK,
        statement_type,
        10,
        report_type,
        {},
        lambda _: CIK,
        lambda _: company_facts,
    )


def _sheet(assets, end, form, filed, fy, fp):
    return {
        "Assets": [_instant(assets, end, form, filed, fy, fp)],
        "Liabilities": [_instant(assets / 2, end, form, filed, fy, fp)],
        "StockholdersEquity": [_instant(assets / 2, end, form, filed, fy, fp)],
    }


def _merge(*parts):
    merged = {}
    for part in parts:
        for tag, rows in part.items():
            merged.setdefault(tag, []).extend(rows)
    return merged


# Each Q1 10-Q repeats the prior year-end sheet the 10-K already reported.
BALANCE_FACTS = _merge(
    _sheet(10 * B, "2024-12-31", "10-K", "2025-02-20", 2024, "FY"),
    _sheet(10 * B, "2024-12-31", "10-Q", "2025-05-06", 2025, "Q1"),
    _sheet(11 * B, "2025-03-31", "10-Q", "2025-05-06", 2025, "Q1"),
    _sheet(12 * B, "2025-12-31", "10-K", "2026-02-19", 2025, "FY"),
    _sheet(12 * B, "2025-12-31", "10-Q", "2026-05-05", 2026, "Q1"),
    _sheet(13 * B, "2026-03-31", "10-Q", "2026-05-05", 2026, "Q1"),
)


def test_ten_q_balance_sheets_skip_prior_year_end_comparative():
    rows = _statement(BALANCE_FACTS, "balance_sheet", "10-Q")
    assert [r["date"] for r in rows] == ["2026-03-31", "2025-03-31"]


def test_all_mode_year_end_sheet_comes_from_the_ten_k():
    rows = _statement(BALANCE_FACTS, "balance_sheet", "ALL")
    by_date = {r["date"]: r for r in rows}
    assert by_date["2025-12-31"]["period"] == "FY"
    assert by_date["2024-12-31"]["period"] == "FY"


def test_ten_q_income_skips_equity_statement_net_income_on_year_end():
    # BANR's Q1 10-Q tags full-year net income at Dec 31 (equity rollforward).
    q1 = ("2026-01-01", "2026-03-31", "10-Q", "2026-05-05", 2026, "Q1")
    fy = ("2025-01-01", "2025-12-31", "10-K", "2026-02-19", 2025, "FY")
    ghost = ("2025-01-01", "2025-12-31", "10-Q", "2026-05-05", 2026, "Q1")
    facts = {
        "Revenues": [_duration(1.0 * B, *q1), _duration(4.0 * B, *fy)],
        "NetIncomeLoss": [
            _duration(0.2 * B, *q1),
            _duration(0.8 * B, *fy),
            _duration(0.8 * B, *ghost),
        ],
    }
    rows = _statement(facts, "income_statement", "10-Q")
    assert [r["date"] for r in rows] == ["2026-03-31"]
