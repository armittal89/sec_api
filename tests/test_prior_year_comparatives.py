"""10-Q rows carry the prior-year quarter as recast in the same filing."""

from sec_financial_data.sec_financial_data import (
    PRIOR_YEAR_COMPARATIVE_KEY,
    _get_financial_statement_data,
)

CIK = "0000000001"
M = 1_000_000

# COIN recast 2025 operating cash flow in its 2026 filings (USDC became a
# cash equivalent): 6M-2025 was 145.7M as first filed, 1,092.8M recast.
Q1_25 = ("2025-01-01", "2025-03-31", "10-Q", "2025-05-08", 2025, "Q1")
H1_25 = ("2025-01-01", "2025-06-30", "10-Q", "2025-07-31", 2025, "Q2")
FY_25 = ("2025-01-01", "2025-12-31", "10-K", "2026-02-12", 2025, "FY")
Q1_26 = ("2026-01-01", "2026-03-31", "10-Q", "2026-05-07", 2026, "Q1")
Q1_25_IN_26 = ("2025-01-01", "2025-03-31", "10-Q", "2026-05-07", 2026, "Q1")
H1_26 = ("2026-01-01", "2026-06-30", "10-Q", "2026-07-30", 2026, "Q2")
H1_25_IN_26 = ("2025-01-01", "2025-06-30", "10-Q", "2026-07-30", 2026, "Q2")


def _fact(val, start, end, form, filed, fy, fp):
    return {
        "val": val,
        "start": start,
        "end": end,
        "form": form,
        "filed": filed,
        "fy": fy,
        "fp": fp,
    }


def _rows(facts, statement_type="cash_flow", report_type="10-Q"):
    company_facts = {
        "facts": {
            "us-gaap": {
                tag: {"units": {"USD": [_fact(v, *period) for v, period in rows]}}
                for tag, rows in facts.items()
            }
        }
    }
    rows = _get_financial_statement_data(
        CIK,
        statement_type,
        10,
        report_type,
        {},
        lambda _: CIK,
        lambda _: company_facts,
    )
    return {row["date"]: row for row in rows}


CASH_FLOW = {
    "NetCashProvidedByUsedInOperatingActivities": [
        (-182.7 * M, Q1_25),
        (145.7 * M, H1_25),
        (2426.4 * M, FY_25),
        (182.7 * M, Q1_26),
        (852.7 * M, Q1_25_IN_26),
        (380.1 * M, H1_26),
        (1092.8 * M, H1_25_IN_26),
    ],
    "NetIncomeLoss": [
        (65.6 * M, Q1_25),
        (1494.5 * M, H1_25),
        (1260.3 * M, FY_25),
        (-394.1 * M, Q1_26),
        (65.6 * M, Q1_25_IN_26),
        (-753.6 * M, H1_26),
        (1494.5 * M, H1_25_IN_26),
    ],
    "ShareBasedCompensation": [
        (190.7 * M, Q1_25),
        (386.9 * M, H1_25),
        (839.4 * M, FY_25),
        (248.1 * M, Q1_26),
        (190.7 * M, Q1_25_IN_26),
        (486.4 * M, H1_26),
        (386.9 * M, H1_25_IN_26),
    ],
}


def _close(a, b):
    return abs(a - b) < 1


def test_comparative_is_differenced_on_the_recast_basis():
    q2 = _rows(CASH_FLOW)["2026-06-30"]
    comparative = q2[PRIOR_YEAR_COMPARATIVE_KEY]
    assert comparative["date"] == "2025-06-30"
    # 1092.8 - 852.7; mixing in the first-filed Q1 (-182.7) gives 1275.5.
    assert _close(comparative["operatingCashFlow"], 240.1 * M)
    assert _close(comparative["stockBasedCompensation"], 196.2 * M)


def test_q1_comparative_is_the_three_month_fact():
    q1 = _rows(CASH_FLOW)["2026-03-31"]
    assert _close(q1[PRIOR_YEAR_COMPARATIVE_KEY]["operatingCashFlow"], 852.7 * M)


def test_as_first_reported_rows_are_unchanged():
    rows = _rows(CASH_FLOW)
    assert _close(rows["2025-06-30"]["operatingCashFlow"], 328.4 * M)
    assert _close(rows["2025-03-31"]["operatingCashFlow"], -182.7 * M)
    # No 2024 quarters were filed, so the 2025 rows have no comparative.
    assert PRIOR_YEAR_COMPARATIVE_KEY not in rows["2025-06-30"]


def test_annual_rows_have_no_comparative():
    rows = _rows(CASH_FLOW, report_type="ALL")
    assert PRIOR_YEAR_COMPARATIVE_KEY not in rows["2025-12-31"]
    assert PRIOR_YEAR_COMPARATIVE_KEY in rows["2026-06-30"]


def test_income_comparative_skips_per_share_figures():
    q1_26 = ("2026-01-01", "2026-03-31", "10-Q", "2026-05-07", 2026, "Q1")
    q1_25 = ("2025-01-01", "2025-03-31", "10-Q", "2026-05-07", 2026, "Q1")
    facts = {
        "Revenues": [(1413.0 * M, q1_26), (2034.3 * M, q1_25)],
        "NetIncomeLoss": [(-394.1 * M, q1_26), (65.6 * M, q1_25)],
        "EarningsPerShareBasic": [(-1.49, q1_26), (0.26, q1_25)],
    }
    comparative = _rows(facts, "income_statement")["2026-03-31"][
        PRIOR_YEAR_COMPARATIVE_KEY
    ]
    assert _close(comparative["revenue"], 2034.3 * M)
    assert _close(comparative["netIncome"], 65.6 * M)
    assert "eps" not in comparative


def test_balance_sheets_have_no_comparative():
    instant = {"val": 10 * M, "end": "2026-03-31", "form": "10-Q"}
    instant.update({"filed": "2026-05-07", "fy": 2026, "fp": "Q1"})
    company_facts = {
        "facts": {
            "us-gaap": {
                tag: {"units": {"USD": [dict(instant)]}}
                for tag in ("Assets", "Liabilities", "StockholdersEquity")
            }
        }
    }
    [row] = _get_financial_statement_data(
        CIK,
        "balance_sheet",
        10,
        "10-Q",
        {},
        lambda _: CIK,
        lambda _: company_facts,
    )
    assert PRIOR_YEAR_COMPARATIVE_KEY not in row
