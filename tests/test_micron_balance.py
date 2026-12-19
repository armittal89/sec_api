"""MU FY2026: marketable investments and debt including finance leases."""

from sec_financial_data.sec_financial_data import _get_financial_statement_data

M = 1_000_000
VALUES = {
    "Assets": 195888 * M,
    "StockholdersEquity": 138378 * M,
    "Liabilities": 57510 * M,
    "DebtCurrent": 491 * M,
    "LongTermDebt": 2792 * M,
    "LongTermDebtAndCapitalLeaseObligations": 4688 * M,
    "DebtAndCapitalLeaseObligations": 5179 * M,
    "AvailableForSaleSecuritiesDebtSecuritiesNoncurrent": 30019 * M,
}


def _balance(values):
    facts = {
        "facts": {
            "us-gaap": {
                tag: {
                    "units": {
                        "USD": [
                            {
                                "val": value,
                                "end": "2026-09-03",
                                "form": "10-K",
                                "filed": "2026-10-09",
                                "fy": 2026,
                                "fp": "FY",
                            }
                        ]
                    }
                }
                for tag, value in values.items()
            }
        }
    }
    [row] = _get_financial_statement_data(
        "0000723125",
        "balance_sheet",
        5,
        "10-K",
        {},
        lambda _: "0000723125",
        lambda _: facts,
    )
    return row


def test_reported_debt_includes_finance_leases_without_double_counting():
    row = _balance(VALUES)
    assert row["longTermDebt"] == 4688 * M
    assert row["shortTermDebt"] == 491 * M
    assert row["totalDebt"] == 5179 * M


def test_debt_components_include_finance_leases_without_a_reported_total():
    values = dict(VALUES)
    del values["DebtAndCapitalLeaseObligations"]
    row = _balance(values)
    assert row["totalDebt"] == 5179 * M


def test_marketables_remain_separate_from_strategic_investments():
    row = _balance(dict(VALUES, LongTermInvestments=40000 * M))
    assert row["longTermMarketableInvestments"] == 30019 * M
    assert row["longTermInvestments"] == 40000 * M


def test_strategic_investments_do_not_become_cash():
    values = dict(VALUES, LongTermInvestments=40000 * M)
    del values["AvailableForSaleSecuritiesDebtSecuritiesNoncurrent"]
    assert _balance(values)["longTermMarketableInvestments"] == 0


def test_noncurrent_debt_and_current_maturities_are_not_subtracted_twice():
    row = _balance(dict(VALUES, LongTermDebtCurrent=100 * M))
    assert row["longTermDebt"] == 4688 * M
    assert row["totalDebt"] == 5179 * M


def test_legacy_capital_leases_inside_combined_debt_are_not_added_again():
    values = dict(
        VALUES,
        CapitalLeaseObligationsCurrent=491 * M,
        CapitalLeaseObligationsNoncurrent=1896 * M,
        LongTermDebtAndCapitalLeaseObligationsCurrent=491 * M,
    )
    del values["DebtAndCapitalLeaseObligations"]
    assert _balance(values)["totalDebt"] == 5179 * M
