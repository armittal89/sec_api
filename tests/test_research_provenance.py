"""Supplemented rows become available on the last contributing filing date."""

import pytest

from sec_financial_data.sec_financial_data import SECHelper, _fill_short_span_groups


def test_short_span_fill_keeps_latest_contributing_date():
    report = {"data": {}, "dataSupplementedFrom": "2021-02-01"}
    later = [
        {"filedAt": "2020-02-01", "data": {"Revenues": 100}},
        {"filedAt": "2022-02-01", "data": {"OperatingIncomeLoss": 20}},
    ]
    filled = _fill_short_span_groups(report, later, {"Revenues", "OperatingIncomeLoss"})
    assert filled["dataSupplementedFrom"] == "2022-02-01"
    assert filled["data"]["Revenues"] == 100
    assert filled["data"]["OperatingIncomeLoss"] == 20


@pytest.mark.parametrize(
    "disclosures, expected_date",
    [
        pytest.param(
            {2020: {"NetIncomeLoss": 10, "Revenues": 100}},
            "2020-02-20",
            id="single-donor",
        ),
        pytest.param(
            {2020: {"NetIncomeLoss": 10, "Revenues": 100}, 2021: {"NetIncomeLoss": 10}},
            "2020-02-20",
            id="ignore-repeat-after-single-donor",
        ),
        pytest.param(
            {
                2020: {"Revenues": 100},
                2021: {"OperatingIncomeLoss": 20},
                2022: {"Revenues": 100},
            },
            "2021-02-20",
            id="last-contributing-sparse-filing",
        ),
    ],
)
def test_formatted_supplemented_row_exposes_availability_provenance(
    disclosures, expected_date
):
    tags = {}
    for year, values in {2019: {"NetIncomeLoss": 10}, **disclosures}.items():
        for tag, value in values.items():
            facts = tags.setdefault(tag, {"units": {"USD": []}})["units"]["USD"]
            facts.append(
                {
                    "val": value,
                    "start": "2018-01-01",
                    "end": "2018-12-31",
                    "filed": f"{year}-02-20",
                    "form": "10-K",
                    "fy": year - 1,
                    "fp": "FY",
                }
            )
    raw = {"cik": 1, "facts": {"us-gaap": tags}}
    rows = SECHelper(offline=True).parse_company_facts(
        raw, "ABC", "income_statement", "10-K"
    )
    row = next(r for r in rows if r["date"] == "2018-12-31")
    assert row["filingDate"] == "2019-02-20"
    assert row["netIncome"] == 10
    assert row["revenue"] == 100
    if any("OperatingIncomeLoss" in values for values in disclosures.values()):
        assert row["operatingIncome"] == 20
    assert row["dataSupplementedFrom"] == expected_date
