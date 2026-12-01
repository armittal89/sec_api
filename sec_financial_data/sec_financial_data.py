import requests
import time
from collections import Counter, OrderedDict, defaultdict
import copy
import json
import hashlib
import re
from datetime import datetime, timedelta
from concurrent.futures import ThreadPoolExecutor, as_completed
import logging
from typing import Any, Callable, Dict, List, Optional, Tuple
import xml.etree.ElementTree as ET

from .patterns import SEC_REQUEST_TIMEOUT_SECONDS
from .share_class_eps import fetch_class_eps_facts, preferred_class_member
from .stock_splits import StockSplitDetector

# Base URLs for SEC EDGAR APIs
SEC_BASE_URL = "https://www.sec.gov"
DATA_SEC_BASE_URL = "https://data.sec.gov"

# Rate limiting: SEC allows up to 10 requests per second.
# We'll implement a simple delay to ensure we don't exceed this.
# A more robust solution for high-volume usage might involve a token
# bucket algorithm.
LAST_REQUEST_TIME = 0
REQUEST_INTERVAL = 0.11  # Approximately 9 requests per second to be safe

logger = logging.getLogger("sec_financial_data")
if not logger.hasHandlers():
    handler = logging.StreamHandler()
    formatter = logging.Formatter("[%(asctime)s] %(levelname)s:%(name)s: %(message)s")
    handler.setFormatter(formatter)
    logger.addHandler(handler)
logger.setLevel(logging.INFO)


# =============================================================================
# TAG MAPPINGS - Centralized tag definitions for US GAAP and IFRS
# =============================================================================

# Tag mappings with primary (US GAAP) and alternate (IFRS) tags
# Format: {output_field: [primary_tag, *alternate_tags]}
TAG_MAPPINGS = {
    "longTermMarketableInvestments": [
        "MarketableSecuritiesNoncurrent",
        "AvailableForSaleSecuritiesDebtSecuritiesNoncurrent",
        "DebtSecuritiesAvailableForSaleExcludingAccruedInterestNoncurrent",
    ],
    # Revenue tags - priority-ordered, but read via _get_revenue_value,
    # which overrides the order when candidates disagree. Contract revenue
    # comes first because BLK FY2023 `Revenues` is one line item ($11.01B)
    # against a $17.86B contract total (GIS: ~$20B vs a $2.04B
    # segment-level `Revenues`); HUM FY2025 is the reverse (contract
    # $5.8B services line, `Revenues` $129.7B total).
    "revenue": [
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "RevenueFromContractWithCustomerIncludingAssessedTax",
        "Revenues",
        "RevenuesExcludingInterestAndDividends",  # pre-ASC-606 fallback -
        # see the allow-list comment above for why this is needed at all.
        "SalesRevenueNet",
        "SalesRevenueGoodsNet",
        "SalesRevenueServicesNet",
        "Revenue",  # IFRS
        "RevenueFromContractsWithCustomers",  # IFRS
        "RevenueFromSaleOfGoods",  # IFRS
        "RevenueFromRenderingOfServices",  # IFRS
    ],
    "costOfRevenue": [
        "CostOfRevenue",
        "CostOfGoodsAndServicesSold",
        "CostOfSales",  # IFRS
        "CostOfMerchandiseSold",  # IFRS
    ],
    # Net Income tags
    "netIncome": [
        "NetIncomeLoss",
        "NetIncomeLossAvailableToCommonStockholdersBasic",
        "NetIncomeLossFromContinuingOperationsAvailableToCommonShareholdersBasic",
        "ProfitLoss",  # IFRS
        "ProfitLossAttributableToOwnersOfParent",  # IFRS
    ],
    # Operating Income tags
    "operatingIncome": [
        "OperatingIncomeLoss",
        "ProfitLossFromOperatingActivities",  # IFRS
        "OperatingProfitLoss",  # IFRS
    ],
    # Income Before Tax tags
    "incomeBeforeTax": [
        # The standard US GAAP pre-tax total (GOOGL, most filers).
        "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
        "IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments",
        "IncomeLossFromContinuingOperationsBeforeIncomeTax",
        "IncomeBeforeIncomeTax",
        "IncomeBeforeTax",
        "ProfitLossBeforeTax",  # IFRS
    ],
    # Income Tax tags
    "incomeTax": [
        "IncomeTaxExpenseBenefit",
        "IncomeTaxExpenseContinuingOperations",  # IFRS
        "AdjustmentsForIncomeTaxExpense",  # IFRS
    ],
    # EPS tags
    "eps": [
        "EarningsPerShareBasic",
        "EarningsPerShareBasicAndDiluted",
        "NetIncomeLossPerOutstandingLimitedPartnershipUnitBasicNetOfTax",  # KKR 2013-17
        "NetIncomeLossPerOutstandingLimitedPartnershipAndGeneralPartnershipUnitBasicAndDiluted",  # ARLP
        "BasicEarningsLossPerShare",  # IFRS
        "EarningsPerShare",  # IFRS
    ],
    "epsDiluted": [
        "EarningsPerShareDiluted",
        "EarningsPerShareBasicAndDiluted",
        "NetIncomeLossNetOfTaxPerOutstandingLimitedPartnershipUnitDiluted",
        "NetIncomeLossPerOutstandingLimitedPartnershipAndGeneralPartnershipUnitBasicAndDiluted",
        "DilutedEarningsLossPerShare",  # IFRS
    ],
    # Shares Outstanding tags
    "sharesOutstanding": [
        "WeightedAverageNumberOfSharesOutstandingBasic",
        "WeightedAverageShares",  # IFRS
        "AdjustedWeightedAverageShares",  # IFRS
    ],
    "sharesOutstandingDiluted": [
        "WeightedAverageNumberOfDilutedSharesOutstanding",
        "AdjustedWeightedAverageShares",  # IFRS
    ],
    # Depreciation tags
    "depreciation": [
        "DepreciationDepletionAndAmortization",
        "DepreciationAmortizationAndAccretionNet",
        "DepreciationAndAmortization",
        "DepreciationAndAmortisationExpense",  # IFRS
        # IFRS AdjustmentsForDepreciationExpense is summed with amortisation
        # in _get_depreciation_value, so it is not listed here.
    ],
    # Interest tags
    "interestIncome": [
        "InterestIncome",
        "FinanceIncome",  # IFRS
        "AdjustmentsForFinanceIncome",  # IFRS
    ],
    "interestExpense": [
        "InterestExpense",
        # 2024+ taxonomy name for non-bank interest expense.
        "InterestExpenseNonoperating",
        "InterestAndDebtExpense",
        # INTU tags only this (FY2026 256M).
        "InterestExpenseDebt",
        "FinanceCosts",  # IFRS
        "AdjustmentsForFinanceCosts",  # IFRS
    ],
    # Cash tags
    "cash": [
        "CashAndCashEquivalentsAtCarryingValue",
        "CashAndCashEquivalents",  # IFRS
        "Cash",  # IFRS
        "CashEquivalents",  # IFRS
        "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents",
    ],
    # Assets tags
    "totalAssets": [
        "Assets",
        "TotalAssets",
    ],
    "currentAssets": [
        "AssetsCurrent",
        "CurrentAssets",  # IFRS
    ],
    "nonCurrentAssets": [
        "AssetsNoncurrent",
        "NoncurrentAssets",  # IFRS
    ],
    # Liabilities tags
    "totalLiabilities": [
        "Liabilities",
        "TotalLiabilities",
    ],
    "currentLiabilities": [
        "LiabilitiesCurrent",
        "CurrentLiabilities",  # IFRS
    ],
    "nonCurrentLiabilities": [
        "LiabilitiesNoncurrent",
        "NoncurrentLiabilities",  # IFRS
    ],
    # Equity tags
    "equity": [
        "StockholdersEquity",
        "TotalStockholdersEquity",
        "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
        "Equity",  # IFRS
        "EquityAttributableToOwnersOfParent",  # IFRS
    ],
    # Cash Flow tags
    # The total (incl. discontinued operations) wins; some 10-Ks tag only the
    # continuing-operations total (COST FY2017/18).
    "operatingCashFlow": [
        "NetCashProvidedByUsedInOperatingActivities",
        "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations",
        "OperatingCashFlow",
        "NetOperatingCashFlow",
        "CashFlowsFromUsedInOperatingActivities",  # IFRS
        "CashFlowsFromUsedInOperations",  # IFRS
    ],
    "investingCashFlow": [
        "NetCashProvidedByUsedInInvestingActivities",
        "NetCashProvidedByUsedInInvestingActivitiesContinuingOperations",
        "CashFlowsFromUsedInInvestingActivities",  # IFRS
    ],
    "financingCashFlow": [
        "NetCashProvidedByUsedInFinancingActivities",
        "NetCashProvidedByUsedInFinancingActivitiesContinuingOperations",
        "CashFlowsFromUsedInFinancingActivities",  # IFRS
    ],
    "capex": [
        "PaymentsToAcquirePropertyPlantAndEquipment",
        "PaymentsToAcquireProductiveAssets",
        "PaymentsToAcquireOtherProductiveAssets",
        "CapitalizedComputerSoftwareAdditions",  # e.g. Lyft - no PP&E-style
        # capex tag at all, reports capitalized internally-developed
        # software as its only capex-equivalent line item. Without this,
        # _get_value_from_tags falls through to its `default=0`, which
        # then silently zeroes both capitalExpenditure and freeCashFlow
        # (freeCashFlow = operatingCashFlow - capex, so freeCashFlow
        # trivially equals operatingCashFlow instead of being computed).
        "PurchaseOfPropertyPlantAndEquipment",  # IFRS
    ],
    "intangibleCapex": [
        "PaymentsToAcquireIntangibleAssets",
        "CapitalizedComputerSoftwareAdditions",
        "PurchaseOfIntangibleAssets",  # IFRS
    ],
}

# Key items for data completeness checking by statement type
_FISCAL_YEAR_END_TOLERANCE_DAYS = 6
# Number of most recent single-endDate fiscal-year buckets used to establish a
# company's (endDate_year - fiscalYear) labeling convention in Step 6.05.
_OFFSET_RECENT_BUCKETS = 5
_MAX_FISCAL_LABEL_PASSES = 25


def _parse_iso_date(date_str):
    """Parse a 'YYYY-MM-DD' string to a date; return None if missing/malformed."""
    try:
        return datetime.strptime(date_str, "%Y-%m-%d").date()
    except (TypeError, ValueError):
        return None


# Shortest duration accepted as a fiscal year: above a quarter, below a stub year.
_MIN_ANNUAL_SPAN_DAYS = 250


# A real Q4 reaches this share of the prior year only at a ~2.4x annualized
# growth run rate; rare but real (NVDA Q4 FY2025 was 65% of FY2024).
_MISDATED_ANNUAL_MIN_RATIO = 0.6

# Parent's share first, to pair with NetIncomeLoss.
_DISCONTINUED_OPERATIONS_TAGS = [
    "IncomeLossFromDiscontinuedOperationsNetOfTaxAttributableToReportingEntity",
    "IncomeLossFromDiscontinuedOperationsNetOfTax",
    "NetIncomeLossFromDiscontinuedOperationsNetOfTax",
]

# EPS field -> (continuing-operations tags, discontinued-operations tags) for
# filers that tag no total EPS (ABNB, MNST).
_CONTINUING_EPS_TAGS = {
    "eps": (
        (
            "IncomeLossFromContinuingOperationsPerBasicShare",
            "IncomeLossFromContinuingOperationsPerBasicAndDilutedShare",
        ),
        (
            "IncomeLossFromDiscontinuedOperationsNetOfTaxPerBasicShare",
            "IncomeLossFromDiscontinuedOperationsNetOfTaxPerBasicAndDilutedShare",
            # Taxonomy 2022+ names (AGL).
            "DiscontinuedOperationIncomeLossFromDiscontinuedOperationNetOfTaxPerBasicShare",
            "DiscontinuedOperationIncomeLossFromDiscontinuedOperationNetOfTaxPerBasicAndDilutedShare",
        ),
    ),
    "epsDiluted": (
        (
            "IncomeLossFromContinuingOperationsPerDilutedShare",
            "IncomeLossFromContinuingOperationsPerBasicAndDilutedShare",
        ),
        (
            "IncomeLossFromDiscontinuedOperationsNetOfTaxPerDilutedShare",
            "IncomeLossFromDiscontinuedOperationsNetOfTaxPerBasicAndDilutedShare",
            "DiscontinuedOperationIncomeLossFromDiscontinuedOperationNetOfTaxPerDilutedShare",
            "DiscontinuedOperationIncomeLossFromDiscontinuedOperationNetOfTaxPerBasicAndDilutedShare",
        ),
    ),
}


def _annual_fact_values(values, prior_year_value=None):
    """Drops sub-annual duration facts from a 10-K report's (span, value) list.

    `prior_year_value` (stable tags only) keeps a short-span fact that is
    really annual: LHX's FY2025 revenue is dated from the Q4 start.
    """
    if all(span == 0 for span, _ in values):
        return values  # instant (balance-sheet) facts
    annual = [sv for sv in values if sv[0] >= _MIN_ANNUAL_SPAN_DAYS]
    if annual or not prior_year_value or prior_year_value <= 0:
        return annual
    return [
        sv
        for sv in values
        if sv[1] > 0 and sv[1] >= _MISDATED_ANNUAL_MIN_RATIO * prior_year_value
    ]


# Refilled from a later 10-K's comparative when the original 10-K tagged them
# only for Q4 (MPC FY2016 revenue). Per-share and share counts are left out: a
# later filing may be post-split.
_COMPARATIVE_FILL_GROUPS = (
    "revenue",
    "costOfRevenue",
    "operatingIncome",
    "incomeBeforeTax",
    "incomeTax",
    "netIncome",
)


def _tag_groups(tag):
    """The TAG_MAPPINGS groups that list `tag`."""
    return [group for group in TAG_MAPPINGS.values() if tag in group]


def _tag_group_peers(tag):
    """`tag` plus every tag sharing a TAG_MAPPINGS group with it."""
    return {tag}.union(*_tag_groups(tag))


def _merge_missing_groups(
    data, later_reports, skip_tags
) -> Tuple[Dict[str, Any], Optional[str]]:
    """Return the merged data and the latest filing date that supplied a missing group.

    Only grouped tags are borrowed, and never into a group the original
    already reports, so a later filing can't shift a value derived from the
    original's components (MSFT FY2015 operating cash flow). `skip_tags`
    (per-share, share counts: a later filing may be post-split) are never
    borrowed.
    """
    merged = dict(data)
    source = None
    for later in later_reports:
        for tag, value in later.get("data", {}).items():
            if not value or tag in skip_tags:
                continue
            groups = _tag_groups(tag)
            if not groups:
                continue
            peers = {tag}.union(*groups)
            if tag in TAG_MAPPINGS["depreciation"]:
                # INTC 2015 sums the components into 8.7B of D&A.
                peers |= _DEPRECIATION_COMPONENT_TAGS
            if any(merged.get(t) for t in peers):
                continue
            merged[tag] = value
            source = later["filedAt"]  # Reports are ordered earliest first.
    return merged, source


def _fill_short_span_groups(report, later_reports, short_span_tags):
    """Fills tag groups `report` had only sub-annual facts for from a later 10-K."""
    if not short_span_tags:
        return report
    data = report["data"]
    filled, source = {}, None
    for group in _COMPARATIVE_FILL_GROUPS:
        tags = TAG_MAPPINGS[group]
        if short_span_tags.isdisjoint(tags) or any(data.get(t) for t in tags):
            continue
        for later in later_reports:
            values = {t: later["data"][t] for t in tags if later["data"].get(t)}
            if values:
                filled.update(values)
                source = max(source or "", later["filedAt"])
                break
    if not filled:
        return report
    merged = dict(report)
    merged["data"] = {**data, **filled}
    merged["dataSupplementedFrom"] = max(
        merged.get("dataSupplementedFrom") or "", source
    )
    return merged


def _prior_year_value(annual_values_by_end, end_date):
    """The annual value ending 300-430 days before `end_date`, if any."""
    end_d = _parse_iso_date(end_date)
    if end_d is None:
        return None
    for prior_end, value in annual_values_by_end.items():
        prior_d = _parse_iso_date(prior_end)
        if prior_d is not None and 300 <= (end_d - prior_d).days <= 430:
            return value
    return None


def _fact_span_days(start_date, end_date):
    """Length in days of a duration fact; 0 for instant facts or bad dates."""
    start_d, end_d = _parse_iso_date(start_date), _parse_iso_date(end_date)
    if start_d is None or end_d is None:
        return 0
    return (end_d - start_d).days


# Quarter lengths in 52/53-week and calendar fiscal years (13 or 14 weeks).
_MIN_QUARTER_SPAN_DAYS = 75
_MAX_QUARTER_SPAN_DAYS = 105

# Sentinel: the 10-Q report has no usable discrete-quarter value for a tag.
_NO_QUARTER_VALUE = object()


def _ten_q_value(facts, ytd_by_start, end_date, per_share, share_count):
    """Discrete-quarter value of one tag in a 10-Q report.

    `facts` are the report's (start, span_days, value) duration facts.
    `ytd_by_start` maps start -> {end: (filed, value)} over all 10-Q facts of
    the tag. 10-Qs tag year-to-date facts beside (cash flow: instead of)
    three-month ones; a YTD-only flow value becomes YTD minus the prior
    quarter's YTD from the same fiscal-year start. Returns _NO_QUARTER_VALUE
    when neither works; per-share and share counts are never differenced.
    """
    quarter = [
        (span, value)
        for _, span, value in facts
        if _MIN_QUARTER_SPAN_DAYS <= span <= _MAX_QUARTER_SPAN_DAYS
    ]
    if quarter:
        if per_share:
            return max(v for _, v in quarter)
        if share_count:
            return min(v for _, v in quarter)
        return max(quarter, key=lambda sv: sv[0])[1]
    longer = [f for f in facts if f[1] > _MAX_QUARTER_SPAN_DAYS]
    if not longer:
        # Only a short stub period (post-IPO/spin-off): it is the whole quarter.
        return max(facts, key=lambda f: f[1])[2]
    if per_share or share_count:
        return _NO_QUARTER_VALUE
    start, _, ytd_value = max(longer, key=lambda f: f[1])
    end_d = _parse_iso_date(end_date)
    earlier = [
        e for e in ytd_by_start.get(start, {}) if e < end_date and _parse_iso_date(e)
    ]
    if end_d is None or not earlier:
        return _NO_QUARTER_VALUE
    prior_end = max(earlier)
    gap = (end_d - _parse_iso_date(prior_end)).days
    if not _MIN_QUARTER_SPAN_DAYS <= gap <= _MAX_QUARTER_SPAN_DAYS:
        return _NO_QUARTER_VALUE
    return ytd_value - ytd_by_start[start][prior_end][1]


def _ytd_as_filed_by(ytd_history, filed_at):
    """start -> {end: (filed, value)}, the latest figure filed by `filed_at`."""
    view = {}
    for start, by_end in ytd_history.items():
        for end, reported in by_end.items():
            known = [r for r in reported if r[0] <= filed_at]
            if known:
                view.setdefault(start, {})[end] = max(known, key=lambda r: r[0])
    return view


# A 10-Q row's prior-year quarter as recast in that same filing.
PRIOR_YEAR_COMPARATIVE_KEY = "priorYearComparative"
_COMPARATIVE_MIN_DAYS, _COMPARATIVE_MAX_DAYS = 350, 380
_COMPARATIVE_FLOW_STATEMENTS = ("income_statement", "cash_flow")
# Marks a comparative report in Step 8; value = its parent row's index.
_COMPARATIVE_OF = "_comparativeOf"
# Row metadata and per-share/share-count figures (split-sensitive, not summed).
_COMPARATIVE_EXCLUDED_FIELDS = frozenset(
    {
        "symbol",
        "reportedCurrency",
        "cik",
        "filingDate",
        "acceptedDate",
        "dataSupplementedFrom",
        "fiscalYear",
        "period",
        "fiscalDateEnding",
        "_formType_original",
        "eps",
        "epsDiluted",
        "weightedAverageShsOut",
        "weightedAverageShsOutDil",
    }
)


def _prior_year_comparative_report(
    report, statement_type, same_filing_data_by_report, key_items
):
    """The 10-Q's own prior-year quarter as a report, or None.

    A filer that recasts prior periods (reclassification, discontinued
    operations) restates them only in later filings; the as-first-reported
    prior-year row is then on a different basis than this quarter.
    """
    if (
        statement_type not in _COMPARATIVE_FLOW_STATEMENTS
        or report.get("formGroup") != "10-Q"
        or str(report.get("formType", "")).upper().startswith("6-K")
    ):
        return None
    end = _parse_iso_date(report.get("endDate"))
    if end is None:
        return None
    candidates = []
    for key, data in same_filing_data_by_report.items():
        prior_end = _parse_iso_date(key[1])
        if key[0] != "10-Q" or key[2] != report.get("filedAt") or prior_end is None:
            continue
        gap = (end - prior_end).days
        if _COMPARATIVE_MIN_DAYS <= gap <= _COMPARATIVE_MAX_DAYS:
            candidates.append((abs(gap - 364), key[1], data))
    if not candidates:
        return None
    _, prior_end, data = min(candidates, key=lambda c: c[0])
    if _count_nonzero_key_items(data, key_items) < 2:
        return None
    return {**report, "endDate": prior_end, "startDate": None, "data": data}


def _comparative_fields(item):
    """Summable figures of a formatted comparative row, plus its date."""
    return {k: v for k, v in item.items() if k not in _COMPARATIVE_EXCLUDED_FIELDS}


def _sum_fiscal_year_quarters(quarters, start_date, end_date):
    """Sum of four back-to-back quarterly facts spanning exactly start..end, else None."""
    by_end = {end: (start, value) for start, end, value in quarters}
    total, cursor, start = 0, end_date, None
    for _ in range(4):
        if cursor not in by_end:
            return None
        start, value = by_end[cursor]
        total += value
        cursor = (_parse_iso_date(start) - timedelta(days=1)).isoformat()
    return total if start == start_date else None


def _fill_from_quarter_sums(report, quarter_facts, fiscal_year_starts):
    """Fills tags `report` still lacks from the four quarters its own 10-K tagged.

    AAPL's FY2012 10-K tags dividends paid, and GIS's 10-Ks gross profit, only
    in the quarterly footnote. Runs after the later-filing fills so that a
    sparse report still borrows the later annual figures (NEM revenue), and
    skips a tag whose TAG_MAPPINGS group already has a value, so a summed
    sub-line can't compete with a reported total (GE contract revenue).
    The quarters must span a fiscal year the filing reports, not a trailing
    twelve months ending mid-year (BBY).
    """
    data = report["data"]
    filled = {}
    for tag, quarters in quarter_facts.items():
        if any(data.get(t) for t in _tag_group_peers(tag)):
            continue
        for start in fiscal_year_starts:
            total = _sum_fiscal_year_quarters(quarters, start, report["endDate"])
            if total is not None:
                filled[tag] = total
                break
    if not filled:
        return report
    merged = dict(report)
    merged["data"] = {**data, **filled}
    return merged


def _count_nonzero_key_items(data, key_items):
    """Count how many of `key_items` carry a non-zero value in `data`."""
    return sum(1 for item in key_items if data.get(item, 0) != 0)


def _circular_day_of_year_distance(month_day_1, month_day_2):
    """
    Circular distance in days between two 'MM-DD' strings, treating the year
    as a 366-day cycle (so '12-31' and '01-02' are 2 days apart). Both are
    mapped onto leap year 2000 so '02-29' is a well-defined neighbor of
    '02-28'. Returns None if either input is unparseable.
    """
    days = []
    for month_day in (month_day_1, month_day_2):
        parsed = _parse_iso_date(f"2000-{month_day}")
        if parsed is None:
            return None
        days.append(parsed.timetuple().tm_yday)
    diff = abs(days[0] - days[1])
    return min(diff, 366 - diff)


KEY_ITEMS = {
    "income_statement": {
        "us_gaap": [
            "Revenues",
            "RevenueFromContractWithCustomerIncludingAssessedTax",
            "OperatingIncomeLoss",
            "NetIncomeLoss",
            "CostOfRevenue",
            "GrossProfit",
        ],
        "ifrs": [
            "Revenue",
            "RevenueFromContractsWithCustomers",
            "ProfitLossFromOperatingActivities",
            "ProfitLoss",
            "CostOfSales",
            "GrossProfit",
        ],
    },
    "balance_sheet": {
        "us_gaap": [
            "CashAndCashEquivalentsAtCarryingValue",
            "AssetsCurrent",
            "Assets",
            "LiabilitiesCurrent",
            "StockholdersEquity",
        ],
        "ifrs": [
            "CashAndCashEquivalents",
            "CurrentAssets",
            "Assets",
            "CurrentLiabilities",
            "Equity",
        ],
    },
    "cash_flow": {
        "us_gaap": [
            "NetCashProvidedByUsedInOperatingActivities",
            "OperatingCashFlow",
            "NetOperatingCashFlow",
            "NetIncomeLoss",
            "DepreciationDepletionAndAmortization",
        ],
        "ifrs": [
            "CashFlowsFromUsedInOperatingActivities",
            "CashFlowsFromUsedInOperations",
            "ProfitLoss",
            "AdjustmentsForDepreciationExpense",
            "AdjustmentsForAmortisationExpense",
        ],
    },
}

# Tags that make a duration report a real period rather than footnote-only
# facts; broader than KEY_ITEMS (FOXA has no `Revenues`/`NetIncomeLoss`).
_PERIOD_DEFINING_TAGS = {
    statement_type: frozenset(
        tag
        for taxonomy_tags in KEY_ITEMS[statement_type].values()
        for tag in taxonomy_tags
    ).union(*(TAG_MAPPINGS[name] for name in mapping_names))
    for statement_type, mapping_names in (
        ("income_statement", ("revenue", "netIncome", "operatingIncome")),
        ("cash_flow", ("operatingCashFlow", "netIncome")),
    )
}


def _get_value_from_tags(
    data_dict: Dict[str, Any], tags: List[str], default: Any = 0
) -> Any:
    """
    Retrieves a financial value by trying multiple tags in order.

    This helper function attempts to find a non-None, non-zero value from a list of tags.
    It tries each tag in order until it finds a valid value.

    Args:
        data_dict: Dictionary containing financial data with XBRL tags as keys.
        tags: List of tags to try in order of preference.
        default: Value to return if no tag yields a valid value. Defaults to 0.

    Returns:
        The first non-zero value found, or the default value.
    """
    for tag in tags:
        if tag in data_dict:
            val = data_dict.get(tag)
            if val is not None and val != 0:
                return val
    return default


_CONTRACT_REVENUE_TAGS = (
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "RevenueFromContractWithCustomerIncludingAssessedTax",
)
# Insurance premiums, leases, interest: revenue outside ASC 606.
_NON_CONTRACT_REVENUE_TAG = "RevenueNotFromContractWithCustomer"
# Total-cost tags for the revenue = operating income + total costs identity.
# Not `OperatingExpenses`: many filers exclude cost of sales from it, so the
# sum is gross profit (DELL FY2018 matched its $19.86B services line).
_TOTAL_COST_TAGS = ("CostsAndExpenses", "BenefitsLossesAndExpenses")
# Single revenue lines; never the consolidated total.
_REVENUE_COMPONENT_TAGS = (
    "SalesRevenueGoodsNet",
    "SalesRevenueServicesNet",
    "RevenueFromSaleOfGoods",
    "RevenueFromRenderingOfServices",
)
_REVENUE_IDENTITY_TOLERANCE = 0.01
# Below this fraction of the largest candidate, the preferred tag is a sub-line.
_REVENUE_SUBLINE_RATIO = 0.5
# Total derivative gain (loss) tags; some filers present one inside revenue.
_DERIVATIVE_GAIN_LOSS_TAGS = (
    "DerivativeGainLossOnDerivativeNet",
    "DerivativeInstrumentsNotDesignatedAsHedgingInstrumentsGainLossNet",
    "GainLossOnDerivativeInstrumentsNetPretax",
    "GainLossOnPriceRiskDerivativeInstrumentsNotDesignatedAsHedgingInstruments",
    "DerivativeInstrumentsGainLossRecognizedInIncomeNet",
)


def _revenue_candidates(data_dict: Dict[str, Any]) -> set:
    """Non-zero TAG_MAPPINGS["revenue"] values that may be the consolidated total."""
    skipped = set(_REVENUE_COMPONENT_TAGS)
    if (
        _get_value_from_tags(data_dict, [_CONTRACT_REVENUE_TAGS[0]], default=None)
        is not None
    ):
        skipped.add(_CONTRACT_REVENUE_TAGS[1])
    return {
        value
        for value in (
            _get_value_from_tags(data_dict, [tag], default=None)
            for tag in TAG_MAPPINGS["revenue"]
            if tag not in skipped
        )
        if value is not None
    }


def _get_revenue_value(data_dict: Dict[str, Any], default: Any = 0) -> Any:
    """Revenue from TAG_MAPPINGS["revenue"], choosing among candidates that disagree.

    No single tag is reliably the consolidated total: `Revenues` is one
    line or a segment fact for BLK/GIS, contract revenue is only the
    services line for HUM (premiums are insurance), and RSG/HAS tag a gross
    pre-elimination figure as `Revenues`. So: (1) the candidate matching
    contract + non-contract revenue (BRK FY2025: $247.2B + $124.2B =
    `Revenues` $371.4B); else (2) the candidate matching operating income +
    total costs; else (3) the largest candidate when the preferred one is
    under half of it; else (4) the first by tag order.
    The tax-included contract tag is a candidate only without the
    tax-excluded one (PM: $80.7B with excise vs $31.8B net revenue), and
    component lines never are.
    """
    preferred = _get_value_from_tags(data_dict, TAG_MAPPINGS["revenue"], default=None)
    if preferred is None:
        return default
    candidates = _revenue_candidates(data_dict)
    candidates.add(preferred)
    if len(candidates) == 1:
        return preferred

    contract = _get_value_from_tags(
        data_dict, list(_CONTRACT_REVENUE_TAGS), default=None
    )
    non_contract = data_dict.get(_NON_CONTRACT_REVENUE_TAG)
    if contract and non_contract:
        implied = contract + non_contract
        closest = min(candidates, key=lambda value: abs(value - implied))
        if abs(closest - implied) <= _REVENUE_IDENTITY_TOLERANCE * abs(implied):
            return closest

    operating_income = data_dict.get("OperatingIncomeLoss")
    if operating_income is not None:
        for cost_tag in _TOTAL_COST_TAGS:
            total_costs = data_dict.get(cost_tag)
            if not total_costs:
                continue
            implied = operating_income + total_costs
            closest = min(candidates, key=lambda value: abs(value - implied))
            if abs(closest - implied) <= _REVENUE_IDENTITY_TOLERANCE * abs(implied):
                return closest

    largest = max(candidates)
    if preferred < _REVENUE_SUBLINE_RATIO * largest:
        return largest
    return preferred


def _get_revenue_excluding_derivatives(data_dict: Dict[str, Any], revenue: Any) -> Any:
    """`revenue` less a derivative gain (loss) presented inside it.

    EQT books hedging gains/losses in total revenues ($7.50B FY2022 after a
    $4.64B loss, against $12.11B of sales). A derivative tag counts as part of
    revenue only when revenue minus it lands within tolerance of another
    revenue candidate, and closer than revenue itself; otherwise the filer
    reports it outside revenue and `revenue` is returned unchanged.
    """
    if not revenue:
        return revenue
    others = _revenue_candidates(data_dict) - {revenue}
    for tag in _DERIVATIVE_GAIN_LOSS_TAGS:
        derivative = data_dict.get(tag)
        if not derivative:
            continue
        excluded = revenue - derivative
        for other in others:
            gap = abs(excluded - other)
            if gap <= _REVENUE_IDENTITY_TOLERANCE * abs(excluded) and gap < abs(
                revenue - other
            ):
                return excluded
    return revenue


# Summed by _get_depreciation_value when no combined D&A tag is reported.
_DEPRECIATION_COMPONENT_TAGS = frozenset(
    {
        "AdjustmentsForDepreciationExpense",
        "AdjustmentsForAmortisationExpense",
        "Depreciation",
        "AmortizationOfIntangibleAssets",
    }
)


def _get_depreciation_value(data_dict: Dict[str, Any], default: Any = 0) -> Any:
    """Returns D&A, falling back to depreciation plus intangible amortization."""
    value = _get_value_from_tags(data_dict, TAG_MAPPINGS["depreciation"], default=0)
    if value == 0:
        # IFRS filers report the two components separately.
        value = (data_dict.get("AdjustmentsForDepreciationExpense") or 0) + (
            data_dict.get("AdjustmentsForAmortisationExpense") or 0
        )
    if value == 0:
        # Filers without a combined D&A tag (GOOGL tags only `Depreciation`).
        value = (data_dict.get("Depreciation") or 0) + (
            data_dict.get("AmortizationOfIntangibleAssets") or 0
        )
    return value if value != 0 else default


_DILUTED_EPS_TAGS = frozenset(
    TAG_MAPPINGS["epsDiluted"] + list(_CONTINUING_EPS_TAGS["epsDiluted"][0])
)
_EPS_TAGS = frozenset(
    TAG_MAPPINGS["eps"]
    + TAG_MAPPINGS["epsDiluted"]
    + [tag for pair in _CONTINUING_EPS_TAGS.values() for tags in pair for tag in tags]
)


def _get_eps_value(data_dict: Dict[str, Any], field: str) -> Any:
    """Total EPS for `field`, else continuing- plus discontinued-operations EPS."""
    value = _get_value_from_tags(data_dict, TAG_MAPPINGS[field], default=0)
    if value != 0:
        return value
    continuing_tags, discontinued_tags = _CONTINUING_EPS_TAGS[field]
    continuing = _get_first_available_value(data_dict, list(continuing_tags), None)
    if continuing is None:
        return 0
    return continuing + _get_first_available_value(
        data_dict, list(discontinued_tags), 0
    )


def _get_first_available_value(
    data_dict: Dict[str, Any], tags: List[str], default: Any = 0
) -> Any:
    """
    Retrieves the first available value from tags (allows zero values).

    Similar to _get_value_from_tags but returns the first non-None value,
    even if it's zero.

    Args:
        data_dict: Dictionary containing financial data with XBRL tags as keys.
        tags: List of tags to try in order of preference.
        default: Value to return if no tag yields a valid value. Defaults to 0.

    Returns:
        The first non-None value found, or the default value.
    """
    for tag in tags:
        if tag in data_dict:
            val = data_dict.get(tag)
            if val is not None:
                return val
    return default


def _rate_limit():
    """
    Ensures that API requests respect SEC's rate limits (max 10 requests per second).
    Introduces a small delay if requests are being made too quickly.
    """
    global LAST_REQUEST_TIME
    current_time = time.time()
    elapsed = current_time - LAST_REQUEST_TIME
    if elapsed < REQUEST_INTERVAL:
        time.sleep(REQUEST_INTERVAL - elapsed)
    LAST_REQUEST_TIME = time.time()


_SEC_FETCH_ATTEMPTS = 3
_SEC_RETRY_BACKOFF_SECONDS = 2
_RETRYABLE_HTTP_STATUSES = frozenset({429, 500, 502, 503, 504})


def _fetch_sec_bytes(url, headers):
    """Rate-limited GET of an SEC URL, retrying throttling/5xx; raises on HTTP errors."""
    for attempt in range(1, _SEC_FETCH_ATTEMPTS):
        _rate_limit()
        try:
            response = requests.get(
                url, headers=headers, timeout=SEC_REQUEST_TIMEOUT_SECONDS
            )
            if response.status_code not in _RETRYABLE_HTTP_STATUSES:
                response.raise_for_status()
                return response.content
            logger.info(f"SEC returned {response.status_code} for {url}; retrying")
        except (requests.exceptions.ConnectionError, requests.exceptions.Timeout) as e:
            logger.info(f"SEC request failed for {url}: {e}; retrying")
        # SEC answers bursts with 503/429 for a few seconds.
        time.sleep(_SEC_RETRY_BACKOFF_SECONDS * attempt)
    _rate_limit()
    response = requests.get(url, headers=headers, timeout=SEC_REQUEST_TIMEOUT_SECONDS)
    response.raise_for_status()
    return response.content


def _share_class_eps(cik, report, symbol, headers, fetch_bytes=None):
    """(basic, diluted) EPS of the symbol's share class from the report's own filing, None if absent."""
    accession = report.get("accessionNumber")
    if not accession:
        return None, None
    try:
        class_facts = fetch_class_eps_facts(
            cik,
            accession,
            fetch_bytes or (lambda url: _fetch_sec_bytes(url, headers)),
            _EPS_TAGS,
            use_cache=fetch_bytes is None,
        )
    except (requests.exceptions.RequestException, ValueError, ET.ParseError) as e:
        logger.warning(
            f"Share-class EPS unavailable for {symbol} filing {accession}: {e}"
        )
        return None, None

    def _matches_report_span(fact):
        span = _fact_span_days(fact["start"], fact["end"])
        if report["formGroup"] == "10-K":
            return span >= _MIN_ANNUAL_SPAN_DAYS
        # Discrete quarter only, like the 10-Q rows; YTD EPS can't be differenced.
        return _MIN_QUARTER_SPAN_DAYS <= span <= _MAX_QUARTER_SPAN_DAYS

    period_facts = [
        fact
        for fact in class_facts
        if fact["end"] == report["endDate"] and _matches_report_span(fact)
    ]
    member = preferred_class_member(
        [fact["member"] for fact in period_facts],
        symbol if isinstance(symbol, str) else "",
    )
    if member is None:
        return None, None

    member_data = {
        fact["concept"]: fact["value"]
        for fact in period_facts
        if fact["member"] == member
    }
    basic = _get_eps_value(member_data, "eps")
    diluted = _get_eps_value(member_data, "epsDiluted")
    if diluted == 0 and not any(tag in member_data for tag in _DILUTED_EPS_TAGS):
        # Filers without dilutive securities report basic EPS only (BRK).
        diluted = basic
    return basic or None, diluted or None


# Manual TTL cache (not lru_cache) keyed by headers_tuple: a long-running process
# that hits this once via lru_cache would permanently keep whatever it got back
# for its entire lifetime - including an empty/incomplete map from a transient
# fetch failure or a truncated response, with no way to recover short of a
# restart. Refreshing after CIK_MAP_TTL_SECONDS, and letting callers force a
# refresh on a lookup miss, bounds how long a bad map can silently persist.
CIK_MAP_TTL_SECONDS = 24 * 60 * 60
_cik_map_cache = {}  # headers_tuple -> {"map": dict, "fetched_at": float}


def _fetch_and_cache_cik_map(headers_tuple, force_refresh=False):
    """
    Fetches and caches the company ticker to CIK mapping from SEC.gov.
    The CIKs are padded with leading zeros to 10 digits as required by some SEC APIs.
    Cached per headers_tuple (different User-Agents could see different maps,
    though typically it's one map) with a TTL, not indefinitely.

    Args:
        force_refresh (bool): Bypass the cache and re-fetch even if a cached
            entry is still within its TTL - used to recover from a map that's
            missing a symbol that genuinely exists on SEC.gov.

    Returns:
        dict: A dictionary where keys are uppercase ticker symbols and values
              are 10-digit CIK strings. Returns the last-known-good map (or an
              empty dict if none) on fetch error, rather than caching the error.
    """
    cached = _cik_map_cache.get(headers_tuple)
    if (
        not force_refresh
        and cached
        and (time.time() - cached["fetched_at"]) < CIK_MAP_TTL_SECONDS
    ):
        return cached["map"]

    _rate_limit()
    headers = dict(headers_tuple)  # Convert back from tuple for requests
    url = f"{SEC_BASE_URL}/files/company_tickers.json"
    try:
        response = requests.get(
            url, headers=headers, timeout=SEC_REQUEST_TIMEOUT_SECONDS
        )
        response.raise_for_status()  # Raise an HTTPError for bad responses (4xx or 5xx)
        data = response.json()

        # The JSON structure is a dict with numeric keys, each value is a dict like {"cik_str": 320193, "ticker": "AAPL", "title": "Apple Inc."}
        # Create a dictionary mapping ticker to CIK (padded to 10 digits)
        cik_map = {
            item["ticker"].upper(): str(item["cik_str"]).zfill(10)
            for item in data.values()
        }
        _cik_map_cache[headers_tuple] = {"map": cik_map, "fetched_at": time.time()}
        return cik_map
    except requests.exceptions.RequestException as e:
        print(
            f"Error fetching CIK map with User-Agent '{headers.get('User-Agent')}': {e}"
        )
        # Keep serving the last-known-good map (still better than nothing) and
        # don't refresh fetched_at, so the next call retries instead of being
        # stuck on this failure for a full TTL window.
        return cached["map"] if cached else {}


def _get_cik_from_map(symbol, cik_map):
    """
    Retrieves the Central Index Key (CIK) for a given stock ticker symbol.

    Args:
        symbol (str): The stock ticker symbol (e.g., "AAPL").

    Returns:
        str: The 10-digit CIK as a string, or None if not found.
    """
    # Manual overrides for companies with incorrect CIKs in SEC company tickers
    manual_overrides = {
        "BLK": "0001364742",  # Correct CIK for BlackRock, Inc.
        "DLO": "0001846832",  # Correct CIK for DLocal.
    }

    # Check manual overrides first
    if symbol.upper() in manual_overrides:
        return manual_overrides[symbol.upper()]

    # Fall back to SEC company tickers
    return cik_map.get(symbol.upper())


def _get_company_facts_request(symbol_or_cik, headers, get_cik_func):
    """
    Fetches all company facts (XBRL disclosures) for a given company.
    This provides a comprehensive dataset for a company, including various
    financial concepts and their reported values over different periods.

    Args:
        symbol_or_cik (str): The stock ticker symbol (e.g., "AAPL") or
                             the 10-digit CIK (e.g., "0000320193").
        headers (dict): The HTTP headers to use for the request.
        get_cik_func (callable): A function to resolve a symbol to a CIK.

    Returns:
        dict: A dictionary containing all company facts in JSON format,
              or None if the data cannot be retrieved.
    """
    cik = symbol_or_cik
    if not cik.isdigit() or len(cik) != 10:
        cik = get_cik_func(symbol_or_cik)  # Use the passed function
        if not cik:
            print(f"Error: Could not find CIK for symbol: {symbol_or_cik}")
            return None

    url = f"{DATA_SEC_BASE_URL}/api/xbrl/companyfacts/CIK{cik}.json"
    try:
        response_bytes = _fetch_sec_bytes(url, headers)
        return json.loads(response_bytes)
    except requests.exceptions.RequestException as e:
        print(f"Error fetching company facts for CIK {cik}: {e}")
        return None
    except Exception as e:
        print(f"Unexpected error fetching company facts for CIK {cik}: {e}")
        return None


def _get_company_concept_request(symbol_or_cik, taxonomy, tag, headers, get_cik_func):
    """
    Fetches specific XBRL concept data for a given company.
    Examples of taxonomy: "us-gaap", "ifrs-full", "dei", "srt"
    Examples of tag: "Revenues", "Assets", "NetIncomeLoss", "EarningsPerShareBasic"

    Args:
        symbol_or_cik (str): The stock ticker symbol (e.g., "AAPL") or
                             the 10-digit CIK (e.g., "0000320193").
        taxonomy (str): The XBRL taxonomy (e.g., "us-gaap").
        tag (str): The XBRL tag/concept (e.g., "Revenues").
        headers (dict): The HTTP headers to use for the request.
        get_cik_func (callable): A function to resolve a symbol to a CIK.

    Returns:
        dict: A dictionary containing the concept data in JSON format,
              or None if the data cannot be retrieved.
    """
    cik = symbol_or_cik
    if not cik.isdigit() or len(cik) != 10:
        cik = get_cik_func(symbol_or_cik)  # Use the passed function
        if not cik:
            print(f"Error: Could not find CIK for symbol: {symbol_or_cik}")
            return None

    url = f"{DATA_SEC_BASE_URL}/api/xbrl/companyconcept/CIK{cik}/{taxonomy}/{tag}.json"
    try:
        response_bytes = _fetch_sec_bytes(url, headers)
        return json.loads(response_bytes)
    except (requests.exceptions.RequestException, ValueError) as e:
        print(f"Error fetching concept '{tag}' for CIK {cik}: {e}")
        return None


def _get_frames_data_request(
    taxonomy, tag, unit, year, headers, quarter=None, instantaneous=False
):
    """
    Fetches aggregated XBRL data across reporting entities for a specific concept
    and calendrical period. This API aggregates one fact for each reporting entity
    that is last filed that most closely fits the calendrical period requested.

    Args:
        taxonomy (str): The XBRL taxonomy (e.g., "us-gaap").
        tag (str): The XBRL tag/concept (e.g., "Assets").
        unit (str): The unit of measure (e.g., "USD", "shares").
        year (int): The calendar year (e.g., 2023).
        headers (dict): The HTTP headers to use for the request.
        quarter (int, optional): The quarter (1, 2, 3, or 4). If None, fetches annual data.
        instantaneous (bool, optional): True for instantaneous data (e.g., balance sheet items),
                                        False for duration data (e.g., income statement items).
                                        Defaults to False.

    Returns:
        dict: A dictionary containing the aggregated frame data in JSON format,
              or None if the data cannot be retrieved.
    """
    period = f"CY{year}"
    if quarter:
        period += f"Q{quarter}"
    if instantaneous:
        period += "I"  # Suffix 'I' for instantaneous periods

    url = f"{DATA_SEC_BASE_URL}/api/xbrl/frames/{taxonomy}/{tag}/{unit}/{period}.json"
    try:
        response_bytes = _fetch_sec_bytes(url, headers)
        return json.loads(response_bytes)
    except (requests.exceptions.RequestException, ValueError) as e:
        print(f"Error fetching frames data for {tag} in {period}: {e}")
        return None


def _get_financial_statement_data(
    symbol_or_cik,
    statement_type,
    limit,
    report_type,
    headers,
    get_cik_func,
    get_company_facts_func,
    fetch_bytes=None,
):
    """
    Fetches and formats basic financial statement data for a given symbol.
    This function aims to provide a simplified, JSON structure for
    common financial statements.

    KNOWN LIMITATION - dimensional/segment-only facts (e.g. Berkshire
    Hathaway): `get_company_facts_func` returns SEC's companyfacts JSON API
    response, which only exposes the default, non-dimensioned context for
    each concept/period. Some filers report certain concepts ONLY as
    dimensioned facts (e.g. broken out per business segment via
    `StatementBusinessSegmentsAxis`), with no consolidated, non-dimensioned
    total anywhere in their XBRL - confirmed for Berkshire Hathaway (CIK
    0001067983): `PropertyPlantAndEquipmentNet` and "Short-term investments
    in U.S. Treasury Bills" both 404 on the companyconcept API entirely,
    with the real consolidated figures ($216.6B PP&E, $321.4B Treasury
    bills as of FY2025) only recoverable by summing the "Insurance and
    Other" + "Railroad, Utilities and Energy" segment members from the
    filing's rendered R-report HTML (or the raw XBRL instance document's
    `<xbrli:context>` dimensions) - neither of which this function reads.
    Also confirmed for Berkshire: no current/non-current balance-sheet
    split exists in its XBRL at all (unclassified, insurance-industry-style
    presentation) - `totalCurrentLiabilities`/`totalCurrentAssets` coming
    back as 0 for such a filer means "not applicable", not "missing tag".
    Fixing this generally would require a genuinely different extraction
    path (dimensional-context parsing), not another TAG_MAPPINGS entry -
    out of scope for now; documented here so it isn't re-derived from
    scratch next time a heavily-segmented conglomerate surfaces this.
    Exception: missing EPS is read per share class from the row's own
    filing instance (see share_class_eps.py).

    Args:
        symbol (str): The stock ticker symbol (e.g., "AAPL").
        statement_type (str): Type of statement ("income_statement",
                                        "balance_sheet", "cash_flow").
        limit (int): Number of most recent report periods to retrieve.
        report_type (str): The type of report to filter by.
                           Can be "10-K", "10-Q", or "ALL" (default).
        headers (dict): HTTP headers for requests.
        get_cik_func (callable): Function to get CIK.
        get_company_facts_func (callable): Function to get company facts.

    Returns:
        list: A list of dictionaries, where each dictionary represents a period's
              financial data. Returns an empty list if data cannot be retrieved or
              statement type is invalid.
    """
    # Resolve CIK using the provided function
    cik = (
        symbol_or_cik
        if (
            isinstance(symbol_or_cik, str)
            and symbol_or_cik.isdigit()
            and len(symbol_or_cik) == 10
        )
        else get_cik_func(symbol_or_cik)
    )
    if not cik:
        print(f"Error: Could not find CIK for: {symbol_or_cik}")
        return []

    def _get_financial_value(data_dict, primary_tag, alternate_tags=None, default=0):
        """
        Retrieves a financial value from a dictionary of financial data.

        This helper function attempts to find a value associated with a `primary_tag`.
        If the `primary_tag` is not found or its value is None, it will then try
        any `alternate_tags` provided, in the order they are listed.
        If no suitable tag yields a non-None value, the `default` value is returned.

        Args:
            data_dict (dict): The dictionary containing financial data, where keys are
                              XBRL tags and values are the reported financial figures.
            primary_tag (str): The preferred XBRL tag to look for.
            alternate_tags (str or list, optional): A single XBRL tag string or a list of
                                                   XBRL tag strings to try if the `primary_tag`
                                                   is not found or its value is None. Defaults to None.
            default (any, optional): The value to return if no tag provides a non-None value.
                                     Defaults to 0.

        Returns:
            any: The financial value found, or the `default` value.
        """
        tags_to_try = [primary_tag]
        if alternate_tags:
            if isinstance(alternate_tags, str):
                tags_to_try.append(alternate_tags)
            elif isinstance(alternate_tags, list):
                tags_to_try.extend(alternate_tags)

        for tag in tags_to_try:
            if tag in data_dict:
                val = data_dict.get(tag)
                if val is not None:
                    return val
        return default

    company_facts = get_company_facts_func(cik)  # Use the passed function
    if not company_facts:
        return []

    # Define common US GAAP tags for each statement type
    # This is a simplified list; real financial statements have many more tags.
    # Users can extend this list based on their needs by exploring
    # company_facts data.
    statement_tags_us_gaap = {
        "income_statement": [
            "BenefitsLossesAndExpenses",  # revenue identity, see _get_revenue_value
            "BusinessAcquisitionsProFormaRevenue",
            "BusinessCombinationProFormaInformationRevenueOfAcquireeSinceAcquisitionDateActual",
            "ContractWithCustomerAssetCumulativeCatchUpAdjustmentToRevenueChangeInMeasureOfProgress",
            "ContractWithCustomerLiabilityCumulativeCatchUpAdjustmentToRevenueChangeInMeasureOfProgress",
            "ContractWithCustomerLiabilityRevenueRecognized",
            "CostOfGoodsAndServicesSold",
            "CostOfRevenue",
            "CostsAndExpenses",  # revenue identity, see _get_revenue_value
            "DeferredRevenue",
            "DeferredRevenueAdditions",
            "DeferredRevenueCurrent",
            "DeferredRevenueNoncurrent",
            "DeferredRevenueRevenueRecognized1",
            *_DERIVATIVE_GAIN_LOSS_TAGS,  # see _get_revenue_excluding_derivatives
            "AmortizationOfIntangibleAssets",
            "Depreciation",
            "DepreciationAmortizationAndAccretionNet",
            "DepreciationAndAmortization",
            "DepreciationDepletionAndAmortization",
            "DisposalGroupIncludingDiscontinuedOperationDeferredRevenueCurrent",
            "EarningsPerShareBasic",
            "EarningsPerShareDiluted",
            "EarningsPerShareBasicAndDiluted",
            "NetIncomeLossPerOutstandingLimitedPartnershipUnitBasicNetOfTax",
            "NetIncomeLossNetOfTaxPerOutstandingLimitedPartnershipUnitDiluted",
            "NetIncomeLossPerOutstandingLimitedPartnershipAndGeneralPartnershipUnitBasicAndDiluted",
            *(
                tag
                for pair in _CONTINUING_EPS_TAGS.values()
                for tags in pair
                for tag in tags
            ),
            "FinanceLeaseInterestExpense",
            "FinancialGuaranteeInsuranceContractsAcceleratedPremiumRevenueAmount",
            "GeneralAndAdministrativeExpense",
            "GrossProfit",
            "IncomeBeforeIncomeTax",
            "IncomeBeforeTax",
            "IncomeLossFromContinuingOperationsBeforeIncomeTax",
            "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
            "IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments",
            "IncomeLossFromContinuingOperationsIncludingPortionAttributableToNoncontrollingInterest",
            "IncomeLossFromDiscontinuedOperationsNetOfTax",
            "IncomeLossFromDiscontinuedOperationsNetOfTaxAttributableToReportingEntity",
            "IncomeTaxExpenseBenefit",
            "IncreaseDecreaseInDeferredRevenue",
            "InsuranceServicesRevenue",
            "InterestExpense",
            "InterestExpenseNonoperating",
            "InterestAndDebtExpense",
            "InterestExpenseDebt",
            "InterestIncome",
            "InterestIncomeOther",
            "InterestIncomeExpenseNet",
            "InterestRevenueExpenseNet",
            "MarketDataRevenue",
            "NetIncomeLoss",
            "NetIncomeLossAttributableToNoncontrollingInterest",
            "NetIncomeLossAvailableToCommonStockholdersBasic",
            "NetIncomeLossFromContinuingOperationsAvailableToCommonShareholdersBasic",
            "NetIncomeLossFromDiscontinuedOperationsNetOfTax",
            "NonoperatingIncomeExpense",
            "NonoperatingIncomeLoss",
            "OperatingExpenses",
            "OperatingIncomeLoss",
            "OtherCostOfOperatingRevenue",
            "OtherNonoperatingIncomeExpense",
            "OtherOperatingExpenses",
            "ProfitLossBeforeTax",
            "RelatedPartyTransactionOtherRevenuesFromTransactionsWithRelatedParty",
            "ResearchAndDevelopmentExpense",
            "RevenueFromCollaborativeArrangementExcludingRevenueFromContractWithCustomer",
            "RevenueFromContractWithCustomerExcludingAssessedTax",
            "RevenueFromContractWithCustomerIncludingAssessedTax",
            "RevenueFromRelatedParties",
            "RevenueNotFromContractWithCustomer",
            "RevenueRemainingPerformanceObligation",
            "RevenueRemainingPerformanceObligationPercentage",
            "Revenues",
            "RevenuesExcludingInterestAndDividends",  # e.g. BlackRock's
            # pre-ASC-606 (pre-2018) revenue tag - none of the ASC 606
            # contract-revenue tags have a genuine same-year filing for
            # BLK's FY2014-2017 (only later, restated/reclassified
            # comparative figures under a different value), so this is
            # needed to reach the real, originally-filed figures for
            # those years at all.
            "RoyaltyIncomeNonoperating",
            "SalesRevenueGoodsNet",
            "SalesRevenueNet",
            "SalesRevenueServicesNet",
            "SellingAndMarketingExpense",
            "SellingGeneralAndAdministrativeExpense",
            "WeightedAverageNumberOfDilutedSharesOutstanding",
            "WeightedAverageNumberOfSharesOutstandingBasic",
        ],
        "balance_sheet": [
            "CommonStockSharesOutstanding",  # Added for shares outstanding
            "WeightedAverageNumberOfDilutedSharesOutstanding",  # Added as a fallback
            "AccountsPayableCurrent",
            "AccountsReceivableNetCurrent",
            "AccountsReceivableTradeCurrent",
            "AccountsReceivableNet",  # Alternative tag used by LEN
            "AccumulatedDepreciationDepletionAndAmortizationPropertyPlantAndEquipment",
            "AccumulatedDepreciationDepletionAndAmortizationPropertyPlantAndEquipmentPeriodIncreaseDecrease",
            "AccumulatedDepreciationDepletionAndAmortizationSaleOfPropertyPlantAndEquipment1",
            "AccumulatedOtherComprehensiveIncomeLossNetOfTax",
            "AdditionalPaidInCapital",
            "AccruedLiabilitiesCurrent",
            "Assets",
            "AssetsCurrent",
            "SeparateAccountAssets",  # asset managers/insurers - client
            # assets consolidated onto the balance sheet under GAAP, not
            # corporate operating capital.
            "AssetsNoncurrent",
            "CapitalLeaseObligationsCurrent",
            "CapitalLeaseObligationsNoncurrent",
            "CashAndCashEquivalents",
            "CashAndCashEquivalentsAtCarryingValue",
            "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents",  # Alternative tag used by LEN in recent years
            "CommercialPaper",
            "CommonStock",
            "CommonStockValue",
            "CommonStocksIncludingAdditionalPaidInCapital",
            "ContractWithCustomerLiabilityCurrent",
            "ContractWithCustomerLiabilityNoncurrent",
            "Debt",
            "DebtCurrent",
            "DebtAndCapitalLeaseObligations",
            "DeferredRevenueCurrent",
            "DeferredRevenueNoncurrent",
            "DeferredTaxAssetsNet",
            "DeferredTaxAssetsPropertyPlantAndEquipment",
            "DeferredTaxLiabilitiesNoncurrent",
            "DeferredIncomeTaxLiabilitiesNet",
            "DeferredTaxLiabilitiesPropertyPlantAndEquipment",
            "Depreciation",
            "DepreciationAndAmortization",
            "FinanceLeaseRightOfUseAsset",
            "Goodwill",
            "IncomeTaxesPayable",
            "IncreaseDecreaseInDeferredRevenue",
            "IncreaseDecreaseInAccountsPayableAndAccruedLiabilities",  # Alternative tag used by LEN in recent years
            "IntangibleAssets",
            "IntangibleAssetsNetExcludingGoodwill",
            "FiniteLivedIntangibleAssetsNet",
            "IntangibleAssetsNetIncludingGoodwill",  # LRCX 10-Qs: one combined line
            # FISV from its Q2 2026 10-Q: intangibles incl. software for sale
            "IntangibleAssetFiniteLivedAndCapitalizedCostSoftwareToBeSoldLeasedOrMarketedAfterAccumulatedAmortization",
            "IndefiniteLivedIntangibleAssetsExcludingGoodwill",
            "IndefiniteLivedFranchiseRights",
            "OtherIntangibleAssetsNet",
            "Inventory",
            "InventoryNet",
            "InventoryOperativeBuilders",  # Alternative tag used by LEN
            "InventoryAdjustments",  # Alternative tag used by LEN in recent years
            "AccountsAndNotesReceivableNet",  # Alternative tag used by LEN in recent years
            "Liabilities",
            "LiabilitiesAndStockholdersEquity",
            "LiabilitiesCurrent",
            "LiabilitiesNoncurrent",
            "LongTermDebt",  # Alternative tag used by LEN
            "LongTermDebtAndCapitalLeaseObligations",
            "LongTermDebtAndCapitalLeaseObligationsCurrent",
            "LongTermDebtCurrent",
            "LongTermDebtCurrentMaturities",
            "LongTermDebtCurrentMaturitiesAndOtherShortTermDebt",
            "LongTermDebtNoncurrent",
            "LongTermInvestments",
            "MarketableSecuritiesCurrent",
            "MarketableSecuritiesNoncurrent",
            "AvailableForSaleSecuritiesCurrent",
            "AvailableForSaleSecuritiesDebtSecuritiesCurrent",  # ASU 2016-01 tag (ANET)
            "AvailableForSaleSecuritiesDebtSecuritiesNoncurrent",
            "DebtSecuritiesAvailableForSaleExcludingAccruedInterestNoncurrent",
            "DebtSecuritiesAvailableForSaleExcludingAccruedInterestCurrent",
            "MinorityInterest",
            "NoncontrollingInterest",
            "NotesPayableCurrent",
            "OperatingLeaseLiabilityCurrent",
            "OperatingLeaseLiabilityNoncurrent",
            "OtherAccountsPayableCurrent",
            "OtherAssetsCurrent",
            "OtherAssetsNoncurrent",
            "OtherLiabilitiesNoncurrent",
            "PaymentsToAcquirePropertyPlantAndEquipment",
            "PreferredStockValue",
            "PrepaidExpenseCurrent",
            "ProceedsFromSaleOfPropertyPlantAndEquipment",
            "PropertyPlantAndEquipmentAndFinanceLeaseRightOfUseAssetAfterAccumulatedDepreciationAndAmortization",
            "PropertyPlantAndEquipmentAndFinanceLeaseRightOfUseAssetAccumulatedDepreciationAndAmortization",
            "PropertyPlantAndEquipmentAndFinanceLeaseRightOfUseAssetBeforeAccumulatedDepreciationAndAmortization",
            "PropertyPlantAndEquipmentDisposals",
            "PropertyPlantAndEquipmentGross",
            "PropertyPlantAndEquipmentNet",
            "RedeemablePreferredStockCarryingAmount",
            "RedeemableNoncontrollingInterestEquityCarryingAmount",
            "RetainedEarnings",
            "RetainedEarningsAccumulatedDeficit",
            "ShortTermBorrowings",
            "ShortTermInvestments",
            "StockholdersEquity",
            "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
            "TotalAssets",
            "TotalDebt",
            "TotalLiabilities",
            "TreasuryStockValue",
        ],
        "cash_flow": [
            "Cash",
            "CashAndCashEquivalentsAtBeginningOfPeriod",
            "CashAndCashEquivalentsAtCarryingValue",
            "CashAndCashEquivalentsPeriodIncreaseDecrease",
            "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalentsAtBeginningOfPeriod",
            "DeferredIncomeTaxExpenseBenefit",
            "AmortizationOfIntangibleAssets",
            "Depreciation",
            "DepreciationAmortizationAndAccretionNet",
            "DepreciationAndAmortization",
            "DepreciationDepletionAndAmortization",
            "EffectOfExchangeRateOnCashAndCashEquivalents",
            "IncreaseDecreaseInAccountsPayableCurrent",
            "IncreaseDecreaseInAccountsReceivableNetCurrent",
            "IncreaseDecreaseInDeferredIncomeTaxes",
            "IncreaseDecreaseInInventoriesNet",
            "IncreaseDecreaseInOtherOperatingAssetsLiabilitiesNet",
            "IncomeTaxesPaidNet",
            "InterestPaidNet",
            "NetCashProvidedByUsedInFinancingActivities",
            "NetCashProvidedByUsedInFinancingActivitiesContinuingOperations",
            "NetCashProvidedByUsedInInvestingActivities",
            "NetCashProvidedByUsedInInvestingActivitiesContinuingOperations",
            "NetCashProvidedByUsedInOperatingActivities",
            "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations",
            "NetIncomeLoss",
            "NetOperatingCashFlow",
            "OperatingCashFlow",
            "OtherFinancingActivitiesCashFlows",
            "OtherInvestingActivitiesCashFlows",
            "OtherNoncashIncomeExpense",
            "PaymentsForPurchasesOfInvestments",
            "PaymentsForRepurchaseOfCommonStock",
            "PaymentsForRepurchaseOfEquity",
            # Equity-statement treasury purchases: FISV tags its cash-flow
            # buyback line with a custom tag from 2019 (absent in companyfacts).
            "TreasuryStockValueAcquiredCostMethod",
            "StockRepurchasedDuringPeriodValue",  # MS: retired, not treasury
            "PaymentsForRepurchaseOfPreferredStock",
            "PaymentsOfDividends",
            "PaymentsOfOrdinaryDividends",
            "PaymentsOfDividendsCommonStock",
            "PaymentsOfDividendsPreferredStock",
            "PaymentsToAcquireBusinessesNetOfCashAcquired",
            "PaymentsToAcquireIntangibleAssets",
            "PaymentsToAcquirePropertyPlantAndEquipment",
            "PaymentsToAcquireProductiveAssets",
            "PaymentsToAcquireOtherProductiveAssets",
            "CapitalizedComputerSoftwareAdditions",  # e.g. Lyft's only
            # capex-equivalent tag - must be in this extraction allow-list
            # too, or TAG_MAPPINGS["capex"] never sees it since it's never
            # pulled from company_facts into `data` at all.
            "ProceedsFromIssuanceOfCommonStock",
            "ProceedsFromIssuanceOfLongTermDebt",
            "ProceedsFromIssuanceOfPreferredStock",
            "ProceedsFromSaleAndMaturityOfMarketableSecurities",
            "ProceedsFromShortTermDebt",
            "RepaymentsOfLongTermDebt",
            "RepaymentsOfShortTermDebt",
            "ShareBasedCompensation",
        ],
    }

    # Define IFRS tags for each statement type (for foreign filers using IFRS)
    # IFRS uses different taxonomy (ifrs-full) with different tag names
    statement_tags_ifrs = {
        "income_statement": [
            # Revenue tags
            "Revenue",
            "RevenueFromContractsWithCustomers",
            "RevenueFromSaleOfGoods",
            "RevenueFromRenderingOfServices",
            "RevenueFromInterest",
            "RevenueFromDividends",
            "RevenueFromRoyalties",
            "OtherRevenue",
            # Cost of sales / Cost of revenue
            "CostOfSales",
            "CostOfMerchandiseSold",
            # Gross profit
            "GrossProfit",
            # Operating expenses
            "SellingExpense",
            "AdministrativeExpense",
            "SellingGeneralAndAdministrativeExpense",
            "ResearchAndDevelopmentExpense",
            "OtherExpenseByFunction",
            "DistributionCosts",
            # Depreciation and amortization
            "DepreciationAndAmortisationExpense",
            "DepreciationExpense",
            "AmortisationExpense",
            "AdjustmentsForDepreciationExpense",
            "AdjustmentsForAmortisationExpense",
            # Operating profit/income
            "ProfitLossFromOperatingActivities",
            "OperatingProfitLoss",
            # Finance income/costs
            "FinanceIncome",
            "FinanceCosts",
            "AdjustmentsForFinanceIncome",
            "AdjustmentsForFinanceCosts",
            "InterestExpense",
            "InterestIncome",
            "NetFinanceIncome",
            # Pre-tax income
            "ProfitLossBeforeTax",
            # Tax
            "IncomeTaxExpenseContinuingOperations",
            "CurrentTaxExpenseIncome",
            "DeferredTaxExpenseIncome",
            "AdjustmentsForIncomeTaxExpense",
            # Net income
            "ProfitLoss",
            "ProfitLossAttributableToOwnersOfParent",
            "ProfitLossAttributableToNoncontrollingInterests",
            "ComprehensiveIncome",
            "OtherComprehensiveIncome",
            # EPS
            "BasicEarningsLossPerShare",
            "DilutedEarningsLossPerShare",
            "EarningsPerShare",
            # Share counts
            "WeightedAverageShares",
            "AdjustedWeightedAverageShares",
            "IssuedCapital",
            "NumberOfSharesIssued",
        ],
        "balance_sheet": [
            # Assets
            "Assets",
            "CurrentAssets",
            "NoncurrentAssets",
            # Cash
            "CashAndCashEquivalents",
            "Cash",
            "CashEquivalents",
            # Receivables
            "TradeAndOtherCurrentReceivables",
            "TradeAndOtherReceivables",
            "CurrentTradeReceivables",
            "NoncurrentReceivables",
            # Inventory
            "Inventories",
            "CurrentInventoriesHeldForSale",
            # Property, plant and equipment
            "PropertyPlantAndEquipment",
            "PropertyPlantAndEquipmentNet",
            "RightofuseAssets",
            # Intangibles
            "IntangibleAssetsOtherThanGoodwill",
            "Goodwill",
            "GoodwillAndIntangibleAssets",
            # Investments
            "OtherFinancialAssets",
            "CurrentFinancialAssets",
            "NoncurrentFinancialAssets",
            "InvestmentsInSubsidiariesJointVenturesAndAssociates",
            # Other assets
            "OtherCurrentAssets",
            "OtherNoncurrentAssets",
            "DeferredTaxAssets",
            # Liabilities
            "Liabilities",
            "CurrentLiabilities",
            "NoncurrentLiabilities",
            # Payables
            "TradeAndOtherCurrentPayables",
            "TradeAndOtherPayables",
            "CurrentTradePayables",
            # Debt
            "BorrowingsAndDebtInstruments",
            "CurrentBorrowings",
            "NoncurrentBorrowings",
            "LongtermBorrowings",
            "ShorttermBorrowings",
            # Lease liabilities
            "LeaseLiabilities",
            "CurrentLeaseLiabilities",
            "NoncurrentLeaseLiabilities",
            # Provisions
            "Provisions",
            "CurrentProvisions",
            "NoncurrentProvisions",
            "OtherProvisions",
            # Deferred revenue
            "ContractLiabilities",
            "DeferredIncome",
            "DeferredIncomeClassifiedAsCurrent",
            "DeferredIncomeClassifiedAsNoncurrent",
            # Tax liabilities
            "CurrentTaxLiabilities",
            "DeferredTaxLiabilities",
            # Other liabilities
            "OtherCurrentLiabilities",
            "OtherNoncurrentLiabilities",
            # Equity
            "Equity",
            "EquityAttributableToOwnersOfParent",
            "IssuedCapital",
            "SharePremium",
            "AdditionalPaidinCapital",
            "RetainedEarnings",
            "TreasuryShares",
            "AccumulatedOtherComprehensiveIncome",
            "NoncontrollingInterests",
            # Shares outstanding
            "NumberOfSharesOutstanding",
            "NumberOfSharesIssued",
        ],
        "cash_flow": [
            # Operating activities
            "CashFlowsFromUsedInOperatingActivities",
            "CashFlowsFromUsedInOperations",
            "ProfitLoss",
            # Adjustments
            "AdjustmentsForDepreciationExpense",
            "AdjustmentsForAmortisationExpense",
            "AdjustmentsForFinanceCosts",
            "AdjustmentsForFinanceIncome",
            "AdjustmentsForIncomeTaxExpense",
            "AdjustmentsForSharebasedPayments",
            "AdjustmentsForDecreaseIncreaseInTradeAndOtherReceivables",
            "AdjustmentsForIncreaseDecreaseInTradeAndOtherPayables",
            "AdjustmentsForIncreaseDecreaseInDeferredIncome",
            # Investing activities
            "CashFlowsFromUsedInInvestingActivities",
            "PurchaseOfPropertyPlantAndEquipment",
            "ProceedsFromSalesOfPropertyPlantAndEquipment",
            "PurchaseOfIntangibleAssets",
            "AcquisitionOfSubsidiaries",
            "ProceedsFromDisposalOfSubsidiaries",
            # Financing activities
            "CashFlowsFromUsedInFinancingActivities",
            "ProceedsFromIssuingShares",
            "PaymentsToAcquireOrRedeemEntitysShares",
            "ProceedsFromBorrowings",
            "RepaymentsOfBorrowings",
            "PaymentsOfLeaseLiabilities",
            "DividendsPaid",
            "InterestPaid",
            # Net change
            "IncreaseDecreaseInCashAndCashEquivalents",
            "EffectOfExchangeRateChangesOnCashAndCashEquivalents",
            "CashAndCashEquivalentsAtEndOfPeriod",
            "CashAndCashEquivalentsAtBeginningOfPeriod",
        ],
    }

    if statement_type not in statement_tags_us_gaap:
        print(
            f"Error: Invalid financial statement type: {statement_type}. Choose from: {', '.join(statement_tags_us_gaap.keys())}"
        )
        return []

    # Step 1: Detect which taxonomy is available (US GAAP or IFRS)
    facts_section = company_facts.get("facts", {})
    us_gaap_facts = facts_section.get("us-gaap", {})
    ifrs_facts = facts_section.get("ifrs-full", {})

    # Determine which taxonomy to use based on data availability
    using_ifrs = False
    taxonomy_facts = us_gaap_facts
    required_tags = statement_tags_us_gaap[statement_type]

    if not us_gaap_facts and ifrs_facts:
        # Company uses IFRS (e.g., foreign private issuers like Spotify)
        using_ifrs = True
        taxonomy_facts = ifrs_facts
        required_tags = statement_tags_ifrs[statement_type]
        logger.info(
            f"[DEBUG] Using IFRS taxonomy for {symbol_or_cik} (no US GAAP data available)"
        )
    elif us_gaap_facts and ifrs_facts:
        # Both taxonomies present - prefer US GAAP but log the situation
        logger.info(
            f"[DEBUG] Both US GAAP and IFRS taxonomies present for {symbol_or_cik}, using US GAAP"
        )
    elif not us_gaap_facts and not ifrs_facts:
        logger.warning(
            f"[DEBUG] No US GAAP or IFRS facts available for {symbol_or_cik}"
        )
        return []

    # Step 2: Collect data for each unique report instance (filing).
    # Key: (form_group, end_date, filed_at)
    # Value: Dictionary holding report details and its financial data.
    report_instances_data = {}

    # Define EPS and share count tags for special handling
    eps_tags = set(_EPS_TAGS)
    share_count_tags = {
        "WeightedAverageShsOut",
        "WeightedAverageShsOutDil",
        "WeightedAverageNumberOfSharesOutstandingBasic",
        "WeightedAverageNumberOfDilutedSharesOutstanding",
        "CommonStockSharesOutstanding",
    }
    # Year-over-year stable tags, safe for the mis-dated annual fact check.
    stable_flow_tags = set(TAG_MAPPINGS["revenue"]) | set(TAG_MAPPINGS["costOfRevenue"])
    # 10-K report instance key -> tags it disclosed only for a sub-annual span.
    short_span_tags_by_report = {}
    # 10-K report instance key -> {tag: [(start, end, value)] quarter facts of
    # that filing} for tags with no annual fact, and -> starts of its annual facts.
    quarter_facts_by_report = {}
    annual_starts_by_report = {}
    # 10-Q report instance key -> {tag: discrete value on its filing's basis}.
    same_filing_data_by_report = {}

    for tag in required_tags:
        concept_data = taxonomy_facts.get(tag, {})
        for unit_type, facts_list in concept_data.get("units", {}).items():
            # Group facts by (form_type, filed_at, end_date, start_date)
            values_by_key = {}
            annual_values_by_end = {}
            # 10-K filedAt -> [(start, end, value)] of its quarter-length facts.
            quarters_by_filing = {}
            # 10-Q report key -> [(start, span, value)]; start -> {end: (filed, value)}.
            ten_q_facts_by_key = {}
            ten_q_ytd_by_start = {}
            # start -> {end: [(filed, value)]}: every filing's YTD figure.
            ten_q_ytd_history = {}
            for fact in facts_list:
                fiscal_year = fact.get("fy")
                fiscal_period = fact.get("fp")
                form_type = fact.get("form")
                filed_at = fact.get("filed")
                value = fact.get("val")
                end_date = fact.get("end")
                start_date = fact.get("start")

                if not (
                    form_type
                    and filed_at
                    and end_date
                    and fiscal_year is not None
                    and fiscal_period
                    and value is not None
                ):
                    continue
                if end_date > filed_at:
                    # Projection, not an actual (IBKR's 2017 10-K tags
                    # amortization expected for 2019).
                    continue

                # Determine form group - handle both US domestic (10-K/10-Q) and
                # foreign private issuer forms (20-F/6-K)
                form_group = None
                form_upper = form_type.upper()
                if form_upper.startswith("10-K"):
                    form_group = "10-K"
                elif form_upper.startswith("10-Q"):
                    form_group = "10-Q"
                elif form_upper.startswith("20-F"):
                    # 20-F is the annual report for foreign private issuers (equivalent to 10-K)
                    form_group = "10-K"
                elif form_upper.startswith("6-K"):
                    # 6-K is the periodic report for foreign private issuers (equivalent to 10-Q)
                    form_group = "10-Q"
                else:
                    continue  # Only process 10-K, 10-Q, 20-F, and 6-K related forms

                report_instance_key = (form_group, end_date, filed_at)
                if report_instance_key not in report_instances_data:
                    report_instances_data[report_instance_key] = {
                        "symbol": (
                            symbol_or_cik.upper()
                            if isinstance(symbol_or_cik, str)
                            and not symbol_or_cik.isdigit()
                            else "N/A_CIK_USED"
                        ),
                        "fiscalYear": fiscal_year,
                        "fiscalPeriod": fiscal_period,
                        "formType": form_type,
                        "formGroup": form_group,
                        "filedAt": filed_at,
                        "endDate": end_date,
                        "startDate": start_date,
                        "accessionNumber": fact.get("accn"),
                        "data": {},
                    }
                elif start_date and (
                    not report_instances_data[report_instance_key]["startDate"]
                    or start_date
                    < report_instances_data[report_instance_key]["startDate"]
                ):
                    # Widen startDate to the earliest (longest-span) start
                    # seen for this report instance. A single filing can
                    # disclose multiple facts that coincidentally share the
                    # same (form_group, endDate, filedAt) - e.g. AXP's own
                    # 10-K disclosing both a full-year NetIncomeLoss
                    # (start=2014-01-01) and a Q4-only quarterly-footnote
                    # NetIncomeLoss (start=2014-10-01) sharing the same
                    # 2014-12-31 end date and filing date. Without this,
                    # startDate locks to whichever fact's tag happened to
                    # be processed first (dict/list iteration order over
                    # SEC's raw JSON, not chronological) - confirmed for
                    # AXP, CDNS, KMX, STZ, AZZ: locking to the shorter
                    # Q4-only span made genuinely annual reports look like
                    # ~90-day quarterly leaks to Step 3.1's duration
                    # filter below, and they were wrongly dropped entirely
                    # (AXP alone lost 7 consecutive years, 2014-2020).
                    report_instances_data[report_instance_key]["startDate"] = start_date
                # Collect all values for this tag/period/form
                span_days = _fact_span_days(start_date, end_date)
                values_by_key.setdefault(report_instance_key, []).append(
                    (span_days, value)
                )
                if form_group == "10-Q" and span_days > 0:
                    ten_q_facts_by_key.setdefault(report_instance_key, []).append(
                        (start_date, span_days, value)
                    )
                    # As first reported, matching the as-reported 10-Q rows.
                    by_end = ten_q_ytd_by_start.setdefault(start_date, {})
                    if end_date not in by_end or filed_at < by_end[end_date][0]:
                        by_end[end_date] = (filed_at, value)
                    ten_q_ytd_history.setdefault(start_date, {}).setdefault(
                        end_date, []
                    ).append((filed_at, value))
                if form_group == "10-K" and span_days >= _MIN_ANNUAL_SPAN_DAYS:
                    annual_values_by_end[end_date] = value
                    annual_starts_by_report.setdefault(report_instance_key, set()).add(
                        start_date
                    )
                elif (
                    form_group == "10-K"
                    and _MIN_QUARTER_SPAN_DAYS <= span_days <= _MAX_QUARTER_SPAN_DAYS
                ):
                    quarters_by_filing.setdefault(filed_at, []).append(
                        (start_date, end_date, value)
                    )

            # After collecting all values for this tag/unit, select the best one
            for report_instance_key, values in values_by_key.items():
                if report_instance_key[0] == "10-K":
                    # COO's FY2019 10-K tags pre-tax income only for Q4.
                    prior = (
                        _prior_year_value(annual_values_by_end, report_instance_key[1])
                        if tag in stable_flow_tags
                        else None
                    )
                    values = _annual_fact_values(values, prior)
                    if not values:
                        short_span_tags_by_report.setdefault(
                            report_instance_key, set()
                        ).add(tag)
                        quarters = quarters_by_filing.get(report_instance_key[2])
                        # Per-share and share counts don't add up across quarters.
                        if (
                            quarters
                            and tag not in eps_tags
                            and tag not in share_count_tags
                        ):
                            quarter_facts_by_report.setdefault(report_instance_key, {})[
                                tag
                            ] = quarters
                        continue
                data_dict = report_instances_data[report_instance_key]["data"]
                ten_q_facts = ten_q_facts_by_key.get(report_instance_key)
                # 6-K interim reports are often semiannual: keep the full span.
                if ten_q_facts and not report_instances_data[report_instance_key][
                    "formType"
                ].upper().startswith("6-K"):
                    quarter_value = _ten_q_value(
                        ten_q_facts,
                        ten_q_ytd_by_start,
                        report_instance_key[1],
                        tag in eps_tags,
                        tag in share_count_tags,
                    )
                    if quarter_value is not _NO_QUARTER_VALUE:
                        data_dict[tag] = quarter_value
                    # A prior-year comparative differenced against the same
                    # basis (COIN recast 2025 cash flows in its 2026 10-Qs).
                    same_filing_value = _ten_q_value(
                        ten_q_facts,
                        _ytd_as_filed_by(ten_q_ytd_history, report_instance_key[2]),
                        report_instance_key[1],
                        tag in eps_tags,
                        tag in share_count_tags,
                    )
                    if same_filing_value is not _NO_QUARTER_VALUE:
                        same_filing_data_by_report.setdefault(report_instance_key, {})[
                            tag
                        ] = same_filing_value
                    continue
                if tag in eps_tags:
                    # EPS: pick the highest value
                    data_dict[tag] = max(v for _, v in values)
                elif tag in share_count_tags:
                    # Share count: pick the lowest value
                    data_dict[tag] = min(v for _, v in values)
                else:
                    # Other tags: pick the value of the longest-span fact
                    # (first seen wins ties, incl. all-instant facts). Keeps
                    # a full-year figure from losing to a Q4-only footnote
                    # fact that shares the same (form, endDate, filedAt).
                    data_dict[tag] = max(values, key=lambda sv: sv[0])[1]

    # Step 2: Supplement the earliest filing for each period when needed.
    canonical_reports = {}

    # Group reports by (form_group, end_date) and sort by filedAt (earliest first)
    reports_by_period = {}
    for report_obj in report_instances_data.values():
        key = (report_obj["formGroup"], report_obj["endDate"])
        if key not in reports_by_period:
            reports_by_period[key] = []
        reports_by_period[key].append(report_obj)

    # Sort each group by filedAt (earliest first)
    for key in reports_by_period:
        reports_by_period[key].sort(key=lambda r: r["filedAt"])  # ascending

    # Select appropriate key items based on statement type and taxonomy using module-level constant
    taxonomy_key = "ifrs" if using_ifrs else "us_gaap"
    key_items_to_check = KEY_ITEMS.get(statement_type, {}).get(taxonomy_key, [])
    period_tags = _PERIOD_DEFINING_TAGS.get(statement_type, frozenset())

    for key, reports in reports_by_period.items():
        if not reports:
            continue

        # Start with the earliest report (as-reported, pre-split)
        selected_report = reports[0]

        # Check if the earliest report has sufficient data
        data = selected_report.get("data", {})
        has_sufficient_data = _count_nonzero_key_items(data, key_items_to_check) >= 2

        # If the earliest report has insufficient data, supplement it from a
        # later report covering the same endDate - but keep the earliest
        # report's OWN fiscalYear/fiscalPeriod/filedAt/formType metadata,
        # only merging in the later report's `data`. Confirmed for LEN's
        # FY2022 10-K: it disclosed consolidated Revenues only via a
        # segment-dimensioned fact (invisible here - see this function's
        # docstring), so this period's own report_instance had only
        # NetIncomeLoss and needed the FY2023 10-K's prior-year comparative
        # for Revenues. That comparative fact carries the FY2023 filing's OWN
        # fy label ("2023"). Previously this loop replaced the WHOLE report
        # object with the later one, so the recovered period displayed as
        # "2023" (colliding with the real FY2023 report) instead of "2022" -
        # merging data-only preserves the correct fiscal year label.
        if not has_sufficient_data and len(reports) > 1:
            later_reports = reports[1:]
            donor = next(
                (
                    candidate
                    for candidate in later_reports
                    if _count_nonzero_key_items(
                        candidate.get("data", {}), key_items_to_check
                    )
                    >= 2
                ),
                None,
            )
            merged_data = data
            source = None
            if donor is not None:
                # The earliest report's own (possibly sparse) values win
                # over the donor's for any tag both report.
                merged_data = {**donor.get("data", {}), **data}
                source = donor["filedAt"]
            elif any(data.get(t) for t in period_tags):
                # No later report has sufficient data either: a duration
                # report that is already a real period takes the groups it
                # lacks from all of them (TJX FY2010 interest expense is only
                # in later 10-Ks, each with one key item). Footnote-only
                # reports aren't topped up into periods (WAT 2017 cash flow),
                # nor balance sheets.
                merged_data, source = _merge_missing_groups(
                    data, later_reports, eps_tags | share_count_tags
                )
            if merged_data != data:
                merged_report = dict(reports[0])
                merged_report["data"] = merged_data
                # Provenance: part of this report's data was borrowed
                # from a later filing's comparative disclosure.
                merged_report["dataSupplementedFrom"] = source
                selected_report = merged_report

        if key[0] == "10-K":
            original_key = (key[0], key[1], reports[0]["filedAt"])
            if len(reports) > 1:
                selected_report = _fill_short_span_groups(
                    selected_report,
                    reports[1:],
                    short_span_tags_by_report.get(original_key, set()),
                )
            selected_report = _fill_from_quarter_sums(
                selected_report,
                quarter_facts_by_report.get(original_key, {}),
                annual_starts_by_report.get(original_key, set()),
            )

        canonical_reports[key] = selected_report

    all_canonical_reports_list = list(canonical_reports.values())

    # Step 3: Separate into 10-K and 10-Q lists
    ten_k_reports = [r for r in all_canonical_reports_list if r["formGroup"] == "10-K"]
    ten_q_reports = [r for r in all_canonical_reports_list if r["formGroup"] == "10-Q"]

    # Step 3.1: Drop 10-K-tagged "reports" that aren't actually annual-length
    # periods. Confirmed for GIS: 10-Ks routinely embed a "Quarterly
    # Financial Data (unaudited)" footnote disclosing individual quarters as
    # prior-year comparatives, and those facts are tagged form="10-K" (the
    # enclosing filing's form) even though they cover ~90 days, not a full
    # year - e.g. RevenueFromContractWithCustomerExcludingAssessedTax for
    # 2025-05-26/2025-08-24 ($4.52B, GIS's Q1 FY2026) shows up as its own
    # form="10-K" report_instance. Left unfiltered, these masquerade as
    # extra fiscal years. Only duration (start/end) facts are checked -
    # balance-sheet instant facts have no startDate and pass through
    # untouched. A genuine short "transition period" 10-K (fiscal year-end
    # change) is rare but real, so the floor is generous (250 days, ~8
    # months) - comfortably above a single quarter, comfortably below a
    # true stub year.
    def _is_plausible_annual_report(report):
        start = report.get("startDate")
        end = report.get("endDate")
        if not start or not end:
            return True
        start_d, end_d = _parse_iso_date(start), _parse_iso_date(end)
        if start_d is None or end_d is None:
            return True
        return (end_d - start_d).days >= _MIN_ANNUAL_SPAN_DAYS

    ten_k_reports = [r for r in ten_k_reports if _is_plausible_annual_report(r)]

    # Drop duration reports with no period-defining item: footnote-only facts
    # at a non-period date (MO 10-Qs tag full-year D&A at Dec 31) would
    # otherwise take `limit` slots from real periods.
    if period_tags:

        def _is_real_period(report):
            return _count_nonzero_key_items(report.get("data", {}), period_tags) > 0

        ten_k_reports = [r for r in ten_k_reports if _is_real_period(r)]
        ten_q_reports = [r for r in ten_q_reports if _is_real_period(r)]

    # Step 4: Sort each list by endDate (primary) and filedAt (secondary, for
    # tie-breaking), most recent first
    def sort_key_func(r):
        return (
            r.get("endDate", "0000-00-00"),
            r.get("filedAt", "0000-00-00T00:00:00Z"),
        )

    ten_k_reports.sort(key=sort_key_func, reverse=True)
    ten_q_reports.sort(key=sort_key_func, reverse=True)

    # Step 4.1: For 10-Ks, determine the fiscal year-end (most common endDate month-day)
    ten_k_end_dates = [r["endDate"] for r in ten_k_reports]
    # Extract month-day (e.g., '12-31')
    ten_k_month_days = [d[5:] for d in ten_k_end_dates if len(d) == 10]
    fiscal_year_end_md = None
    if ten_k_month_days:
        # Get the most common month-day pattern
        month_day_counts = Counter(ten_k_month_days)
        most_common = month_day_counts.most_common(1)[0]
        fiscal_year_end_md = most_common[0]
        most_common_count = most_common[1]
        total_reports = len(ten_k_month_days)

        # Check if there are recent reports with different month-day patterns
        # Sort reports by date to identify recent patterns
        ten_k_reports_sorted = sorted(
            ten_k_reports, key=lambda r: r["endDate"], reverse=True
        )

        # Look at the most recent reports (up to 5) to see if there's a pattern change
        recent_month_days = [r["endDate"][5:] for r in ten_k_reports_sorted[:5]]
        recent_counts = Counter(recent_month_days)

        # If recent reports show a different dominant pattern, use that instead
        if len(recent_counts) > 0:
            recent_most_common = recent_counts.most_common(1)[0]
            recent_pattern = recent_most_common[0]
            recent_count = recent_most_common[1]

            # If recent pattern is different and appears in at least 2 recent reports
            if recent_pattern != fiscal_year_end_md and recent_count >= 2:
                print(
                    f"[DEBUG] Detected recent fiscal year-end change: {fiscal_year_end_md} -> {recent_pattern}"
                )
                fiscal_year_end_md = recent_pattern

        # Check if the fiscal year-end pattern is consistent enough to filter by
        # If the most common pattern represents less than 30% of all reports,
        # or if there are too many different patterns, don't filter
        pattern_consistency_ratio = most_common_count / total_reports
        unique_patterns = len(month_day_counts)

        # Don't filter if:
        # 1. Most common pattern represents less than 30% of reports, OR
        # 2. There are more than 8 unique patterns (indicating inconsistency)
        if pattern_consistency_ratio < 0.3 or unique_patterns > 8:

            fiscal_year_end_md = None

    # Filter 10-Ks to only those matching fiscal year-end (if pattern is
    # consistent) - using a TOLERANT circular day-of-year distance, not an
    # exact month-day string match. An exact match breaks for two confirmed,
    # real fiscal-year-end shapes:
    #   1. "Last day of February" (KMX/STZ/AZZ): the date is "02-28" in
    #      non-leap years and "02-29" in leap years. Since "02-28" occurs
    #      3x more often, it wins as the dominant pattern, and an exact
    #      match then excludes every leap-year period (confirmed: KMX/STZ/
    #      AZZ were each missing exactly 2012/2016/2020/2024, once every 4
    #      years, matching the leap-year cycle precisely).
    #   2. 52/53-week fiscal calendars anchored to a weekday (CDNS): the
    #      nominal year-end date wobbles by a few days year to year (e.g.
    #      "12-29", "12-28", "01-03", "12-30", "01-02") - none of these
    #      exactly equal any single dominant string, so an exact match
    #      excludes most of the company's real history.
    # `_circular_day_of_year_distance` treats the ~365-day calendar as a
    # cycle (so "12-31" and "01-02" are 2 days apart, not ~363) and maps
    # both month-days onto a fixed leap year so "02-29" is a well-defined
    # 1-day neighbor of "02-28" rather than an unparseable/missing case.
    # A report admitted only via the TOLERANT (non-exact) path must also
    # carry real data - confirmed for MSFT ("2016-07-01", 1 day off from
    # the real "2016-06-30", totalAssets=$22.3B vs the real $193.7B) and
    # BRK-B ("2021-01-01", 1 day off from "2020-12-31"/"2021-12-31",
    # totalAssets=$0): both are garbage near-date instant facts (the same
    # class as AVGO's confirmed 2016-02-01/2016-01-31 zero-value phantoms)
    # that the OLD exact-month-day match coincidentally filtered out.
    # Widening the date tolerance removed that accidental filter, so it is
    # replaced by (a) the same >= 2 non-zero key-items threshold Step 2
    # uses, and (b) dropping a tolerant match that sits within the tolerance
    # window of a data-rich exact match (it is a ghost of that real period).
    # The reverse also happens: ADBE's FY2019 10-K tags ASC 606 opening
    # balances at 2018-12-01 (receivables, deferred revenue, retained
    # earnings - none of the key items), which lands exactly on the dominant
    # "12-01" while the real FY2018 sheet sits at 2018-11-30. A sparse exact
    # match therefore yields to a data-rich report inside the window.
    if fiscal_year_end_md:

        def _distance_to_year_end(report):
            return _circular_day_of_year_distance(
                report["endDate"][5:], fiscal_year_end_md
            )

        def _has_key_data(report):
            return (
                _count_nonzero_key_items(report.get("data", {}), key_items_to_check)
                >= 2
            )

        in_window = []
        for report in ten_k_reports:
            distance = _distance_to_year_end(report)
            if distance is not None and distance <= _FISCAL_YEAR_END_TOLERANCE_DAYS:
                in_window.append((report, distance))

        rich_end_dates = [
            (_parse_iso_date(r["endDate"]), d) for r, d in in_window if _has_key_data(r)
        ]

        def _near_rich_report(report, exact_only):
            end_d = _parse_iso_date(report["endDate"])
            return end_d is not None and any(
                rich is not None
                and (d == 0 or not exact_only)
                and rich != end_d
                and abs((end_d - rich).days) <= _FISCAL_YEAR_END_TOLERANCE_DAYS
                for rich, d in rich_end_dates
            )

        ten_k_reports = [
            r
            for r, distance in in_window
            if (
                distance == 0
                and (_has_key_data(r) or not _near_rich_report(r, exact_only=False))
            )
            or (
                distance != 0
                and _has_key_data(r)
                and not _near_rich_report(r, exact_only=True)
            )
        ]

    # Step 4.2: Drop 10-Q reports dated on a 10-K's period end. A 10-Q never
    # covers a fiscal year end, so these are comparatives and footnotes from
    # a later 10-Q: the prior year-end balance-sheet column (labeled with the
    # 10-Q's own fp/fy), or equity-statement/footnote facts like ACHC's and
    # BANC's net income dated Dec 31. They'd take `limit` slots, and in ALL
    # mode the later-filed 10-Q would win Step 6's dedupe over the 10-K.
    annual_end_dates = {r["endDate"] for r in ten_k_reports}
    ten_q_reports = [r for r in ten_q_reports if r["endDate"] not in annual_end_dates]

    # Step 5: Select reports based on report_type and apply limit
    selected_reports = []
    report_type_upper = report_type.upper()

    if report_type_upper == "10-K":
        selected_reports = ten_k_reports
    elif report_type_upper == "10-Q":
        selected_reports = ten_q_reports
    elif report_type_upper == "ALL":
        # Combine, sort, then limit
        combined_reports = ten_k_reports + ten_q_reports
        # Ensure overall chronological order
        combined_reports.sort(key=sort_key_func, reverse=True)
        selected_reports = combined_reports
    else:
        print(f"Warning: Invalid report_type '{report_type}'. Defaulting to 'ALL'.")
        combined_reports = ten_k_reports + ten_q_reports
        combined_reports.sort(key=sort_key_func, reverse=True)
        selected_reports = combined_reports

    # Step 6: Deduplicate by endDate (period end), patch original with amendments if present
    reports_by_end_date = defaultdict(list)
    for report in selected_reports:
        reports_by_end_date[report["endDate"]].append(report)

    deduped_reports = []
    for end_date, reports in reports_by_end_date.items():
        # Include both US domestic forms (10-K, 10-Q) and foreign private issuer forms (20-F, 6-K)
        originals = [
            r
            for r in reports
            if r.get("formType", "").upper() in ("10-K", "10-Q", "20-F", "6-K")
        ]
        amendments = [
            r
            for r in reports
            if r.get("formType", "").upper() in ("10-K/A", "10-Q/A", "20-F/A", "6-K/A")
        ]
        if originals:
            originals.sort(key=lambda r: r.get("filedAt", ""), reverse=True)
            base = originals[0].copy()
            # Patch the base with all amendments in chronological order (oldest to newest)
            if amendments:
                amendments.sort(key=lambda r: r.get("filedAt", ""))  # oldest to newest
                for amendment in amendments:
                    for k, v in amendment.get("data", {}).items():
                        if v is not None:
                            base["data"][k] = v
                    base["filingDate"] = amendment.get(
                        "filingDate", base.get("filingDate")
                    )
                    base["acceptedDate"] = amendment.get(
                        "acceptedDate", base.get("acceptedDate")
                    )
                    base["_formType_original"] = amendment.get(
                        "formType", base.get("formType")
                    )
            best = base
        elif amendments:
            amendments.sort(key=lambda r: r.get("filedAt", ""), reverse=True)
            best = amendments[0]
        else:
            continue
        # Preserve the original fiscal year from SEC data instead of deriving from end date
        # best["fiscalYear"] = best["endDate"][:4]  # This was incorrect for companies with non-calendar fiscal years
        deduped_reports.append(best)

    # Step 6.05: Correct fiscalYear labels for 10-K reports that collide -
    # multiple different endDates sharing one SEC-reported fiscalYear
    # label. Confirmed for two distinct root causes:
    #   1. FICO's own FY2020 10-K mislabels its OWN current-year fact with
    #      fy="2019" in its raw XBRL (a genuine filer-side tagging mistake,
    #      not a merge/fallback artifact) - colliding with the real,
    #      correctly-labeled FY2019 report.
    #   2. A recently-IPO'd/spun-off company's earliest 1-3 years only
    #      exist as comparative disclosures inside its first-ever 10-K, so
    #      they all inherit that filing's fy label (confirmed for AGL:
    #      three genuinely different years of revenue - 2019/2020/2021 -
    #      all labeled fiscalYear="2021"; same class as LYFT/AVGO/BRK's
    #      earliest years, documented in this function's docstring).
    # Both cases are display-label-only: the underlying `data` and
    # `endDate` are correct; only `fiscalYear` is wrong. Fix by deriving
    # each company's OWN established (endDate_year - fiscalYear) offset
    # from its non-colliding reports, then reassigning the colliding
    # reports' fiscalYear using that same offset - safer than blindly
    # assuming fiscalYear == endDate's calendar year, which breaks for a
    # company whose fiscal year-end falls early in the calendar year (e.g.
    # a retailer with a January year-end, conventionally labeled by the
    # PRIOR calendar year) - this derives the convention from the
    # company's own other, unambiguous reports instead of assuming one.
    # Runs BEFORE Step 6.1 so that step's own fiscalYear-based bucketing
    # sees already-corrected labels; Step 6.1 remains as a safety net for
    # a genuine fiscal-year-end change (two real, close-together endDates
    # legitimately sharing one fy label), which this step does not touch
    # (it only touches labels, never drops a report).
    #
    # Runs to a bounded fixed point (not just one pass): confirmed for KMX,
    # whose OWN fy-labeling convention itself shifted across eras (an
    # "offset=-1" era around 2009-2013, "offset=0" from 2014 on) - a single
    # pass corrects the 2009-2011 bucket (which collided under its original
    # mislabeled fy) to the majority offset, but that correction can newly
    # collide with an ALREADY-processed, previously-uncontested bucket
    # (2012-02-29, originally alone under fy="2011", now collides with the
    # just-corrected 2011-02-28). Confirmed for STZ: a long (~9 year)
    # consecutive streak on the old convention only resolves one year of
    # the chain per pass, needing that many iterations to fully unwind -
    # capped at 25 (a generous multiple of any real filer's history) since
    # each pass strictly reduces remaining collisions and this is pure
    # in-memory list/dict work over at most a few dozen periods.
    if report_type_upper == "10-K":

        def _end_year(report):
            end_d = _parse_iso_date(report.get("endDate"))
            return end_d.year if end_d is not None else None

        ten_k_only = [r for r in deduped_reports if r["formGroup"] == "10-K"]
        # Normalize to string up front - SEC's raw `fy` field is a JSON
        # number (parsed as a Python int), but this step's own corrections
        # write `str(...)`. Left mixed, a report corrected on one iteration
        # (now a str) and an untouched report with the same fiscal year
        # (still an int) would bucket as DIFFERENT dict keys next
        # iteration ("2011" != 2011), silently hiding a real collision -
        # confirmed for KMX, whose offset=-1-era entries only fully
        # resolved once every entry's key was compared as the same type.
        for report in ten_k_only:
            report["fiscalYear"] = str(report["fiscalYear"])

        for _iter in range(_MAX_FISCAL_LABEL_PASSES):
            by_fiscal_year_for_offset = defaultdict(list)
            for report in ten_k_only:
                by_fiscal_year_for_offset[report["fiscalYear"]].append(report)

            offsets = []  # (endDate, endDate_year - fiscalYear) per clean bucket
            colliding_buckets = []
            for fiscal_year, reports_for_year in by_fiscal_year_for_offset.items():
                distinct_end_dates = {r["endDate"] for r in reports_for_year}
                if len(distinct_end_dates) == 1:
                    end_year = _end_year(reports_for_year[0])
                    try:
                        fiscal_year_int = int(fiscal_year)
                    except (TypeError, ValueError):
                        continue
                    if end_year is not None:
                        offsets.append(
                            (reports_for_year[0]["endDate"], end_year - fiscal_year_int)
                        )
                else:
                    colliding_buckets.append(reports_for_year)

            if not offsets or not colliding_buckets:
                break

            # Weight toward the company's most recent labeling convention
            # so a genuine older-era convention can't overwrite recent labels.
            recent_offsets = [o for _, o in sorted(offsets, reverse=True)]
            established_offset = Counter(
                recent_offsets[:_OFFSET_RECENT_BUCKETS]
            ).most_common(1)[0][0]
            changed = False
            for reports_for_year in colliding_buckets:
                for report in reports_for_year:
                    end_year = _end_year(report)
                    if end_year is None:
                        continue
                    corrected = str(end_year - established_offset)
                    if report["fiscalYear"] != corrected:
                        report["fiscalYear"] = corrected
                        changed = True

            if not changed:
                break
        else:
            logger.warning(
                "Step 6.05 fiscalYear relabeling did not converge in %d passes",
                _MAX_FISCAL_LABEL_PASSES,
            )

    # Step 6.1: Additional deduplication for 10-K reports by fiscal year
    # For 10-K reports, we should only keep one report per fiscal year - but
    # only collapse two reports into one when their end dates are actually
    # close together (a genuine short/stub period from a fiscal year-end
    # change). SEC's `fiscalYear` (`fy`) field records which FILING disclosed
    # a fact, not the fiscal year the fact describes. When a period's own
    # 10-K lacks enough top-level tags for a statement type (e.g. Lennar's
    # FY2022 10-K disclosed consolidated Revenues only via a
    # segment-dimensioned fact, invisible to this flat-JSON extraction - see
    # this function's docstring), Step 2's fallback-to-next-report logic
    # correctly recovers the value from a LATER filing's prior-year
    # comparative disclosure for that same endDate - but that comparative
    # fact carries the LATER filing's fy label. Bucketing purely by fy then
    # wrongly collided that period with the real report for the later fiscal
    # year (a full ~365 days away) and silently dropped it - confirmed via
    # real SEC EDGAR data for LEN's FY2022 (endDate 2022-11-30, mislabeled
    # fiscalYear "2023") colliding with and losing to the genuine FY2023
    # report (endDate 2023-11-30). Only treat same-fy reports as duplicates
    # of each other when their end dates are within
    # _MAX_GENUINE_FISCAL_YEAR_SHIFT_DAYS of each other.
    if report_type_upper == "10-K":
        _MAX_GENUINE_FISCAL_YEAR_SHIFT_DAYS = 200

        reports_by_fiscal_year = defaultdict(list)
        for report in deduped_reports:
            if report["formGroup"] == "10-K":
                fiscal_year = report["fiscalYear"]
                reports_by_fiscal_year[fiscal_year].append(report)

        # For each fiscal year, keep the report with the latest end date.
        # Only discard another report sharing that fiscal year label if its
        # end date is genuinely close to the kept one - otherwise it's a
        # different real period whose fy label was inherited from a later
        # filing's comparative disclosure, and must be kept.
        # A report with key data beats a later sparse one: ADBE's FY2019
        # 10-K tags ASC 606 opening balances at 2018-12-01 (no key items),
        # one day after the real FY2018 sheet, and Step 6.05 relabels it
        # FY2018.
        final_deduped_reports = []
        for fiscal_year, reports in reports_by_fiscal_year.items():
            if len(reports) > 1:
                # Key data first, then end date, then filing date (descending)
                reports.sort(
                    key=lambda r: (
                        _count_nonzero_key_items(r.get("data", {}), key_items_to_check)
                        >= 2,
                        r["endDate"],
                        r["filedAt"],
                    ),
                    reverse=True,
                )
                kept_reports = [reports[0]]
                kept_end_date = _parse_iso_date(reports[0]["endDate"])
                for candidate in reports[1:]:
                    candidate_end_date = _parse_iso_date(candidate["endDate"])
                    if (
                        kept_end_date is not None
                        and candidate_end_date is not None
                        and abs((kept_end_date - candidate_end_date).days)
                        <= _MAX_GENUINE_FISCAL_YEAR_SHIFT_DAYS
                    ):
                        continue
                    kept_reports.append(candidate)
                final_deduped_reports.extend(kept_reports)
            else:
                final_deduped_reports.append(reports[0])

        # Add any non-10-K reports (shouldn't happen with report_type="10-K", but just in case)
        for report in deduped_reports:
            if report["formGroup"] != "10-K":
                final_deduped_reports.append(report)

        # Restore chronological order (descending by end date, then filed
        # date) - bucketing by fiscal year above can interleave groups out
        # of the order `deduped_reports` was in.
        final_deduped_reports.sort(key=sort_key_func, reverse=True)
        deduped_reports = final_deduped_reports

    # Step 7: Apply the limit to the deduplicated, patched reports
    deduplicated_reports = deduped_reports[:limit]

    # Step 8: Format results. Each 10-Q's same-filing prior-year quarter is
    # formatted after the real rows and attached to its parent row below.
    comparative_reports = []
    for index, report in enumerate(deduplicated_reports):
        comparative = _prior_year_comparative_report(
            report, statement_type, same_filing_data_by_report, key_items_to_check
        )
        if comparative is not None:
            comparative_reports.append({**comparative, _COMPARATIVE_OF: index})
    formatted_results = []
    for period_details in deduplicated_reports + comparative_reports:
        data = period_details.get("data", {})

        # Helper function that leverages _get_financial_value for tag lookup
        def get_val(tag, preferred_unit=None, alternate_tags=None, default=0):
            """
            Retrieves a financial value by trying primary tag then alternates.
            Uses _get_financial_value for consistent tag lookup logic.
            """
            tags_to_try = [tag]
            if alternate_tags:
                if isinstance(alternate_tags, str):
                    tags_to_try.append(alternate_tags)
                elif isinstance(alternate_tags, list):
                    tags_to_try.extend(alternate_tags)
            # Use module-level helper for consistent lookup
            return _get_first_available_value(data, tags_to_try, default)

        # Determine period string (FY, Q1, Q2, etc.)
        period_val = period_details["fiscalPeriod"]
        if period_details["formGroup"] == "10-K":
            period_val = "FY"

        # Revenue: see _get_revenue_value for how disagreeing tags are resolved
        revenue = _get_revenue_value(data, default=0)
        revenueExcludingDerivatives = _get_revenue_excluding_derivatives(data, revenue)

        # Cost of Revenue: Use centralized TAG_MAPPINGS
        costOfRevenue = _get_value_from_tags(
            data, TAG_MAPPINGS["costOfRevenue"], default=0
        )

        # A reported GrossProfit, else revenue - cost of revenue. With neither
        # tag gross profit is unknown, not 100% of revenue (TJX FY2010 has no
        # cost-of-sales fact).
        grossProfit_explicit = get_val("GrossProfit")
        if grossProfit_explicit != 0:
            grossProfit = grossProfit_explicit
        elif costOfRevenue != 0:
            grossProfit = revenue - costOfRevenue
        else:
            grossProfit = 0

        generalAndAdministrativeExpenses = 0
        sellingAndMarketingExpenses = 0
        # US GAAP tags
        researchAndDevelopmentExpense = get_val("ResearchAndDevelopmentExpense")
        sga_combined = get_val("SellingGeneralAndAdministrativeExpense")
        ga_separate = get_val("GeneralAndAdministrativeExpense")
        sm_separate = get_val("SellingAndMarketingExpense")
        otherOperatingExpenses_val = get_val("OtherOperatingExpenses")
        # IFRS tags (if US GAAP tags not found)
        if researchAndDevelopmentExpense == 0:
            researchAndDevelopmentExpense = get_val(
                "ResearchAndDevelopmentExpense"
            )  # Same in IFRS
        if sga_combined == 0:
            sga_combined = get_val(
                "SellingGeneralAndAdministrativeExpense"
            )  # Same in IFRS
        if ga_separate == 0:
            ga_separate = get_val("AdministrativeExpense")  # IFRS alternative
        if sm_separate == 0:
            sm_separate = get_val("SellingExpense")  # IFRS alternative
            if sm_separate == 0:
                sm_separate = get_val("DistributionCosts")  # IFRS alternative
        if otherOperatingExpenses_val == 0:
            otherOperatingExpenses_val = get_val(
                "OtherExpenseByFunction"
            )  # IFRS alternative

        if ga_separate != 0 or sm_separate != 0:  # Prefer separate tags if available
            generalAndAdministrativeExpenses = ga_separate
            sellingAndMarketingExpenses = sm_separate
        elif sga_combined != 0:  # Use combined SG&A
            generalAndAdministrativeExpenses = sga_combined

        otherExpenses_val = otherOperatingExpenses_val

        # Calculate total operating expenses
        # Use the specific 'OperatingExpenses' tag if available and non-zero,
        # otherwise sum components.
        operatingExpenses_from_tag = get_val("OperatingExpenses")
        calculated_operating_components_sum = (
            researchAndDevelopmentExpense
            + generalAndAdministrativeExpenses
            + sellingAndMarketingExpenses
            + otherExpenses_val
        )

        # Use explicit if non-zero
        operatingExpenses = (
            operatingExpenses_from_tag
            if operatingExpenses_from_tag != 0
            else calculated_operating_components_sum
        )

        # Derived (Cost of Revenue + All Operating Expenses)
        costAndExpenses = costOfRevenue + operatingExpenses

        # Interest Income / Expense: Use centralized TAG_MAPPINGS
        # Prioritize discrete InterestIncome and InterestExpense. Fallback to InterestIncomeExpenseNet.
        interestIncome_val = _get_value_from_tags(
            data, TAG_MAPPINGS["interestIncome"], default=0
        )
        # A negative interest-expense fact is a filer sign error (DHI's FY2013
        # 10-K tags FY2011-13 negative, its FY2014 10-K positive; DIS, ORCL).
        interestExpense_val = abs(
            _get_value_from_tags(data, TAG_MAPPINGS["interestExpense"], default=0)
        )
        interestIncomeExpenseNet_val = get_val("InterestIncomeExpenseNet")
        if interestIncomeExpenseNet_val == 0:
            interestIncomeExpenseNet_val = get_val("NetFinanceIncome")

        if (
            interestIncome_val == 0
            and interestExpense_val == 0
            and interestIncomeExpenseNet_val != 0
        ):
            if interestIncomeExpenseNet_val > 0:
                interestIncome_val = interestIncomeExpenseNet_val
            else:  # interestIncomeExpenseNet_val < 0
                interestExpense_val = abs(interestIncomeExpenseNet_val)
        # If gross values were present, they are used. If only net was present, it's now split.
        # If all were zero, they remain zero.

        netInterestIncome = interestIncome_val - interestExpense_val  # Derived

        depreciationAndAmortization = _get_depreciation_value(data, default=0)

        # Operating Income: Use centralized TAG_MAPPINGS
        operatingIncome = _get_value_from_tags(
            data, TAG_MAPPINGS["operatingIncome"], default=0
        )

        # If operatingIncome is zero from tag, try alternative methods
        if operatingIncome == 0:
            # Method 1: Try working backwards from pre-tax income (most accurate when available)
            preTaxIncome = get_val(
                "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest"
            )
            if preTaxIncome != 0:
                # Add back financing costs and non-operating items
                interestExpense = abs(get_val("InterestExpense"))
                interestIncome = get_val("InterestIncomeOther")
                otherNonOperating = get_val("OtherNonoperatingIncomeExpense")
                royaltyIncomeNonOperating = get_val("RoyaltyIncomeNonoperating")
                financeLeaseInterest = get_val("FinanceLeaseInterestExpense")

                # Calculate net non-operating expenses to add back
                netInterestExpense = (
                    interestExpense + financeLeaseInterest - interestIncome
                )
                # Note: OtherNonoperatingIncomeExpense is typically negative for expenses
                # RoyaltyIncomeNonoperating is positive income, so we subtract it
                netOtherNonOperating = -otherNonOperating - royaltyIncomeNonOperating

                # Operating Income = Pre-tax Income + Net Interest Expense + Net Other Non-operating Expenses
                operatingIncome = (
                    preTaxIncome + netInterestExpense + netOtherNonOperating
                )

                if operatingIncome != 0:
                    logger.info(
                        f"[DEBUG] Derived operating income from pre-tax income: {operatingIncome} = {preTaxIncome} + {netInterestExpense} + {netOtherNonOperating}"
                    )

            # Revenue - total costs, when reported: NEM's summed-quarter gross
            # profit minus its expense lines gave 2019 -118M, this 1,277M.
            # Costs under half of revenue are a sub-line's (COP 2010, GE 2007).
            totalCosts = _get_value_from_tags(data, _TOTAL_COST_TAGS, default=0)
            if (
                operatingIncome == 0
                and revenue > 0
                and totalCosts >= _REVENUE_SUBLINE_RATIO * revenue
            ):
                operatingIncome = revenue - totalCosts

            # Method 2: If pre-tax income method didn't work, fall back to gross profit calculation
            if operatingIncome == 0:
                if grossProfit != 0 and (
                    researchAndDevelopmentExpense != 0
                    or generalAndAdministrativeExpenses != 0
                    or sellingAndMarketingExpenses != 0
                    or otherExpenses_val != 0
                ):
                    operatingIncome = grossProfit - (
                        researchAndDevelopmentExpense
                        + generalAndAdministrativeExpenses
                        + sellingAndMarketingExpenses
                        + otherExpenses_val
                        + depreciationAndAmortization
                    )  # More complete OpEx for derivation

                    if operatingIncome != 0:
                        logger.info(
                            f"[DEBUG] Derived operating income from gross profit: {operatingIncome} = {grossProfit} - expenses"
                        )

        ebitda = operatingIncome + depreciationAndAmortization  # Derived
        ebit = operatingIncome  # ebit is Operating Income

        # `NonoperatingIncomeExpense` is the US GAAP element (GOOGL "Other
        # income (expense), net"); some filers include interest in it.
        totalOtherIncomeExpensesNet = _get_value_from_tags(
            data, ["NonoperatingIncomeExpense", "NonoperatingIncomeLoss"], default=0
        )

        # Income Tax Expense: Use centralized TAG_MAPPINGS
        incomeTaxExpense = _get_value_from_tags(
            data, TAG_MAPPINGS["incomeTax"], default=0
        )
        # Additional IFRS fallback for sum of current and deferred tax
        if incomeTaxExpense == 0:
            incomeTaxExpense = get_val("CurrentTaxExpenseIncome") + get_val(
                "DeferredTaxExpenseIncome"
            )

        # Net Income: Use centralized TAG_MAPPINGS
        netIncome = _get_value_from_tags(data, TAG_MAPPINGS["netIncome"], default=0)

        netIncomeFromDiscontinuedOperations = _get_value_from_tags(
            data, _DISCONTINUED_OPERATIONS_TAGS, default=0
        )
        netIncomeFromContinuingOperations = (
            netIncome - netIncomeFromDiscontinuedOperations
        )  # Derived

        # Income Before Tax: Use centralized TAG_MAPPINGS
        incomeBeforeTax = _get_value_from_tags(
            data, TAG_MAPPINGS["incomeBeforeTax"], default=0
        )
        if incomeBeforeTax == 0:
            # Consolidated continuing-ops income + tax. Bottom-up from operating
            # income double-counts interest for filers whose
            # NonoperatingIncomeExpense already includes it (RCL, NI, LH).
            continuing_consolidated = get_val(
                "IncomeLossFromContinuingOperationsIncludingPortionAttributableToNoncontrollingInterest"
            )
            if continuing_consolidated == 0 and netIncome != 0:
                continuing_consolidated = (
                    netIncome
                    + get_val("NetIncomeLossAttributableToNoncontrollingInterest")
                    - netIncomeFromDiscontinuedOperations
                )
            if continuing_consolidated != 0:
                incomeBeforeTax = continuing_consolidated + incomeTaxExpense
            elif operatingIncome != 0:
                incomeBeforeTax = operatingIncome + totalOtherIncomeExpensesNet
                if not data.get("NonoperatingIncomeExpense"):
                    # NonoperatingIncomeExpense usually already includes
                    # interest (AAPL, MSFT, GOOGL); NonoperatingIncomeLoss
                    # keeps the old operating + interest + other formula.
                    incomeBeforeTax += netInterestIncome

        eps = _get_eps_value(data, "eps")
        epsDiluted = _get_eps_value(data, "epsDiluted")
        if (
            statement_type == "income_statement"
            and _COMPARATIVE_OF not in period_details
            and not using_ifrs
            and (eps == 0 or epsDiluted == 0)
            and netIncome != 0
        ):
            if fetch_bytes is None:
                class_eps, class_eps_diluted = _share_class_eps(
                    cik, period_details, symbol_or_cik, headers
                )
            else:
                class_eps, class_eps_diluted = _share_class_eps(
                    cik, period_details, symbol_or_cik, headers, fetch_bytes=fetch_bytes
                )
            eps = eps or class_eps or 0
            epsDiluted = epsDiluted or class_eps_diluted or 0

        # Weighted Average Shares: Use centralized TAG_MAPPINGS
        weightedAverageShsOut = _get_value_from_tags(
            data, TAG_MAPPINGS["sharesOutstanding"], default=0
        )
        weightedAverageShsOutDil = _get_value_from_tags(
            data, TAG_MAPPINGS["sharesOutstandingDiluted"], default=0
        )

        # Base item structure common to all statement types
        base_item = {
            "date": period_details["endDate"],
            # Store original symbol if provided
            "symbol": (
                symbol_or_cik.upper()
                if isinstance(symbol_or_cik, str) and not symbol_or_cik.isdigit()
                else "N/A_CIK_USED"
            ),
            "reportedCurrency": "USD",  # Assuming USD
            "cik": cik,
            "filingDate": period_details["filedAt"][:10],
            "acceptedDate": period_details["filedAt"],
            "dataSupplementedFrom": period_details.get("dataSupplementedFrom"),
            "fiscalYear": str(period_details["fiscalYear"]),
            "period": period_val,
            "fiscalDateEnding": period_details["endDate"],
            # Internal reference
            "_formType_original": period_details["formType"],
        }

        if statement_type == "income_statement":
            item = {
                **base_item,
                "revenue": revenue,
                "revenueExcludingDerivatives": revenueExcludingDerivatives,
                "costOfRevenue": costOfRevenue,
                "grossProfit": grossProfit,
                "researchAndDevelopmentExpense": researchAndDevelopmentExpense,
                "generalAndAdministrativeExpenses": generalAndAdministrativeExpenses,
                "sellingAndMarketingExpenses": sellingAndMarketingExpenses,
                "otherExpenses": otherExpenses_val,
                "operatingExpenses": operatingExpenses,
                "costAndExpenses": costAndExpenses,
                "interestIncome": interestIncome_val,
                "interestExpense": interestExpense_val,
                "depreciationAndAmortization": depreciationAndAmortization,
                "ebitda": ebitda,
                "operatingIncome": operatingIncome,
                "totalOtherIncomeExpensesNet": totalOtherIncomeExpensesNet,
                "incomeBeforeTax": incomeBeforeTax,
                "incomeTaxExpense": incomeTaxExpense,
                "netIncome": netIncome,
                "eps": eps,
                "epsDiluted": epsDiluted,
                "weightedAverageShsOut": weightedAverageShsOut,
                "weightedAverageShsOutDil": weightedAverageShsOutDil,
                "ebit": ebit,
                "netIncomeFromContinuingOperations": netIncomeFromContinuingOperations,
                "netIncomeFromDiscontinuedOperations": netIncomeFromDiscontinuedOperations,
                "otherAdjustmentsToNetIncome": 0,
                "netIncomeDeductions": 0,
                "bottomLineNetIncome": netIncome,
            }
        elif statement_type == "balance_sheet":

            # ASSETS
            # Current Assets - Cash: Use centralized TAG_MAPPINGS
            cashAndCashEquivalents = _get_value_from_tags(
                data, TAG_MAPPINGS["cash"], default=0
            )

            shortTermInvestments = get_val(
                "MarketableSecuritiesCurrent",
                alternate_tags=[
                    "ShortTermInvestments",
                    "AvailableForSaleSecuritiesCurrent",
                    "AvailableForSaleSecuritiesDebtSecuritiesCurrent",
                    "MarketableSecuritiesDebtMaturitiesWithinOneYearAmortizedCost",
                    "DebtSecuritiesAvailableForSaleExcludingAccruedInterestCurrent",
                    "CurrentFinancialAssets",  # IFRS
                    "OtherFinancialAssets",  # IFRS
                ],
            )

            cashAndShortTermInvestments = cashAndCashEquivalents + shortTermInvestments

            netReceivables = get_val(
                "AccountsReceivableNetCurrent",
                alternate_tags=[
                    "ReceivablesNetCurrent",
                    "AccountsReceivableGrossCurrent",
                    "AccountsReceivableNet",
                    "AccountsAndNotesReceivableNet",
                    "TradeAndOtherCurrentReceivables",  # IFRS
                    "TradeAndOtherReceivables",  # IFRS
                    "CurrentTradeReceivables",  # IFRS
                ],
            )

            accountsReceivables = get_val(
                "AccountsReceivableTradeCurrent",
                alternate_tags=[
                    "AccountsReceivableGrossCurrent",
                    "CurrentTradeReceivables",  # IFRS
                ],
            )
            otherReceivables = get_val(
                "OtherReceivablesCurrent",
                alternate_tags=[
                    "NotesAndLoansReceivableNetCurrent",
                    "ContractReceivableRetainage",
                    "NoncurrentReceivables",  # IFRS
                ],
            )
            inventory = get_val(
                "InventoryNet",
                alternate_tags=[
                    "Inventory",
                    "InventoryFinishedGoods",
                    "InventoryRawMaterials",
                    "InventoryWorkInProcess",
                    "InventoryOperativeBuilders",
                    "InventoryAdjustments",
                    "Inventories",  # IFRS
                    "CurrentInventoriesHeldForSale",  # IFRS
                ],
            )

            prepaids = get_val(
                "PrepaidExpenseCurrent",
                alternate_tags=["PrepaidExpenseAndOtherAssetsCurrent"],
            )
            otherCurrentAssets = get_val(
                "OtherAssetsCurrent",
                alternate_tags=["OtherAssetsMiscellaneousCurrent"],
            )

            totalCurrentAssets = get_val(
                "AssetsCurrent",
                alternate_tags=[
                    "AssetsHeldForSaleCurrent",
                    "AssetsOfDisposalGroupIncludingDiscontinuedOperationCurrent",
                    "CurrentAssets",  # IFRS
                ],
            )
            if totalCurrentAssets == 0:
                # If the total isn't explicitly stated, sum the components
                totalCurrentAssets = (
                    cashAndShortTermInvestments
                    + netReceivables
                    + inventory
                    + prepaids
                    + otherCurrentAssets
                )

            # Non-Current Assets
            propertyPlantEquipmentNet = get_val(
                "PropertyPlantAndEquipmentAndFinanceLeaseRightOfUseAssetAfterAccumulatedDepreciationAndAmortization",
                alternate_tags=[
                    "PropertyPlantAndEquipmentNet",
                    "PropertyPlantAndEquipmentGross",
                    "PropertyPlantAndEquipment",  # IFRS
                    "RightofuseAssets",  # IFRS
                ],
            )
            # Fallback: try before-accum-depr minus accum-depr if net is missing
            if propertyPlantEquipmentNet == 0:
                ppe_before = get_val(
                    "PropertyPlantAndEquipmentAndFinanceLeaseRightOfUseAssetBeforeAccumulatedDepreciationAndAmortization"
                )
                accum_depr = get_val(
                    "AccumulatedDepreciationDepletionAndAmortizationPropertyPlantAndEquipment"
                )
                if ppe_before != 0 and accum_depr != 0:
                    propertyPlantEquipmentNet = ppe_before - accum_depr
            goodwill = get_val(
                "Goodwill",
                alternate_tags=[
                    "GoodwillImpairedAccumulatedImpairmentLoss",
                    "GoodwillAndIntangibleAssets",  # IFRS sometimes combines
                ],
            )
            intangibleAssets = get_val(
                "IntangibleAssetsNetExcludingGoodwill",
                alternate_tags=[
                    "IntangibleAssets",
                    "IntangibleAssetsGrossExcludingGoodwill",
                    "IntangibleAssetsOtherThanGoodwill",  # IFRS
                ],
            )
            if intangibleAssets == 0:
                # OtherIntangibleAssetsNet already includes the finite-lived
                # assets and other indefinite-lived assets; franchise rights
                # are presented separately (CMCSA). Do not add the broader
                # indefinite-lived total to this subtotal a second time.
                other_intangibles = get_val("OtherIntangibleAssetsNet")
                franchise_rights = get_val("IndefiniteLivedFranchiseRights")
                # No total tag: INTU tags only the finite-lived net balance
                # (Q1 FY2027 4.52B), so goodwill alone understated intangibles.
                if other_intangibles != 0:
                    intangibleAssets = other_intangibles + franchise_rights
                else:
                    intangibleAssets = get_val(
                        "FiniteLivedIntangibleAssetsNet",
                        alternate_tags=[
                            "IntangibleAssetFiniteLivedAndCapitalizedCostSoftwareToBeSoldLeasedOrMarketedAfterAccumulatedAmortization",
                        ],
                    ) + (
                        get_val("IndefiniteLivedIntangibleAssetsExcludingGoodwill")
                        or franchise_rights
                    )

            goodwillAndIntangibleAssets = get_val("GoodwillAndIntangibleAssets")
            if goodwillAndIntangibleAssets == 0:
                # The combined US-GAAP tag fills components missing from a
                # 10-Q (MAR, LRCX) but is narrower for some filers (ALL
                # 2023: 0.97B vs 4.33B of goodwill + intangibles), so the
                # larger of the two wins.
                goodwillAndIntangibleAssets = max(
                    goodwill + intangibleAssets,
                    get_val("IntangibleAssetsNetIncludingGoodwill"),
                )

            longTermInvestments = get_val(
                "MarketableSecuritiesNoncurrent",
                alternate_tags=[
                    "LongTermInvestments",
                    "AvailableForSaleSecuritiesDebtSecuritiesNoncurrent",
                    "DebtSecuritiesAvailableForSaleExcludingAccruedInterestNoncurrent",
                    "AvailableForSaleSecuritiesRestrictedNoncurrent",
                    "NoncurrentFinancialAssets",  # IFRS
                    "InvestmentsInSubsidiariesJointVenturesAndAssociates",  # IFRS
                ],
            )
            longTermMarketableInvestments = _get_value_from_tags(
                data, TAG_MAPPINGS["longTermMarketableInvestments"], default=0
            )
            taxAssets = get_val(
                "DeferredTaxAssetsNet",
                alternate_tags=[
                    "DeferredTaxAssetsNetCurrent",
                    "DeferredTaxAssetsNetNoncurrent",
                    "DeferredTaxAssets",  # IFRS
                ],
            )
            otherNonCurrentAssets = get_val(
                "OtherAssetsNoncurrent",
                alternate_tags=["OtherAssetsMiscellaneousNoncurrent"],
            )

            totalNonCurrentAssets = get_val(
                "AssetsNoncurrent",
                alternate_tags=[
                    "NoncurrentAssets",  # IFRS
                ],
            )
            if totalNonCurrentAssets == 0:
                # If the total isn't explicitly stated, sum the components
                totalNonCurrentAssets = (
                    propertyPlantEquipmentNet
                    + goodwillAndIntangibleAssets
                    + longTermInvestments
                    + taxAssets
                    + otherNonCurrentAssets
                )

            # Total Assets
            totalAssets = get_val(
                "Assets",
                alternate_tags=["TotalAssets", "LiabilitiesAndStockholdersEquity"],
            )
            if totalAssets == 0:
                totalAssets = totalCurrentAssets + totalNonCurrentAssets

            # Separate account assets (asset managers/insurers, e.g.
            # BlackRock) - client-owned assets from consolidated sponsored
            # investment funds/VIEs that GAAP requires on the balance
            # sheet, not corporate operating capital. Confirmed for
            # BlackRock: $56B (2023) up to $161B (2014) of `Assets` is this,
            # not the firm's own capital - callers computing an operating
            # efficiency ratio (e.g. asset turnover) should exclude it the
            # same way cash/investments already are, or a heavily
            # VIE-consolidated balance sheet looks artificially
            # capital-intensive.
            separateAccountAssets = get_val("SeparateAccountAssets")

            # LIABILITIES
            # Current Liabilities
            accountPayables = get_val(
                "AccountsPayableCurrent",
                alternate_tags=[
                    "IncreaseDecreaseInAccountsPayable",
                    "IncreaseDecreaseInAccountsPayableAndAccruedLiabilities",
                    "TradeAndOtherCurrentPayables",  # IFRS
                    "CurrentTradePayables",  # IFRS
                ],
            )
            otherPayables = get_val("OtherAccountsPayableCurrent")
            totalPayables = accountPayables + otherPayables
            accruedExpenses = get_val(
                "AccruedLiabilitiesCurrent",
                alternate_tags=[
                    "AccruedIncomeTaxesCurrent",
                    "AccruedIncomeTaxesNoncurrent",
                ],
            )

            shortTermDebt = get_val(
                "DebtCurrent",
                alternate_tags=[
                    "LongTermDebtAndCapitalLeaseObligationsCurrent",
                    "CurrentBorrowings",  # IFRS
                    "ShorttermBorrowings",  # IFRS
                ],
            )
            # Current maturities of long-term debt (INTU FY2026 1.249B).
            longTermDebtCurrent = get_val(
                "LongTermDebtCurrent", alternate_tags=["LongTermDebtCurrentMaturities"]
            )
            if shortTermDebt == 0:
                component_sum = (
                    get_val("CommercialPaper")
                    + longTermDebtCurrent
                    + get_val("NotesPayableCurrent")
                    + get_val("ShortTermBorrowings")
                )
                if component_sum == 0:
                    alt_std = get_val(
                        "LongTermDebtCurrentMaturitiesAndOtherShortTermDebt"
                    )
                    if alt_std != 0:
                        component_sum = alt_std
                shortTermDebt = component_sum

            capitalLeaseObligationsCurrent = get_val(
                "OperatingLeaseLiabilityCurrent",
                alternate_tags=[
                    "CapitalLeaseObligationsCurrent",
                    "CurrentLeaseLiabilities",  # IFRS
                    "LeaseLiabilities",  # IFRS
                ],
            )
            currentLeaseOverlap = (
                capitalLeaseObligationsCurrent
                if get_val("LongTermDebtAndCapitalLeaseObligationsCurrent")
                and not get_val("OperatingLeaseLiabilityCurrent")
                else 0
            )
            taxPayables = get_val(
                "IncomeTaxesPayable",
                alternate_tags=[
                    "CurrentTaxLiabilities",  # IFRS
                ],
            )
            deferredRevenue = get_val(
                "DeferredRevenueCurrent",
                alternate_tags=[
                    "ContractWithCustomerLiabilityCurrent",
                    "ContractLiabilities",  # IFRS
                    "DeferredIncome",  # IFRS
                    "DeferredIncomeClassifiedAsCurrent",  # IFRS
                ],
            )
            otherCurrentLiabilities = get_val("OtherLiabilitiesCurrent")

            totalCurrentLiabilities = get_val(
                "LiabilitiesCurrent",
                alternate_tags=[
                    "LiabilitiesOfDisposalGroupIncludingDiscontinuedOperationCurrent",
                    "CurrentLiabilities",  # IFRS
                ],
            )
            if totalCurrentLiabilities == 0:
                totalCurrentLiabilities = (
                    accountPayables
                    + otherPayables
                    + accruedExpenses
                    + shortTermDebt
                    + capitalLeaseObligationsCurrent
                    - currentLeaseOverlap
                    + taxPayables
                    + deferredRevenue
                    + otherCurrentLiabilities
                )

            # Non-Current Liabilities
            # The combined noncurrent total includes finance leases that a
            # debt-only tag omits (MU FY2026: 4.688B vs 2.792B).
            longTermDebt_val = get_val(
                "LongTermDebtAndCapitalLeaseObligations",
                alternate_tags=[
                    "LongTermDebtNoncurrent",
                    "LongTermDebt",
                    "NoncurrentBorrowings",  # IFRS
                    "LongtermBorrowings",  # IFRS
                    "BorrowingsAndDebtInstruments",  # IFRS
                ],
            )
            # LongTermDebt includes current maturities, which shortTermDebt
            # already carries.
            if (
                get_val("LongTermDebtAndCapitalLeaseObligations") == 0
                and get_val("LongTermDebtNoncurrent") == 0
                and longTermDebt_val == get_val("LongTermDebt")
                and 0 < longTermDebtCurrent < longTermDebt_val
            ):
                longTermDebt_val -= longTermDebtCurrent
            capitalLeaseObligationsNonCurrent = get_val(
                "OperatingLeaseLiabilityNoncurrent",
                alternate_tags=[
                    "CapitalLeaseObligationsNoncurrent",
                    "NoncurrentLeaseLiabilities",  # IFRS
                ],
            )
            noncurrentLeaseOverlap = (
                capitalLeaseObligationsNonCurrent
                if get_val("LongTermDebtAndCapitalLeaseObligations")
                and not get_val("OperatingLeaseLiabilityNoncurrent")
                else 0
            )
            deferredRevenueNonCurrent = get_val(
                "DeferredRevenueNoncurrent",
                alternate_tags=[
                    "ContractWithCustomerLiabilityNoncurrent",
                    "DeferredIncomeClassifiedAsNoncurrent",  # IFRS
                ],
            )
            deferredTaxLiabilitiesNonCurrent = get_val(
                "DeferredTaxLiabilitiesNoncurrent",
                alternate_tags=[
                    "DeferredIncomeTaxLiabilitiesNet",
                    "DeferredTaxLiabilities",  # IFRS
                ],
            )
            otherNonCurrentLiabilities = get_val("OtherLiabilitiesNoncurrent")

            totalNonCurrentLiabilities = get_val(
                "LiabilitiesNoncurrent",
                alternate_tags=[
                    "NoncurrentLiabilities",  # IFRS
                ],
            )
            if totalNonCurrentLiabilities == 0:
                totalNonCurrentLiabilities = (
                    longTermDebt_val
                    + capitalLeaseObligationsNonCurrent
                    - noncurrentLeaseOverlap
                    + deferredRevenueNonCurrent
                    + deferredTaxLiabilitiesNonCurrent
                    + otherNonCurrentLiabilities
                )

            capitalLeaseObligations = (
                capitalLeaseObligationsCurrent + capitalLeaseObligationsNonCurrent
            )

            # Total Liabilities
            totalLiabilities = get_val(
                "Liabilities",
                alternate_tags=[
                    "TotalLiabilities",
                ],
            )
            if totalLiabilities == 0:
                consolidated_equity = get_val(
                    "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"
                )
                reported_assets = get_val(
                    "Assets",
                    alternate_tags=["TotalAssets", "LiabilitiesAndStockholdersEquity"],
                )
                if consolidated_equity != 0 and reported_assets != 0:
                    # Mezzanine equity is outside both liabilities and equity.
                    totalLiabilities = (
                        reported_assets
                        - consolidated_equity
                        - get_val(
                            "RedeemableNoncontrollingInterestEquityCarryingAmount"
                        )
                    )
                else:
                    totalLiabilities = (
                        totalCurrentLiabilities + totalNonCurrentLiabilities
                    )

            # EQUITY
            treasuryStock = get_val(
                "TreasuryStockValue",
                alternate_tags=[
                    "TreasuryShares",  # IFRS
                ],
            )
            preferredStock = get_val(
                "PreferredStockValue",
                alternate_tags=["RedeemablePreferredStockCarryingAmount"],
            )
            commonStock = get_val(
                "CommonStockValue",
                alternate_tags=[
                    "CommonStock",
                    "CommonStocksIncludingAdditionalPaidInCapital",
                    "CommonStockSharesOutstanding",
                    "CommonStockSharesIssued",
                    "IssuedCapital",  # IFRS
                ],
            )
            additionalPaidInCapital = get_val(
                "AdditionalPaidInCapital",
                alternate_tags=[
                    "AdditionalPaidInCapitalCommonStock",
                    "SharePremium",  # IFRS
                    "AdditionalPaidinCapital",  # IFRS (note different casing)
                ],
            )
            if (
                commonStock == get_val("CommonStocksIncludingAdditionalPaidInCapital")
                and additionalPaidInCapital == 0
            ):
                commonStock -= additionalPaidInCapital
                if commonStock < 0:
                    commonStock = get_val("CommonStockValue")
            retainedEarnings = get_val(
                "RetainedEarningsAccumulatedDeficit",
                alternate_tags=[
                    "RetainedEarnings",  # IFRS also uses this
                ],
            )
            accumulatedOtherComprehensiveIncomeLoss = get_val(
                "AccumulatedOtherComprehensiveIncomeLossNetOfTax",
                alternate_tags=[
                    "AccumulatedOtherComprehensiveIncome",  # IFRS
                ],
            )
            minorityInterest = get_val(
                "MinorityInterest",
                alternate_tags=[
                    "NoncontrollingInterest",
                    "NoncontrollingInterests",  # IFRS
                ],
            )

            # Total Equity
            totalStockholdersEquity = get_val(
                "StockholdersEquity",
                alternate_tags=[
                    "TotalStockholdersEquity",
                    "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
                    "Equity",  # IFRS
                    "EquityAttributableToOwnersOfParent",  # IFRS
                ],
            )

            if (
                minorityInterest == 0
                and get_val("StockholdersEquity") != totalStockholdersEquity
            ):
                minorityInterest = totalStockholdersEquity - get_val(
                    "StockholdersEquity"
                )

            if totalStockholdersEquity == 0:
                # This is a common calculation, but note that treasury stock is
                # negative equity.
                totalStockholdersEquity = (
                    commonStock
                    + additionalPaidInCapital
                    + retainedEarnings
                    + accumulatedOtherComprehensiveIncomeLoss
                    - treasuryStock
                )

            # DERIVED & SUMMARY METRICS
            totalLiabilitiesAndTotalEquity = totalLiabilities + totalStockholdersEquity
            totalInvestments = shortTermInvestments + longTermInvestments

            totalDebt = get_val(
                "TotalDebt", alternate_tags=["Debt", "DebtAndCapitalLeaseObligations"]
            )
            if totalDebt == 0:
                totalDebt = (
                    shortTermDebt
                    + longTermDebt_val
                    + capitalLeaseObligations
                    - currentLeaseOverlap
                    - noncurrentLeaseOverlap
                )

            netDebt = totalDebt - cashAndCashEquivalents

            item = {
                **base_item,
                "cashAndCashEquivalents": cashAndCashEquivalents,
                "shortTermInvestments": shortTermInvestments,
                "cashAndShortTermInvestments": cashAndShortTermInvestments,
                "netReceivables": netReceivables,
                # May need refinement based on company specifics
                "accountsReceivables": accountsReceivables,
                "otherReceivables": otherReceivables,  # May need refinement
                "inventory": inventory,
                "prepaids": prepaids,
                "otherCurrentAssets": otherCurrentAssets,
                "totalCurrentAssets": totalCurrentAssets,
                "propertyPlantEquipmentNet": propertyPlantEquipmentNet,
                "goodwill": goodwill,
                "intangibleAssets": intangibleAssets,
                "goodwillAndIntangibleAssets": goodwillAndIntangibleAssets,
                "longTermInvestments": longTermInvestments,
                "longTermMarketableInvestments": longTermMarketableInvestments,
                "taxAssets": taxAssets,
                "otherNonCurrentAssets": otherNonCurrentAssets,
                "totalNonCurrentAssets": totalNonCurrentAssets,
                "otherAssets": 0,  # Default
                "totalAssets": totalAssets,
                "separateAccountAssets": separateAccountAssets,
                "totalPayables": totalPayables,  # Derived
                "accountPayables": accountPayables,
                "otherPayables": otherPayables,
                "accruedExpenses": accruedExpenses,
                "shortTermDebt": shortTermDebt,
                "capitalLeaseObligationsCurrent": capitalLeaseObligationsCurrent,
                "taxPayables": taxPayables,
                "deferredRevenue": deferredRevenue,
                "otherCurrentLiabilities": otherCurrentLiabilities,
                "totalCurrentLiabilities": totalCurrentLiabilities,
                "longTermDebt": longTermDebt_val,
                "capitalLeaseObligationsNonCurrent": capitalLeaseObligationsNonCurrent,
                "deferredRevenueNonCurrent": deferredRevenueNonCurrent,
                "deferredTaxLiabilitiesNonCurrent": deferredTaxLiabilitiesNonCurrent,
                "otherNonCurrentLiabilities": otherNonCurrentLiabilities,
                "totalNonCurrentLiabilities": totalNonCurrentLiabilities,
                "otherLiabilities": 0,  # Default
                "capitalLeaseObligations": capitalLeaseObligations,  # Derived
                "totalLiabilities": totalLiabilities,
                "treasuryStock": treasuryStock,
                "preferredStock": preferredStock,
                "commonStock": commonStock,
                "retainedEarnings": retainedEarnings,
                "additionalPaidInCapital": additionalPaidInCapital,
                "accumulatedOtherComprehensiveIncomeLoss": accumulatedOtherComprehensiveIncomeLoss,
                "otherTotalStockholdersEquity": 0,  # Default
                "totalStockholdersEquity": totalStockholdersEquity,
                "totalEquity": totalStockholdersEquity,
                "minorityInterest": minorityInterest,
                "totalLiabilitiesAndTotalEquity": totalLiabilitiesAndTotalEquity,
                "totalInvestments": totalInvestments,
                "totalDebt": totalDebt,
                "netDebt": netDebt,
                "commonStockSharesOutstanding": get_val(
                    "CommonStockSharesOutstanding",
                    alternate_tags=["WeightedAverageNumberOfDilutedSharesOutstanding"],
                ),
            }
        elif statement_type == "cash_flow":
            # Operating Activities
            netIncome_cf = get_val(
                "NetIncomeLoss",
                alternate_tags=[
                    "NetIncomeLossAvailableToCommonStockholdersBasic",
                    "NetIncomeLossFromContinuingOperationsAvailableToCommonShareholdersBasic",
                    "ProfitLoss",  # IFRS
                    "ProfitLossAttributableToOwnersOfParent",  # IFRS
                ],
            )  # Often starting point
            depreciationAndAmortization_cf = _get_depreciation_value(data, default=0)
            deferredIncomeTax_cf = get_val(
                "DeferredIncomeTaxExpenseBenefit",
                alternate_tags=[
                    "IncreaseDecreaseInDeferredIncomeTaxes",
                    "DeferredTaxExpenseIncome",  # IFRS
                ],
            )
            stockBasedCompensation_cf = get_val(
                "ShareBasedCompensation",
                alternate_tags=[
                    "AdjustmentsForSharebasedPayments",  # IFRS
                ],
            )

            accountsReceivables_flow = get_val(
                "IncreaseDecreaseInAccountsReceivableNetCurrent",
                alternate_tags=[
                    "AdjustmentsForDecreaseIncreaseInTradeAndOtherReceivables",  # IFRS
                ],
            )
            inventory_flow = get_val("IncreaseDecreaseInInventoriesNet")
            accountsPayables_flow = get_val(
                "IncreaseDecreaseInAccountsPayableCurrent",
                alternate_tags=[
                    "AdjustmentsForIncreaseDecreaseInTradeAndOtherPayables",  # IFRS
                ],
            )
            otherWorkingCapital_flow = get_val(
                "IncreaseDecreaseInOtherOperatingAssetsLiabilitiesNet",
                alternate_tags=[
                    "AdjustmentsForIncreaseDecreaseInDeferredIncome",  # IFRS
                ],
            )
            changeInWorkingCapital = (
                accountsReceivables_flow
                + inventory_flow
                + accountsPayables_flow
                + otherWorkingCapital_flow
            )  # Sum of individual flow components

            otherNonCashItems_cf = get_val("OtherNoncashIncomeExpense")
            # Operating Cash Flow: Use centralized TAG_MAPPINGS
            netCashProvidedByOperatingActivities = _get_value_from_tags(
                data, TAG_MAPPINGS["operatingCashFlow"], default=0
            )
            # Fallback: sum up main components if all are present and netCashProvidedByOperatingActivities is 0
            if not netCashProvidedByOperatingActivities:
                net_income = get_val(
                    "NetIncomeLoss",
                    alternate_tags=[
                        "NetIncomeLossAvailableToCommonStockholdersBasic",
                        "NetIncomeLossFromContinuingOperationsAvailableToCommonShareholdersBasic",
                    ],
                )
                depreciation = get_val("DepreciationDepletionAndAmortization")
                deferred_tax = get_val(
                    "DeferredIncomeTaxExpenseBenefit",
                    alternate_tags=["IncreaseDecreaseInDeferredIncomeTaxes"],
                )
                stock_comp = get_val("ShareBasedCompensation")
                change_wc = (
                    get_val("IncreaseDecreaseInAccountsReceivableNetCurrent")
                    + get_val("IncreaseDecreaseInInventoriesNet")
                    + get_val("IncreaseDecreaseInAccountsPayableCurrent")
                    + get_val("IncreaseDecreaseInOtherOperatingAssetsLiabilitiesNet")
                )
                other_non_cash = get_val("OtherNoncashIncomeExpense")
                # Only use fallback if at least net income is present
                if net_income != 0:
                    netCashProvidedByOperatingActivities = (
                        net_income
                        + depreciation
                        + deferred_tax
                        + stock_comp
                        + change_wc
                        + other_non_cash
                    )

            # Investing Activities
            # CapEx: Use centralized TAG_MAPPINGS
            investmentsInPropertyPlantAndEquipment = _get_value_from_tags(
                data, TAG_MAPPINGS["capex"], default=0
            )  # Typically negative
            intangibleCapitalExpenditure = abs(
                _get_value_from_tags(data, TAG_MAPPINGS["intangibleCapex"], default=0)
            )
            # PaymentsToAcquireProductiveAssets is a broader reinvestment
            # total. Only add intangible spending when it is separate from
            # the selected capex tag (or when no other capex is reported).
            selected_capex_tag = next(
                (tag for tag in TAG_MAPPINGS["capex"] if data.get(tag)), None
            )
            if selected_capex_tag in (
                "PaymentsToAcquireProductiveAssets",
                "PaymentsToAcquireOtherProductiveAssets",
                "CapitalizedComputerSoftwareAdditions",
            ):
                intangibleCapitalExpenditure = 0
            acquisitionsNet_cf = get_val(
                "PaymentsToAcquireBusinessesNetOfCashAcquired",
                alternate_tags=[
                    "AcquisitionOfSubsidiaries",  # IFRS
                    "CashFlowsUsedInObtainingControlOfSubsidiariesOrOtherBusinessesClassifiedAsInvestingActivities",  # IFRS
                ],
            )
            purchasesOfInvestments_cf = get_val(
                "PaymentsForPurchasesOfInvestments",
                alternate_tags=[
                    "PurchaseOfIntangibleAssets",  # IFRS
                    "OtherCashPaymentsToAcquireEquityOrDebtInstrumentsOfOtherEntitiesClassifiedAsInvestingActivities",  # IFRS
                ],
            )
            salesMaturitiesOfInvestments_cf = get_val(
                "ProceedsFromSaleAndMaturityOfMarketableSecurities",
                alternate_tags=[
                    "ProceedsFromSalesOfPropertyPlantAndEquipment",  # IFRS
                    "ProceedsFromDisposalOfSubsidiaries",  # IFRS
                    "OtherCashReceiptsFromSalesOfEquityOrDebtInstrumentsOfOtherEntitiesClassifiedAsInvestingActivities",  # IFRS
                ],
            )
            otherInvestingActivities_cf = get_val(
                "OtherInvestingActivitiesCashFlows",
                alternate_tags=[
                    "OtherInflowsOutflowsOfCashClassifiedAsInvestingActivities",  # IFRS
                ],
            )
            # Investing Cash Flow: Use centralized TAG_MAPPINGS
            netCashProvidedByInvestingActivities = _get_value_from_tags(
                data, TAG_MAPPINGS["investingCashFlow"], default=0
            )

            # Financing Activities
            proceedsFromLongTermDebt = get_val(
                "ProceedsFromIssuanceOfLongTermDebt",
                alternate_tags=[
                    "ProceedsFromBorrowings",  # IFRS
                ],
            )
            repaymentsOfLongTermDebt = get_val(
                "RepaymentsOfLongTermDebt",
                alternate_tags=[
                    "RepaymentsOfBorrowings",  # IFRS
                ],
            )  # Typically negative
            longTermNetDebtIssuance = (
                proceedsFromLongTermDebt + repaymentsOfLongTermDebt
            )

            proceedsFromShortTermDebt = get_val("ProceedsFromShortTermDebt")
            repaymentsOfShortTermDebt = get_val(
                "RepaymentsOfShortTermDebt"
            )  # Typically negative
            shortTermNetDebtIssuance = (
                proceedsFromShortTermDebt + repaymentsOfShortTermDebt
            )

            netDebtIssuance = longTermNetDebtIssuance + shortTermNetDebtIssuance

            proceedsFromCommonStock = get_val(
                "ProceedsFromIssuanceOfCommonStock",
                alternate_tags=[
                    "ProceedsFromIssuingShares",  # IFRS
                ],
            )
            paymentsForRepurchaseOfCommonStock = get_val(
                "PaymentsForRepurchaseOfCommonStock",
                alternate_tags=[
                    "PaymentsToAcquireOrRedeemEntitysShares",  # IFRS
                    "PaymentsForRepurchaseOfEquity",
                    # Last resort: the equity statement's treasury purchases.
                    # FISV's 2019+ cash-flow line is a custom tag, so buybacks
                    # read 0 (FY2025 5.60B).
                    "TreasuryStockValueAcquiredCostMethod",
                    "StockRepurchasedDuringPeriodValue",  # MS: retired shares
                ],
            )  # Typically negative
            netCommonStockIssuance = (
                proceedsFromCommonStock + paymentsForRepurchaseOfCommonStock
            )
            # Matches example's negative convention
            commonStockRepurchased_cf = paymentsForRepurchaseOfCommonStock

            proceedsFromPreferredStock = get_val("ProceedsFromIssuanceOfPreferredStock")
            paymentsForRepurchaseOfPreferredStock = get_val(
                "PaymentsForRepurchaseOfPreferredStock"
            )  # Typically negative
            netPreferredStockIssuance = (
                proceedsFromPreferredStock + paymentsForRepurchaseOfPreferredStock
            )

            netStockIssuance = netCommonStockIssuance + netPreferredStockIssuance

            commonDividendsPaid_cf = get_val(
                "PaymentsOfDividendsCommonStock",
                alternate_tags=[
                    "PaymentsOfDividends",
                    "PaymentsOfOrdinaryDividends",
                    "DividendsPaid",  # IFRS
                ],
            )  # Typically negative
            preferredDividendsPaid_cf = get_val(
                "PaymentsOfDividendsPreferredStock"
            )  # Typically negative
            netDividendsPaid_cf = commonDividendsPaid_cf + preferredDividendsPaid_cf

            otherFinancingActivities_cf = get_val(
                "OtherFinancingActivitiesCashFlows",
                alternate_tags=[
                    "OtherInflowsOutflowsOfCashClassifiedAsFinancingActivities",  # IFRS
                    "PaymentsOfLeaseLiabilities",  # IFRS
                ],
            )
            # Financing Cash Flow: Use centralized TAG_MAPPINGS
            netCashProvidedByFinancingActivities = _get_value_from_tags(
                data, TAG_MAPPINGS["financingCashFlow"], default=0
            )

            # Summary
            effectOfForexChangesOnCash_cf = get_val(
                "EffectOfExchangeRateOnCashAndCashEquivalents",
                alternate_tags=[
                    "EffectOfExchangeRateChangesOnCashAndCashEquivalents",  # IFRS
                ],
            )
            netChangeInCash = get_val(
                "CashAndCashEquivalentsPeriodIncreaseDecrease",
                alternate_tags=[
                    "IncreaseDecreaseInCashAndCashEquivalents",  # IFRS
                    "IncreaseDecreaseInCashAndCashEquivalentsBeforeEffectOfExchangeRateChanges",  # IFRS
                ],
            )
            cashAtEndOfPeriod_cf = get_val(
                "CashAndCashEquivalentsAtCarryingValue",
                alternate_tags=[
                    "CashAndCashEquivalents",  # IFRS
                    "CashAndCashEquivalentsAtEndOfPeriod",  # IFRS
                ],
            )
            cashAtBeginningOfPeriod_cf = get_val(
                "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalentsAtBeginningOfPeriod",
                alternate_tags=[
                    "CashAndCashEquivalentsAtBeginningOfPeriod",
                    "CashAndCashEquivalentsAtEndOfPeriod",  # IFRS (previous period's ending)
                ],
            )
            if (
                cashAtBeginningOfPeriod_cf == 0
                and cashAtEndOfPeriod_cf != 0
                and netChangeInCash != 0
            ):  # Try to derive if not found
                cashAtBeginningOfPeriod_cf = (
                    cashAtEndOfPeriod_cf
                    - netChangeInCash
                    - effectOfForexChangesOnCash_cf
                )  # Adjust for forex too

            # Derived & Other
            operatingCashFlow_cf = netCashProvidedByOperatingActivities  # Alias
            capitalExpenditure_cf = (
                investmentsInPropertyPlantAndEquipment * -1
                if investmentsInPropertyPlantAndEquipment < 0
                else investmentsInPropertyPlantAndEquipment
            )  # Make positive
            freeCashFlow_cf = (
                netCashProvidedByOperatingActivities
                - capitalExpenditure_cf
                - intangibleCapitalExpenditure
            )

            incomeTaxesPaid_cf = get_val("IncomeTaxesPaidNet")
            interestPaid_cf = get_val("InterestPaidNet")

            item = {
                **base_item,
                "netIncome": netIncome_cf,
                "depreciationAndAmortization": depreciationAndAmortization_cf,
                "deferredIncomeTax": deferredIncomeTax_cf,
                "stockBasedCompensation": stockBasedCompensation_cf,
                "changeInWorkingCapital": changeInWorkingCapital,
                "accountsReceivables": accountsReceivables_flow,  # Note: this is the flow amount
                "inventory": inventory_flow,  # Note: this is the flow amount
                "accountsPayables": accountsPayables_flow,  # Note: this is the flow amount
                "otherWorkingCapital": otherWorkingCapital_flow,
                "otherNonCashItems": otherNonCashItems_cf,
                "netCashProvidedByOperatingActivities": netCashProvidedByOperatingActivities,
                "investmentsInPropertyPlantAndEquipment": investmentsInPropertyPlantAndEquipment,
                "acquisitionsNet": acquisitionsNet_cf,
                "purchasesOfInvestments": purchasesOfInvestments_cf,
                "salesMaturitiesOfInvestments": salesMaturitiesOfInvestments_cf,
                "otherInvestingActivities": otherInvestingActivities_cf,
                "netCashProvidedByInvestingActivities": netCashProvidedByInvestingActivities,
                "netDebtIssuance": netDebtIssuance,
                "longTermNetDebtIssuance": longTermNetDebtIssuance,
                "shortTermNetDebtIssuance": shortTermNetDebtIssuance,
                "netStockIssuance": netStockIssuance,
                "netCommonStockIssuance": netCommonStockIssuance,
                "commonStockIssuance": proceedsFromCommonStock,
                "commonStockRepurchased": commonStockRepurchased_cf,
                "netPreferredStockIssuance": netPreferredStockIssuance,
                "netDividendsPaid": netDividendsPaid_cf,
                "commonDividendsPaid": commonDividendsPaid_cf,
                "preferredDividendsPaid": preferredDividendsPaid_cf,
                "otherFinancingActivities": otherFinancingActivities_cf,
                "netCashProvidedByFinancingActivities": netCashProvidedByFinancingActivities,
                "effectOfForexChangesOnCash": effectOfForexChangesOnCash_cf,
                "netChangeInCash": netChangeInCash,
                "cashAtEndOfPeriod": cashAtEndOfPeriod_cf,
                "cashAtBeginningOfPeriod": cashAtBeginningOfPeriod_cf,
                "operatingCashFlow": operatingCashFlow_cf,
                "capitalExpenditure": capitalExpenditure_cf,
                "intangibleCapitalExpenditure": intangibleCapitalExpenditure,
                "freeCashFlow": freeCashFlow_cf,
                "incomeTaxesPaid": incomeTaxesPaid_cf,
                "interestPaid": interestPaid_cf,
            }
        else:
            item = {**base_item, "error": "Unknown statement type for formatting"}
        formatted_results.append(item)

    rows = formatted_results[: len(deduplicated_reports)]
    for report, item in zip(
        comparative_reports, formatted_results[len(deduplicated_reports) :]
    ):
        rows[report[_COMPARATIVE_OF]][PRIOR_YEAR_COMPARATIVE_KEY] = _comparative_fields(
            item
        )
    return rows


# Main class to be exposed as the public interface of the package


class SECSourceCacheMiss(RuntimeError):
    """Offline processing needs a source that has not been archived."""


class SECHelper:
    def __init__(self, user_agent_string=None, source_cache=None, offline=False):
        """
        Initializes the SECHelper.

        source_cache optionally implements get(key, max_age_seconds=None) -> bytes
        and put(key, bytes). Cached companyfacts refresh after 24 hours; immutable
        filing documents are reused. offline=True forbids source-cache misses.

        Args:
            user_agent_string (str, optional): A custom user-agent string for API requests.
                                            It's highly recommended to provide a descriptive
                                            user-agent (e.g., "YourAppName/1.0 (your-email@example.com)")
                                            to identify your application to the SEC.
                                            If None, a default will be used.
        """
        if user_agent_string:
            self.user_agent = user_agent_string
        else:
            # Default User-Agent if none provided
            self.user_agent = "PythonSECHelper/0.1.0 (contact@example.com)"

        self.headers = {"User-Agent": self.user_agent}
        print(f"SECHelper initialized. Using User-Agent: {self.user_agent}")
        self._latest_split_cache = {}
        self.source_cache = source_cache
        self.offline = offline
        self._source_memory = OrderedDict()
        self.last_source_hash = None

    def _get_cik_map(self, force_refresh=False):
        # Make headers hashable for the cache key
        headers_tuple = tuple(sorted(self.headers.items()))
        return _fetch_and_cache_cik_map(headers_tuple, force_refresh=force_refresh)

    def get_cik_for_symbol(self, symbol):
        """
        Retrieves the Central Index Key (CIK) for a given stock ticker symbol.

        Args:
            symbol (str): The stock ticker symbol (e.g., "AAPL").

        Returns:
            str: The 10-digit CIK as a string, or None if not found.
        """
        if self.source_cache is not None:
            alias = self.source_cache.get(
                "ticker:" + str(symbol).upper().replace(".", "-"),
                max_age_seconds=None if self.offline else CIK_MAP_TTL_SECONDS,
            )
            if alias is not None:
                return alias.decode()
        if self.offline:
            raise SECSourceCacheMiss(f"No archived CIK for {symbol}")
        cik_map = self._get_cik_map()
        cik = _get_cik_from_map(symbol, cik_map)
        if cik is not None:
            if self.source_cache is not None:
                self.source_cache.put(
                    "ticker:" + str(symbol).upper().replace(".", "-"), cik.encode()
                )
            return cik

        # A miss could mean the symbol genuinely doesn't exist on SEC.gov, or
        # it could mean the cached map was stale/incomplete when we fetched
        # it (e.g. a truncated response on first load). Force one fresh
        # refetch before concluding the symbol really isn't there.
        cik_map = self._get_cik_map(force_refresh=True)
        cik = _get_cik_from_map(symbol, cik_map)
        if cik is not None and self.source_cache is not None:
            self.source_cache.put(
                "ticker:" + str(symbol).upper().replace(".", "-"), cik.encode()
            )
        return cik

    def _cached_company_facts(self, symbol):
        """Read raw companyfacts without allowing a network request."""
        if self.source_cache is None:
            return None
        cik = str(symbol)
        if not cik.isdigit():
            alias = self.source_cache.get(
                "ticker:" + cik.upper().replace(".", "-"),
                max_age_seconds=None if self.offline else CIK_MAP_TTL_SECONDS,
            )
            if alias is None:
                return None
            cik = alias.decode()
        key = "companyfacts:" + cik.zfill(10)
        content = self.source_cache.get(
            key, max_age_seconds=None if self.offline else CIK_MAP_TTL_SECONDS
        )
        if content is None:
            return None
        entry = self._source_memory.get(key)
        if entry and entry[1] == hashlib.sha256(content).hexdigest():
            self._source_memory.move_to_end(key)
            self.last_source_hash = entry[1]
            return entry[0]
        raw = json.loads(content)
        self._remember_source(key, raw)
        return raw

    def _remember_source(self, key, raw):
        digest = hashlib.sha256(
            json.dumps(raw, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        self.last_source_hash = digest
        self._source_memory[key] = (raw, digest)
        self._source_memory.move_to_end(key)
        while len(self._source_memory) > 8:
            self._source_memory.popitem(last=False)

    def get_company_all_facts(self, symbol_or_cik, force_refresh=False):
        """Read archived facts, refreshing after 24 hours or on explicit request."""
        if not force_refresh or self.offline:
            cached = self._cached_company_facts(symbol_or_cik)
            if cached is not None:
                return cached
        if self.offline:
            raise SECSourceCacheMiss(f"No archived companyfacts for {symbol_or_cik}")
        raw = _get_company_facts_request(
            symbol_or_cik, self.headers, self.get_cik_for_symbol
        )
        if not raw or not raw.get("facts"):
            if self.source_cache is None:
                return {"facts": {}}
            raise ValueError(f"No valid SEC companyfacts for {symbol_or_cik}")
        if self.source_cache is not None:
            cik = str(raw["cik"]).zfill(10)
            if not str(symbol_or_cik).isdigit():
                self.source_cache.put(
                    "ticker:" + str(symbol_or_cik).upper().replace(".", "-"),
                    cik.encode(),
                )
            key = "companyfacts:" + cik
            self.source_cache.put(
                key, json.dumps(raw, sort_keys=True, separators=(",", ":")).encode()
            )
            self._remember_source(key, raw)
        return raw

    @property
    def _filing_fetcher(self) -> Optional[Callable[[str], bytes]]:
        """Require archive access for capture and replay, even on a live EPS cache hit."""
        if self.source_cache is not None or self.offline:
            return self._fetch_source_bytes
        return None

    def _fetch_source_bytes(self, url):
        """Reuse immutable filing documents; offline misses fail explicitly."""
        try:
            content = (
                self.source_cache.get(url) if self.source_cache is not None else None
            )
            if content is not None:
                if url.endswith(".json"):
                    json.loads(content)
                elif url.endswith(".xml"):
                    ET.fromstring(content)
                return content
        except (ValueError, ET.ParseError) as error:
            raise SECSourceCacheMiss(
                f"Invalid archived SEC filing document: {url}"
            ) from error
        if self.offline:
            raise SECSourceCacheMiss(f"Missing archived SEC filing document: {url}")
        content = _fetch_sec_bytes(url, self.headers)
        # Only persist successfully parsed documents, never consent/error HTML.
        if url.endswith(".json"):
            json.loads(content)
        elif url.endswith(".xml"):
            ET.fromstring(content)
        if self.source_cache is not None:
            self.source_cache.put(url, content)
        return content

    def parse_company_facts(
        self,
        raw,
        symbol,
        statement_type,
        report_type="ALL",
        limit=1000,
        split_data=None,
    ):
        """Reprocess supplied facts and explicit splits without discovering splits online."""
        cik = str(raw["cik"]).zfill(10)
        rows = _get_financial_statement_data(
            symbol,
            statement_type,
            limit,
            report_type,
            self.headers,
            lambda _: cik,
            lambda _: raw,
            fetch_bytes=self._filing_fetcher,
        )
        if split_data:
            return StockSplitDetector(self.headers).adjust_financials_for_splits(
                rows, split_data
            )
        return rows

    def get_company_specific_concept(self, symbol_or_cik, taxonomy, tag):
        """
        Fetches specific XBRL concept data for a given company.

        Args:
            symbol_or_cik (str): The stock ticker symbol (e.g., "AAPL") or
                                 the 10-digit CIK (e.g., "0000320193").
            taxonomy (str): The XBRL taxonomy (e.g., "us-gaap").
            tag (str): The XBRL tag/concept (e.g., "Revenues").

        Returns:
            dict: A dictionary containing the concept data in JSON format,
                  or None if the data cannot be retrieved.
        """
        return _get_company_concept_request(
            symbol_or_cik, taxonomy, tag, self.headers, self.get_cik_for_symbol
        )

    def get_aggregated_frames_data(
        self, taxonomy, tag, unit, year, quarter=None, instantaneous=False
    ):
        """
        Fetches aggregated XBRL data across reporting entities for a specific concept
        and calendrical period. Useful for comparing a single metric across multiple
        companies or for a specific period (e.g., 'Total Assets' for Q1 2023 across all filers).

        Args:
            taxonomy (str): The XBRL taxonomy (e.g., "us-gaap").
            tag (str): The XBRL tag/concept (e.g., "Assets").
            unit (str): The unit of measure (e.g., "USD", "shares").
            year (int): The calendar year (e.g., 2023).
            quarter (int, optional): The quarter (1, 2, 3, or 4). If None, fetches annual data.
            instantaneous (bool, optional): True for instantaneous data (e.g., balance sheet items),
                                            False for duration data (e.g., income statement items).
                                            Defaults to False.

        Returns:
            dict: A dictionary containing the aggregated frame data in JSON format,
                  or None if the data cannot be retrieved.
        """
        return _get_frames_data_request(
            taxonomy, tag, unit, year, self.headers, quarter, instantaneous
        )

    def select_better_report(self, report1, report2, stmt_type):
        """
        Compares two reports for the same period and selects the one with better data quality.
        Simple approach: prefer reports with non-zero values for key metrics.
        """
        data1 = report1.get("data", {})
        data2 = report2.get("data", {})

        # Simple key metrics to check
        key_metrics = [
            "Revenues",
            "OperatingIncomeLoss",
            "NetIncomeLoss",
            "NetIncomeLossAvailableToCommonStockholdersBasic",
            "NetIncomeLossFromContinuingOperationsAvailableToCommonShareholdersBasic",
        ]

        # Count non-zero values for each report
        non_zero_count1 = sum(1 for metric in key_metrics if data1.get(metric, 0) != 0)
        non_zero_count2 = sum(1 for metric in key_metrics if data2.get(metric, 0) != 0)

        # Prefer report with more non-zero values
        if non_zero_count1 > non_zero_count2:
            return report1
        elif non_zero_count2 > non_zero_count1:
            return report2
        else:
            # If equal, prefer the more recent filing
            return report1 if report1["filedAt"] >= report2["filedAt"] else report2

    def get_income_statement(self, symbol, limit=5, report_type="ALL", split_data=None):
        """
        Fetches and formats recent income statement data for a given symbol.
        Automatically adjusts for the latest stock split.
        Args:
            symbol (str): The stock ticker symbol.
            limit (int): The number of recent periods to retrieve.
            report_type (str): The type of report to filter by ("10-K", "10-Q", "ALL").
                               Defaults to "ALL".
            split_data (dict | list, optional): Pre-fetched split(s) to apply. If None, will fetch the latest split.
        Returns:
            list: A list of dictionaries with income statement data.
        """
        logger.info(f"[DEBUG] get_income_statement called for {symbol}")
        data = _get_financial_statement_data(
            symbol,
            "income_statement",
            limit,
            report_type,
            self.headers,
            self.get_cik_for_symbol,
            self.get_company_all_facts,  # Pass the instance method
            fetch_bytes=self._filing_fetcher,
        )
        logger.info(
            f"[DEBUG] _get_financial_statement_data returned {len(data) if data else 0} items"
        )
        logger.info(f"[DEBUG] Calling adjust_financials_for_latest_split for {symbol}")
        return self.adjust_financials_for_latest_split(
            data, symbol_or_cik=symbol, split=split_data
        )

    def get_balance_sheet(self, symbol, limit=5, report_type="ALL", split_data=None):
        """
        Fetches and formats recent balance sheet data for a given symbol.
        Automatically adjusts for the latest stock split.
        Args:
            symbol (str): The stock ticker symbol.
            limit (int): The number of recent periods to retrieve.
            report_type (str): The type of report to filter by ("10-K", "10-Q", "ALL").
                               Defaults to "ALL".
            split_data (dict | list, optional): Pre-fetched split(s) to apply. If None, will fetch the latest split.
        Returns:
            list: A list of dictionaries with balance sheet data.
        """
        logger.info(f"[DEBUG] get_balance_sheet called for {symbol}")
        data = _get_financial_statement_data(
            symbol,
            "balance_sheet",
            limit,
            report_type,
            self.headers,
            self.get_cik_for_symbol,
            self.get_company_all_facts,
            fetch_bytes=self._filing_fetcher,
        )
        logger.info(
            f"[DEBUG] _get_financial_statement_data returned {len(data) if data else 0} items"
        )
        logger.info(f"[DEBUG] Calling adjust_financials_for_latest_split for {symbol}")
        return self.adjust_financials_for_latest_split(
            data, symbol_or_cik=symbol, split=split_data
        )

    def get_cash_flow_statement(
        self, symbol, limit=5, report_type="ALL", split_data=None
    ):
        """
        Fetches and formats recent cash flow statement data for a given symbol.
        Automatically adjusts for the latest stock split.
        Args:
            symbol (str): The stock ticker symbol.
            limit (int): The number of recent periods to retrieve.
            report_type (str): The type of report to filter by ("10-K", "10-Q", "ALL").
                               Defaults to "ALL".
            split_data (dict | list, optional): Pre-fetched split(s) to apply. If None, will fetch the latest split.
        Returns:
            list: A list of dictionaries with cash flow statement data.
        """
        logger.info(f"[DEBUG] get_cash_flow_statement called for {symbol}")
        data = _get_financial_statement_data(
            symbol,
            "cash_flow",
            limit,
            report_type,
            self.headers,
            self.get_cik_for_symbol,
            self.get_company_all_facts,
            fetch_bytes=self._filing_fetcher,
        )
        logger.info(
            f"[DEBUG] _get_financial_statement_data returned {len(data) if data else 0} items"
        )
        logger.info(f"[DEBUG] Calling adjust_financials_for_latest_split for {symbol}")
        return self.adjust_financials_for_latest_split(
            data, symbol_or_cik=symbol, split=split_data
        )

    def find_stock_splits(self, symbol_or_cik, max_filings=50, max_workers=5):
        """
        Find stock split events for a company by parsing SEC filings, using threads for speed.
        Returns the most relevant/accurate split event (most recent by date, then earliest filing_date).
        """
        logger.info(f"[DEBUG] find_stock_splits called for {symbol_or_cik}")

        import requests
        import re
        from datetime import datetime, timedelta
        from concurrent.futures import ThreadPoolExecutor, as_completed

        # Step 1: Resolve CIK
        cik = symbol_or_cik
        if not cik.isdigit() or len(cik) != 10:
            logger.info(f"[DEBUG] Resolving CIK for {symbol_or_cik}")
            cik = self.get_cik_for_symbol(symbol_or_cik)
            if not cik:
                logger.info(f"[DEBUG] Could not find CIK for {symbol_or_cik}")
                print(f"Could not find CIK for {symbol_or_cik}")
                return None

        # Step 2: Get recent filings from SEC submissions endpoint
        submissions_url = f"https://data.sec.gov/submissions/CIK{cik}.json"
        headers = self.headers
        try:
            resp = requests.get(
                submissions_url, headers=headers, timeout=SEC_REQUEST_TIMEOUT_SECONDS
            )
            resp.raise_for_status()
            data = resp.json()
        except Exception as e:
            print(f"Error fetching submissions: {e}")
            return None

        # Step 3: Filter for relevant filings (last 5 years only)
        today = datetime.today()
        five_years_ago = today - timedelta(days=5 * 365)
        filings = data.get("filings", {}).get("recent", {})
        accession_numbers = filings.get("accessionNumber", [])
        forms = filings.get("form", [])
        filing_dates = filings.get("filingDate", [])

        # Only include filing types that actually announce or report EXECUTED stock splits
        relevant_forms = {
            "8-K",  # Immediate announcements of executed splits
            "10-K",  # Annual reports that may mention recent splits
            "10-Q",  # Quarterly reports that may mention recent splits
            # Removed DEF 14A, DEF 14C, 424B3, 424B4, 424B5 as they are unreliable
            # DEF 14A/C are proxy statements that may mention historical or proposed splits, not executed ones
            # 424B* are prospectus filings that are not reliable for split announcements
        }
        split_candidates = [
            (acc, form, date)
            for acc, form, date in zip(accession_numbers, forms, filing_dates)
            if form in relevant_forms and date >= five_years_ago.strftime("%Y-%m-%d")
        ][:max_filings]

        from .patterns import NUMBER_WORDS

        number_words = NUMBER_WORDS

        # Strong announcement keywords
        from .patterns import get_announcement_keywords

        announcement_keywords = get_announcement_keywords()

        def is_announcement_context(context):
            context_lower = context.lower()
            return any(word in context_lower for word in announcement_keywords)

        def _is_valid_split_context(context):
            """
            Additional validation for split context to catch more cases.
            This helps with announcements that might not use traditional announcement keywords.
            Only returns True for contexts that indicate EXECUTED stock splits.
            """
            context_lower = context.lower()

            # Check for execution/completion language (highest priority)
            from .patterns import get_execution_keywords

            execution_keywords = get_execution_keywords()
            if any(word in context_lower for word in execution_keywords):
                return True

            # Check for historical/proposed indicators (reject these)
            from .patterns import get_historical_indicators

            historical_indicators = get_historical_indicators()
            if any(indicator in context_lower for indicator in historical_indicators):
                return False

            # Check for dividend-related language (stock splits are often effected as dividends)
            dividend_keywords = ["dividend", "special dividend", "stock dividend"]
            if any(word in context_lower for word in dividend_keywords):
                return True

            # Check for specific execution date patterns (not just any date mention)
            execution_date_patterns = [
                r"effective\s+\w+\s+\d{1,2},\s+\d{4}",  # "effective July 1, 2022"
                r"record\s+date\s+of\s+\w+\s+\d{1,2},\s+\d{4}",  # "record date of July 1, 2022"
                r"ex-dividend\s+date\s+\w+\s+\d{1,2},\s+\d{4}",  # "ex-dividend date July 1, 2022"
                r"distribution\s+date\s+\w+\s+\d{1,2},\s+\d{4}",  # "distribution date July 1, 2022"
            ]
            for pattern in execution_date_patterns:
                if re.search(pattern, context_lower):
                    return True

            # Reject if it's just a mention without execution language
            return False

        # Use the stock splits module for adjustment
        from .patterns import FORM_PRIORITY

        form_priority = FORM_PRIORITY

        def process_filing(args):
            acc, form, date = args
            acc_nodash = acc.replace("-", "")
            txt_url = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{acc_nodash}/{acc}.txt"
            try:
                filing_text = requests.get(txt_url, headers=headers, timeout=10).text
            except Exception:
                return None

            # Look for split keywords and ratio
            if re.search(r"(stock|share) split", filing_text, re.IGNORECASE):
                ratio = None
                context_window = 60  # Increased context window for better detection
                found_context = None
                from .patterns import get_numeric_ratio_patterns

                ratio_patterns = get_numeric_ratio_patterns()
                for pat in ratio_patterns:
                    for match in re.finditer(pat, filing_text, re.IGNORECASE):
                        groups = match.groups()
                        num_str, denom_str = groups

                        # Handle hybrid patterns where first is numeric, second might be word
                        # Also handle reverse splits (one-for-X) and special dividends
                        try:
                            num = int(num_str)
                        except ValueError:
                            # Check if it's "one" for reverse splits
                            if num_str.lower() == "one":
                                num = 1
                            else:
                                continue

                        # Try to convert denominator to int, if it fails, try word lookup
                        try:
                            denom = int(denom_str)
                        except ValueError:
                            # It's a word, look it up in number_words
                            denom = number_words.get(denom_str.lower())
                            if not denom:
                                continue

                        logger.info(
                            f"[DEBUG] Pattern matched: {pat} -> {num_str}:{denom_str} = {num}:{denom}"
                        )

                        start, end = match.span()
                        context = filing_text[
                            max(0, start - context_window) : min(
                                len(filing_text), end + context_window
                            )
                        ]
                        if (
                            denom != 0
                            and 0 < num < 100
                            and 0 < denom < 100
                            and re.search(r"split", context, re.IGNORECASE)
                        ):
                            # More flexible context validation - check if it's a valid split context
                            if is_announcement_context(
                                context
                            ) or _is_valid_split_context(context):
                                ratio = num / denom
                                found_context = context
                                logger.info(
                                    f"[DEBUG] Found valid split ratio {num}:{denom} = {ratio} in filing {acc} for {symbol_or_cik}"
                                )
                                break
                    if ratio:
                        break

                # Word-based ratio patterns (e.g., 'six-for-one split')
                from .patterns import get_word_ratio_patterns

                word_ratio_patterns = get_word_ratio_patterns()
                for pat in word_ratio_patterns:
                    for match in re.finditer(pat, filing_text, re.IGNORECASE):
                        num_word, denom_word = match.groups()
                        num = number_words.get(num_word.lower())
                        denom = number_words.get(denom_word.lower())
                        start, end = match.span()
                        context = filing_text[
                            max(0, start - context_window) : min(
                                len(filing_text), end + context_window
                            )
                        ]
                        if (
                            num
                            and denom
                            and denom != 0
                            and 0 < num < 100
                            and 0 < denom < 100
                            and re.search(r"split", context, re.IGNORECASE)
                        ):
                            # More flexible context validation - check if it's a valid split context
                            if is_announcement_context(
                                context
                            ) or _is_valid_split_context(context):
                                ratio = num / denom
                                found_context = context
                                break
                    if ratio:
                        break

                # Try to extract date (look for Month DD, YYYY or MM/DD/YYYY)
                from .patterns import get_date_patterns

                date_patterns = get_date_patterns()
                date_match = re.search(
                    date_patterns["month_day_year"],
                    filing_text,
                )
                if date_match:
                    try:
                        split_date = datetime.strptime(
                            date_match.group(0), "%B %d, %Y"
                        ).strftime("%Y-%m-%d")
                    except Exception:
                        split_date = date
                else:
                    # Try alternative date formats
                    alt_date_match = re.search(date_patterns["mm_dd_yyyy"], filing_text)
                    if alt_date_match:
                        try:
                            month, day, year = alt_date_match.groups()
                            split_date = f"{year}-{month.zfill(2)}-{day.zfill(2)}"
                        except Exception:
                            split_date = date
                    else:
                        split_date = date

                if ratio:
                    return {
                        "date": split_date,
                        "ratio": ratio,
                        "filing": form,
                        "filing_date": date,
                        "accession": acc,
                        "type": "forward",
                        "context": found_context,
                    }
            return None
            return None

        splits = []
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [
                executor.submit(process_filing, args) for args in split_candidates
            ]
            for future in as_completed(futures):
                result = future.result()
                if result:
                    splits.append(result)

        # For each ratio, only keep the split with the earliest announcement date and best form
        best_split_for_ratio = {}
        best_form_for_ratio = {}
        for split in splits:
            ratio = split["ratio"]
            key = ratio
            pri = form_priority.get(split["filing"], 4)
            if key not in best_split_for_ratio:
                best_split_for_ratio[key] = (
                    split["date"],
                    pri,
                    split["filing_date"],
                    split,
                )
                best_form_for_ratio[key] = pri
            else:
                old_date, old_pri, old_filing_date, _ = best_split_for_ratio[key]
                # Prioritize earliest announcement date, then best form, then earliest filing date
                if (
                    split["date"] < old_date
                    or (split["date"] == old_date and pri < old_pri)
                    or (
                        split["date"] == old_date
                        and pri == old_pri
                        and split["filing_date"] < old_filing_date
                    )
                ):
                    best_split_for_ratio[key] = (
                        split["date"],
                        pri,
                        split["filing_date"],
                        split,
                    )
                    best_form_for_ratio[key] = pri
            if best_form_for_ratio[key] == 1:
                continue
        filtered_splits = [v[3] for v in best_split_for_ratio.values()]
        if not filtered_splits:
            logger.info(f"[DEBUG] No splits found for {symbol_or_cik}")
            return None

        # Return the split with the EARLIEST announcement date (not latest)
        # This is crucial for proper financial data adjustment
        #
        # Explanation of the logic:
        # 1. We want the EARLIEST announcement date because:
        #    - Financial data from dates BEFORE the split announcement should be adjusted
        #    - The 2021-12-31 financial record needs to be adjusted for a split announced in 2021
        #    - If we used the latest date (2023-06-02), the 2021 data wouldn't be adjusted
        #
        # 2. Among splits with the same announcement date, we prioritize:
        #    - 8-K filings (immediate announcements) over 10-K filings (annual reports)
        #    - Earlier filing dates when form types are the same
        #
        # 3. This ensures that when someone looks at 2021 financial data, it's properly
        #    adjusted for the stock split that was announced during that period
        #
        # IMPORTANT: For financial data adjustment, we use the FILING DATE, not the announcement date
        # because the filing date represents when the split information was actually made public
        # Sort splits by earliest announcement date, then form priority, then filing date
        filtered_splits.sort(
            key=lambda s: (
                s["date"],  # Earliest announcement date first
                form_priority.get(
                    s["filing"], 4
                ),  # Lower priority number first (8-K before 10-K)
                s["filing_date"],  # Earliest filing date first
            ),
            reverse=False,  # Changed from True to False to get earliest date
        )

        logger.info(
            f"[DEBUG] Selected split: ratio={filtered_splits[0]['ratio']}, announcement_date={filtered_splits[0]['date']}, filing_date={filtered_splits[0]['filing_date']}, form={filtered_splits[0]['filing']}"
        )
        return filtered_splits[0]

    def _get_latest_split(self, symbol_or_cik):
        """
        Returns the latest split for the symbol, using cache if available.
        """
        logger.info(f"[DEBUG] _get_latest_split called for {symbol_or_cik}")

        if symbol_or_cik in self._latest_split_cache:
            logger.info(
                f"[DEBUG] Found {symbol_or_cik} in cache: {self._latest_split_cache[symbol_or_cik]}"
            )
            return self._latest_split_cache[symbol_or_cik]

        logger.info(f"[DEBUG] {symbol_or_cik} not in cache, calling StockSplitDetector")

        try:
            # Use the StockSplitDetector class for better decimal ratio support
            from .stock_splits import StockSplitDetector

            detector = StockSplitDetector(self.headers)
            split = detector.find_stock_splits(symbol_or_cik)
            logger.info(f"[DEBUG] StockSplitDetector returned: {split}")
        except ImportError:
            logger.warning(
                "[DEBUG] StockSplitDetector not available, falling back to legacy method"
            )
            split = self.find_stock_splits(symbol_or_cik)
            logger.info(f"[DEBUG] Legacy find_stock_splits returned: {split}")
        except Exception as e:
            logger.error(
                f"[DEBUG] Error using StockSplitDetector: {e}, falling back to legacy method"
            )
            split = self.find_stock_splits(symbol_or_cik)
            logger.info(f"[DEBUG] Legacy find_stock_splits returned: {split}")

        self._latest_split_cache[symbol_or_cik] = split
        return split

    def adjust_financials_for_latest_split(self, data, symbol_or_cik=None, split=None):
        """
        Adjusts financial data for the latest stock split. Only data prior to the split date is adjusted.
        Args:
            data (list): List of financial data dicts (e.g., from get_income_statement).
            symbol_or_cik (str, optional): Symbol or CIK. Required if split is not provided.
            split (dict | list, optional): One split dict as returned by find_stock_splits, or
                a list of them (all are applied cumulatively). If not provided, the latest split is fetched.
        Returns:
            list: Adjusted data.
        """
        logger.info(
            f"[DEBUG] adjust_financials_for_latest_split called with data length: {len(data) if data else 0}"
        )
        logger.info(f"[DEBUG] symbol_or_cik: {symbol_or_cik}")
        logger.info(f"[DEBUG] split provided: {split is not None}")

        if not data:
            logger.info("[DEBUG] No data provided, returning empty data")
            return data

        if not split:
            logger.info("[DEBUG] No split provided, checking symbol_or_cik")
            if not symbol_or_cik:
                logger.info(
                    "[DEBUG] No symbol_or_cik provided, returning unadjusted data"
                )
                return data
            logger.info(f"[DEBUG] Calling _get_latest_split for {symbol_or_cik}")
            split = self._get_latest_split(symbol_or_cik)
            logger.info(f"[DEBUG] _get_latest_split returned: {split}")

        splits = split if isinstance(split, list) else [split]
        splits = [
            s for s in splits if isinstance(s, dict) and "ratio" in s and "date" in s
        ]
        if not splits:
            logger.info(f"[DEBUG] Invalid split data: {split}")
            return data

        # Use the stock splits module for adjustment
        from .stock_splits import StockSplitDetector

        detector = StockSplitDetector(self.headers)
        return detector.adjust_financials_for_splits(data, splits)

    def get_stock_splits(
        self, symbol_or_cik: str, max_filings: int = 50, max_workers: int = 5
    ) -> Optional[Dict[str, Any]]:
        """
        Get stock split information for a company.

        Args:
            symbol_or_cik: Company symbol or CIK
            max_filings: Maximum number of filings to analyze
            max_workers: Number of worker threads for parallel processing

        Returns:
            Stock split information dict or None if no splits found
        """
        try:
            from .stock_splits import StockSplitDetector

            # Create stock split detector instance
            detector = StockSplitDetector(self.headers)

            # Find stock splits
            split_info = detector.find_stock_splits(
                symbol_or_cik, max_filings, max_workers
            )

            if split_info:
                logger.info(
                    f"[DEBUG] Found stock split for {symbol_or_cik}: {split_info}"
                )
            else:
                logger.info(f"[DEBUG] No stock split found for {symbol_or_cik}")

            return split_info

        except ImportError:
            logger.warning(
                "[DEBUG] Stock split module not available, falling back to legacy method"
            )
            return self.find_stock_splits(symbol_or_cik, max_filings, max_workers)
        except Exception as e:
            logger.error(f"[DEBUG] Error getting stock splits: {e}")
            return None

    def get_all_stock_splits(
        self, symbol_or_cik: str, max_filings: int = 50, max_workers: int = 5
    ) -> List[Dict[str, Any]]:
        """
        Get all stock split events for a company.

        Args:
            symbol_or_cik: Company symbol or CIK
            max_filings: Maximum number of filings to analyze
            max_workers: Number of worker threads for parallel processing

        Returns:
            List of stock split information dicts
        """
        try:
            from .stock_splits import StockSplitDetector

            # Create stock split detector instance
            detector = StockSplitDetector(self.headers)

            # Find all stock splits
            all_splits = detector.get_all_stock_splits(
                symbol_or_cik, max_filings, max_workers
            )

            if all_splits:
                logger.info(
                    f"[DEBUG] Found {len(all_splits)} stock splits for {symbol_or_cik}"
                )
            else:
                logger.info(f"[DEBUG] No stock splits found for {symbol_or_cik}")

            return all_splits

        except ImportError:
            logger.warning(
                "[DEBUG] Stock split module not available, falling back to legacy method"
            )
            # Legacy fallback - return single split as list
            split_info = self.find_stock_splits(symbol_or_cik, max_filings, max_workers)
            return [split_info] if split_info else []
        except Exception as e:
            logger.error(f"[DEBUG] Error getting all stock splits: {e}")
            return []
