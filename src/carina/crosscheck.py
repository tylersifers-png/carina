"""Compare the Yahoo daily bars with the Alpaca reference dataset and report where they differ.

This is a report, not a check that can stop anything: it reads the staged company and
index datasets and ``staged/reference/alpaca`` in place, changes none of them, and
writes one JSON file where the caller says.

What is compared, per symbol in both:

- **bars**, from the reference's first session: the session exists in both; Close;
  Open, High and Low; Volume; and the daily total return. Yahoo's prices are
  split-adjusted, so the reference's are divided by the splits *Yahoo* records after
  that session; a split the two disagree on is then one SPLIT finding instead of a
  price finding on every earlier session. For the same reason Yahoo's total return
  (from its adjusted close) is compared with the return of the reference's closes over
  Yahoo's own dividends: it checks the adjusted close, and the dividends are checked
  on their own;
- **corporate actions**, from the reference's first action date: each split (date and
  ratio) and each cash dividend (ex-date and split-adjusted amount) in either source.
  The reference keys actions by the ticker in use when they happened, so for a
  symbol that took its ticker by a rename, actions are compared only from the rename.

A difference beyond its tolerance is a finding. Session coverage, Close, total
return, splits and dividends are ``review`` findings; Open, High, Low and Volume, which
legitimately differ with how each provider treats trade conditions, are ``report``.
The tolerances are the caller's decision: the ``cross_source`` section of
``thresholds.json``. Its optional ``review_from`` date also makes the market review
raise a ``SOURCE_DISAGREEMENT`` flag for each review finding on or after that date
(see ``market_quality``); the report itself covers all history either way.

    carina crosscheck alpaca --out FILE
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from datetime import date

from carina import alpaca, common, dataset, index, settings

SCHEMA = "carina-crosscheck-1.0"
COMPANY = "staged/company"
TOLERANCES = {"close_relative", "close_absolute", "total_return", "price_relative", "volume_relative",
              "dividend_relative", "dividend_absolute"}
REVIEW = ("SESSION_COVERAGE", "CLOSE", "TOTAL_RETURN", "SPLIT", "DIVIDEND")
REPORT = ("OPEN", "HIGH", "LOW", "VOLUME")
PRIMARY = ["symbol", "session_date", "Open", "High", "Low", "Close", "Adj Close", "Volume", "Dividends", "Stock Splits"]
REVIEW_FROM = "review_from"
SPLITS = {"forward_splits", "reverse_splits"}
NO_RENAME = ""


def tolerances(content: dict | None = None) -> dict:
    found = dict(settings.thresholds("cross_source") if content is None else content)
    review_from = found.pop(REVIEW_FROM, None)
    if set(found) != TOLERANCES or any(not isinstance(v, (int, float)) or isinstance(v, bool) or v < 0 for v in found.values()):
        raise ValueError("thresholds.json cross_source needs non-negative: " + ", ".join(sorted(TOLERANCES)))
    if review_from is not None:
        try:
            valid = date.fromisoformat(review_from).isoformat() == review_from
        except (TypeError, ValueError):
            valid = False
        if not valid:
            raise ValueError("thresholds.json cross_source review_from must be a date (YYYY-MM-DD)")
        found[REVIEW_FROM] = review_from
    return found


def configured() -> dict | None:
    """The ``cross_source`` tolerances, or None when ``thresholds.json`` has none."""
    section = settings.load("thresholds.json").get("cross_source")
    return None if section is None else tolerances(section)


def reference(root) -> dict | None:
    """The verified Alpaca reference under ``root`` (current values), or None if there is none."""
    root = Path(root).resolve()
    if not (root / alpaca.STAGED / dataset.MANIFEST).is_file():
        return None
    manifest = alpaca.verify(root)
    bars, actions = alpaca.current(root)
    return dict(bars=bars, actions=actions, config=manifest["config"], symbols=sorted(set(manifest["symbols"])),
                through=manifest["through"], manifest_sha256=dataset.manifest_digest(root / alpaca.STAGED))


def against(prim: pd.DataFrame, ref: dict, limits: dict) -> tuple[list[dict], dict, dict]:
    """Findings, values compared per check, and the window, for primary bars against a reference."""
    config = ref["config"]
    end = min(prim.session_date.max(), ref["through"])
    window = dict(bars_start=config["bars_start"], actions_start=config["corporate_actions_start"], end=end)
    findings, compared = compare(prim, ref["bars"], ref["actions"], limits, **window)
    return findings, compared, window


# --- Inputs -------------------------------------------------------------------------


def primary(root: Path, symbols: list[str], start: str) -> pd.DataFrame:
    """Yahoo bars from ``start``: listed benchmarks from the index dataset, the rest from the company dataset."""
    held = index.current(root)
    from_index = sorted(set(held.symbol) & set(symbols))
    bars = dataset.read_table(root / COMPANY, "daily_bars", columns=PRIMARY,
                              filters=[("symbol", "in", sorted(set(symbols) - set(from_index))), ("session_date", ">=", start)])
    frames = [bars.assign(dataset="company")]
    if from_index:
        frames.append(held[held.symbol.isin(from_index) & held.session_date.ge(start)][PRIMARY].assign(dataset="index"))
    out = pd.concat(frames, ignore_index=True)
    out["symbol"], out["session_date"] = out.symbol.astype(str), out.session_date.astype(str)
    return out.sort_values(["symbol", "session_date"]).reset_index(drop=True)


def split_events(actions: pd.DataFrame) -> pd.DataFrame:
    """The reference's splits: symbol, ex-date and ratio (new shares per old share)."""
    rows = []
    for _, action in actions[actions.action_type.isin(SPLITS)].iterrows():
        detail = json.loads(action.detail)
        rows.append(dict(symbol=action.symbol, session_date=action.ex_date, ratio=float(detail["new_rate"]) / float(detail["old_rate"])))
    return pd.DataFrame(rows, columns=["symbol", "session_date", "ratio"])


def dividend_events(actions: pd.DataFrame) -> pd.DataFrame:
    """The reference's cash dividends per symbol and ex-date (a regular and a special one on the same day add up)."""
    rows = []
    for _, action in actions[actions.action_type.eq("cash_dividends")].iterrows():
        rows.append(dict(symbol=action.symbol, session_date=action.ex_date, rate=float(json.loads(action.detail)["rate"])))
    frame = pd.DataFrame(rows, columns=["symbol", "session_date", "rate"])
    return frame.groupby(["symbol", "session_date"], as_index=False).rate.sum()


def renamed(actions: pd.DataFrame) -> dict[str, str]:
    """Per symbol, the date of the latest rename that gave it its ticker (a change of CUSIP alone is not one).

    Before that date the reference's actions under the ticker belong to another
    security or are missing, because they are keyed by the old ticker.
    """
    found: dict[str, str] = {}
    for _, action in actions[actions.action_type.eq("name_changes")].iterrows():
        detail = json.loads(action.detail)
        if detail.get("new_symbol") != detail.get("old_symbol") and alpaca.provider_symbol(action.symbol) == detail.get("new_symbol"):
            found[action.symbol] = max(found.get(action.symbol, NO_RENAME), detail["process_date"])
    return found


def spin_offs(actions: pd.DataFrame) -> set[tuple[str, str]]:
    """(symbol, ex-date) of each spin-off the reference records for a symbol as the parent."""
    found = set()
    for _, action in actions[actions.action_type.eq("spin_offs")].iterrows():
        detail = json.loads(action.detail)
        if detail.get("source_symbol") == alpaca.provider_symbol(action.symbol):
            found.add((action.symbol, action.ex_date))
    return found


def later_split_factor(splits: pd.DataFrame, symbols: pd.Series, dates: pd.Series) -> np.ndarray:
    """For each (symbol, date): the product of the ratios of splits after that date."""
    factor = np.ones(len(symbols))
    for _, split in splits.iterrows():
        factor[((symbols == split.symbol) & (dates < split.session_date)).to_numpy()] *= split.ratio
    return factor


# --- Comparison ---------------------------------------------------------------------


def _finding(check, row, primary_value, reference_value, difference, **detail):
    severity = "review" if check in REVIEW else "report"
    clean = lambda v: None if v is None or (isinstance(v, float) and not np.isfinite(v)) else (round(float(v), 8) if isinstance(v, (float, np.floating, int, np.integer)) and not isinstance(v, bool) else v)
    source = row.get("dataset")
    return dict(check=check, severity=severity, dataset=source if isinstance(source, str) else "", symbol=row["symbol"], session_date=row["session_date"],
                primary=clean(primary_value), reference=clean(reference_value), difference=clean(difference),
                **{k: clean(v) for k, v in detail.items()})


def compare(prim: pd.DataFrame, bars: pd.DataFrame, actions: pd.DataFrame, limits: dict, *, bars_start: str, actions_start: str, end: str) -> tuple[list[dict], dict]:
    """Findings, and per check how many values were compared."""
    findings, compared = [], {check: 0 for check in (*REVIEW, *REPORT)}
    splits, dividends, renames, spun = split_events(actions), dividend_events(actions), renamed(actions), spin_offs(actions)
    prim = prim[prim.session_date.le(end)]
    p_events = prim[prim["Stock Splits"] > 0].rename(columns={"Stock Splits": "ratio"})[["symbol", "session_date", "ratio"]]
    ref = bars[bars.session_date.le(end)][["symbol", "session_date", "open", "high", "low", "close", "volume"]]

    # Bars, inside the range both sources cover for each symbol.
    p = prim[prim.session_date.ge(bars_start)]
    ranges = pd.concat([p.groupby("symbol").session_date.agg(["min", "max"]), ref.groupby("symbol").session_date.agg(["min", "max"])], axis=1, keys=["p", "r"]).dropna()
    lo = ranges[[("p", "min"), ("r", "min")]].max(axis=1)
    hi = ranges[[("p", "max"), ("r", "max")]].min(axis=1)
    m = p.merge(ref, on=["symbol", "session_date"], how="outer", indicator=True)
    m = m[m.symbol.isin(ranges.index)]
    m = m[(m.session_date >= m.symbol.map(lo)) & (m.session_date <= m.symbol.map(hi))].sort_values(["symbol", "session_date"]).reset_index(drop=True)
    compared["SESSION_COVERAGE"] = len(m)
    for _, row in m[m._merge != "both"].iterrows():
        findings.append(_finding("SESSION_COVERAGE", row, row._merge == "left_only", row._merge == "right_only", None,
                                 detail="only in the primary" if row._merge == "left_only" else "only in the reference"))
    both = m[m._merge == "both"].copy()
    factor = later_split_factor(p_events, both.symbol, both.session_date)
    for name in ("open", "high", "low", "close"):
        both[name + "_adj"] = both[name] / factor
    both["volume_adj"] = both.volume * factor

    close_diff = (both.Close - both.close_adj).abs()
    close_limit = np.maximum(limits["close_relative"] * both.close_adj, limits["close_absolute"])
    compared["CLOSE"] = len(both)
    for _, row in both[close_diff > close_limit].iterrows():
        findings.append(_finding("CLOSE", row, row.Close, row.close_adj, row.Close - row.close_adj))
    for check, left, right in (("OPEN", "Open", "open_adj"), ("HIGH", "High", "high_adj"), ("LOW", "Low", "low_adj")):
        relative = (both[left] - both[right]).abs() / both[right]
        compared[check] = len(both)
        for _, row in both[relative > limits["price_relative"]].iterrows():
            findings.append(_finding(check, row, row[left], row[right], row[left] - row[right]))
    volume = (both.Volume - both.volume_adj).abs() / both.volume_adj.where(both.volume_adj > 0)
    volume = volume.where(both.volume_adj > 0, np.where(both.Volume > 0, np.inf, 0.0))
    compared["VOLUME"] = len(both)
    for _, row in both[volume > limits["volume_relative"]].iterrows():
        findings.append(_finding("VOLUME", row, row.Volume, row.volume_adj, row.Volume - row.volume_adj))

    # Total return between consecutive sessions present in both. Yahoo adjusts history by
    # (1 - dividend / prior close), so its return over an ex-date is close / (prior close -
    # dividend), all split-adjusted.
    previous = both.groupby("symbol").shift(1)
    consecutive = previous.session_date.notna()
    r_primary = both["Adj Close"] / previous["Adj Close"] - 1
    r_reference = both.close_adj / (previous.close_adj - both.Dividends.fillna(0.0)) - 1
    gap = (r_primary - r_reference).abs()
    compared["TOTAL_RETURN"] = int(consecutive.sum())
    for i in both.index[consecutive & (gap > limits["total_return"])]:
        row = both.loc[i]
        findings.append(_finding("TOTAL_RETURN", row, r_primary[i], r_reference[i], r_primary[i] - r_reference[i],
                                 dividend=row.Dividends if row.Dividends > 0 else None))

    # Corporate actions, from the reference's first action date (or the symbol's rename) to
    # the last session both cover.
    covered = prim.groupby("symbol").session_date.agg(["min", "max"])
    covered = covered[covered.index.isin(set(ref.symbol))]
    covered["from"] = [max(low, actions_start, renames.get(symbol, NO_RENAME)) for symbol, low in covered["min"].items()]
    within = lambda frame: frame[frame.symbol.isin(covered.index)
                                 & (frame.session_date >= frame.symbol.map(covered["from"]))
                                 & (frame.session_date <= frame.symbol.map(covered["max"]))]
    p_splits = within(prim[prim["Stock Splits"] > 0][["dataset", "symbol", "session_date", "Stock Splits"]])
    r_splits = within(splits)
    s = p_splits.merge(r_splits, on=["symbol", "session_date"], how="outer", indicator=True)
    compared["SPLIT"] = len(s)
    for _, row in s.iterrows():
        if row._merge != "both" or abs(row["Stock Splits"] - row.ratio) > 1e-6:
            detail = {"left_only": "only in the primary", "right_only": "only in the reference"}.get(row._merge, "ratios differ")
            if row._merge == "left_only" and (row.symbol, row.session_date) in spun:
                detail = "only in the primary; the reference records a spin-off that day"
            findings.append(_finding("SPLIT", row, row["Stock Splits"], row.ratio, None, detail=detail))

    p_div = within(prim[prim.Dividends > 0][["dataset", "symbol", "session_date", "Dividends"]])
    r_div = within(dividends).copy()
    r_div["amount"] = r_div.rate / later_split_factor(p_events, r_div.symbol, r_div.session_date)
    d = p_div.merge(r_div, on=["symbol", "session_date"], how="outer", indicator=True)
    compared["DIVIDEND"] = len(d)
    for _, row in d.iterrows():
        limit = max(limits["dividend_relative"] * (row.amount if row._merge == "both" else 0), limits["dividend_absolute"])
        if row._merge != "both" or abs(row.Dividends - row.amount) > limit:
            both_sides = row._merge == "both"
            findings.append(_finding("DIVIDEND", row, row.Dividends, row.amount, row.Dividends - row.amount if both_sides else None,
                                     detail={"left_only": "only in the primary", "right_only": "only in the reference"}.get(row._merge, "amounts differ"),
                                     ratio=row.amount / row.Dividends if both_sides and row.Dividends else None))
    order = {check: i for i, check in enumerate((*REVIEW, *REPORT))}
    findings.sort(key=lambda f: (order[f["check"]], f["symbol"], f["session_date"]))
    return findings, compared


# --- Report -------------------------------------------------------------------------


def report(root=None) -> dict:
    root = Path(root or settings.data()).resolve()
    limits = tolerances()
    ref = reference(root)
    if ref is None:
        raise ValueError("No Alpaca reference dataset: run `carina alpaca capture` first")
    config = ref["config"]
    prim = primary(root, ref["symbols"], min(config["bars_start"], config["corporate_actions_start"]))
    findings, compared, window = against(prim, ref, limits)
    counts = {check: dict(compared=compared[check], findings=sum(f["check"] == check for f in findings)) for check in compared}
    return dict(
        schema=SCHEMA,
        built_at=common.now(),
        code_commit=common.code_version(),
        reference="alpaca",
        inputs={
            "company_manifest_sha256": dataset.manifest_digest(root / COMPANY),
            "index_manifest_sha256": dataset.manifest_digest(root / index.STAGED),
            "reference_manifest_sha256": ref["manifest_sha256"],
        },
        window=window,
        tolerances=limits,
        symbols=len(ref["symbols"]),
        counts=counts,
        review_findings=sum(f["severity"] == "review" for f in findings),
        report_findings=sum(f["severity"] == "report" for f in findings),
        findings=findings,
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="carina crosscheck", description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="reference", required=True)
    run = sub.add_parser("alpaca", help="compare the Yahoo bars with the Alpaca reference dataset")
    run.add_argument("--out", required=True, help="JSON file to write, replacing any earlier report")
    args = parser.parse_args(argv)
    result = report(settings.data())
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    temporary = out.with_name(out.name + ".tmp")
    temporary.write_bytes(common.encoded(result))
    temporary.replace(out)
    print("CROSSCHECK=" + json.dumps(dict(window=result["window"], review=result["review_findings"], report=result["report_findings"],
                                          counts={k: v["findings"] for k, v in result["counts"].items()}), sort_keys=True))
    return 0
