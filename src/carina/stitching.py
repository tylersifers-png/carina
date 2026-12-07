"""Stitch one daily price series from several sources, kept apart until this step.

Generic and source-agnostic, so it can move to Carina unchanged: nothing here names a
provider, an index or a strategy.

Inputs, all plain tables:

- ``bars``: ``series``, ``source``, ``session_date`` and ``close`` as traded
  (unadjusted). Each source keeps its own raw bars.
- ``events``: ``series``, ``source``, ``session_date`` (the ex-date), ``kind``
  (``split``, ``dividend`` or ``distribution``) and ``value``: for a split the ratio of
  new shares to old (2.0 for two-for-one); for a dividend the cash amount per share as
  paid on that date; for a distribution the value per share of property other than cash
  (a spun-off company's shares at their ex-date close). Each source keeps its own events.
  A distribution counts in the price return as well as the total return, as a price
  index keeps a spin-off's value; a cash dividend counts only in the total return.
- ``assignments``: ``series``, ``source``, ``start_session`` and ``end_session``
  (inclusive). This is the decision: which source supplies which sessions. Ranges of
  one series must not overlap.

The output is one row per assigned session that has a bar:

- the raw close and the source it came from;
- the session's events, taken from the source assigned to that session (one merged
  event list per series);
- ``price_return`` and ``total_return``. The previous close comes from the same source
  when it has a bar for the previous session, so two sources' price levels are never
  mixed; when it does not, the stitched previous close is used and
  ``cross_source_return`` is set;
- ``split_adjusted_close`` (divided by every later split in the merged list) and
  ``adjusted_close`` (the total-return series scaled to end at the last raw close).

Because adjustment runs over the merged list for the whole stitched series, a split or
dividend in a later range adjusts the earlier ranges from other sources too.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

BAR_COLUMNS = ["series", "source", "session_date", "close"]
EVENT_COLUMNS = ["series", "source", "session_date", "kind", "value"]
ASSIGNMENT_COLUMNS = ["series", "source", "start_session", "end_session"]
KINDS = {"split", "dividend", "distribution"}
OUTPUT_COLUMNS = ["series", "session_date", "source", "close", "split_ratio", "dividend", "distribution", "price_return",
                  "total_return", "cross_source_return", "split_adjusted_close", "adjusted_close"]


class StitchError(ValueError):
    pass


def check_inputs(bars: pd.DataFrame, events: pd.DataFrame, assignments: pd.DataFrame) -> None:
    for name, frame, columns in (("bars", bars, BAR_COLUMNS), ("events", events, EVENT_COLUMNS), ("assignments", assignments, ASSIGNMENT_COLUMNS)):
        missing = set(columns) - set(frame.columns)
        if missing:
            raise StitchError(f"{name} lacks columns: {sorted(missing)}")
    if bars.duplicated(["series", "source", "session_date"]).any():
        raise StitchError("A source has two bars for one session")
    close = pd.to_numeric(bars.close, errors="coerce")
    if not (np.isfinite(close) & (close > 0)).all():
        raise StitchError("Every close must be a positive number")
    if not set(events.kind) <= KINDS:
        raise StitchError("Event kinds must be split, dividend or distribution")
    value = pd.to_numeric(events.value, errors="coerce")
    if not np.isfinite(value).all() or (value[events.kind.eq("split")] <= 0).any() or (value[events.kind.ne("split")] < 0).any():
        raise StitchError("Split ratios must be positive, and dividends and distributions not negative")
    if events.duplicated(["series", "source", "session_date", "kind"]).any():
        raise StitchError("A source has two events of one kind on one session; add them up first")
    if (assignments.start_session > assignments.end_session).any():
        raise StitchError("An assignment ends before it starts")
    for series, group in assignments.sort_values("start_session").groupby("series"):
        if (group.start_session.to_numpy()[1:] <= group.end_session.to_numpy()[:-1]).any():
            raise StitchError(f"Assignments of {series} overlap")


def assigned_source(assignments: pd.DataFrame, series: pd.Series, sessions: pd.Series) -> pd.Series:
    """The assigned source for each (series, session), or empty where none is assigned."""
    out = pd.Series("", index=series.index, dtype=object)
    for row in assignments.itertuples(index=False):
        out[(series == row.series) & (sessions >= row.start_session) & (sessions <= row.end_session)] = row.source
    return out


def merged_events(events: pd.DataFrame, assignments: pd.DataFrame) -> pd.DataFrame:
    """Each series' events, each taken from the source assigned to its session."""
    events = events[EVENT_COLUMNS]
    keep = assigned_source(assignments, events.series, events.session_date).eq(events.source)
    return events[keep].sort_values(["series", "session_date", "kind"]).reset_index(drop=True)


def stitch(bars: pd.DataFrame, events: pd.DataFrame, assignments: pd.DataFrame) -> pd.DataFrame:
    """The stitched series; see the module docstring."""
    check_inputs(bars, events, assignments)
    bars = bars[BAR_COLUMNS].astype({"close": "float64"})
    events = events[EVENT_COLUMNS].astype({"value": "float64"})
    chosen = bars[assigned_source(assignments, bars.series, bars.session_date).eq(bars.source)]
    merged = merged_events(events, assignments)
    pieces = []
    for series, rows in chosen.groupby("series", sort=True):
        rows = rows.sort_values("session_date").reset_index(drop=True)
        own = merged[merged.series.eq(series)]
        ratio = own[own.kind.eq("split")].set_index("session_date").value
        cash = own[own.kind.eq("dividend")].set_index("session_date").value
        other = own[own.kind.eq("distribution")].set_index("session_date").value
        r = rows.session_date.map(ratio).fillna(1.0).to_numpy()
        d = rows.session_date.map(cash).fillna(0.0).to_numpy()
        v = rows.session_date.map(other).fillna(0.0).to_numpy()
        close = rows.close.to_numpy()
        # The previous close: the same source's bar for the previous stitched session if it has one.
        previous_session = rows.session_date.shift(1)
        same = bars.set_index(["series", "source", "session_date"]).close
        keys = list(zip([series] * len(rows), rows.source, previous_session.fillna("")))
        own_previous = same.reindex(keys).to_numpy()
        stitched_previous = np.r_[np.nan, close[:-1]]
        cross = np.isnan(own_previous) & ~np.isnan(stitched_previous)
        prev = np.where(np.isnan(own_previous), stitched_previous, own_previous)
        price_return = r * (close + v) / prev - 1.0
        total_return = r * (close + v + d) / prev - 1.0
        # Splits strictly after each session, in the merged list.
        later_splits = np.r_[np.cumprod(r[::-1])[::-1][1:], 1.0]
        growth = np.cumprod(np.where(np.isnan(total_return), 1.0, 1.0 + total_return))
        adjusted = close[-1] * growth / growth[-1]
        pieces.append(pd.DataFrame(dict(
            series=series, session_date=rows.session_date, source=rows.source, close=close, split_ratio=r, dividend=d,
            distribution=v, price_return=price_return, total_return=total_return, cross_source_return=cross,
            split_adjusted_close=close / later_splits, adjusted_close=adjusted,
        )))
    if not pieces:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)
    return pd.concat(pieces, ignore_index=True)[OUTPUT_COLUMNS]


def source_returns(bars: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """Each source on its own: the stitched output with every session assigned to it."""
    spans = bars.groupby(["series", "source"]).session_date.agg(["min", "max"]).reset_index()
    out = []
    for row in spans.itertuples(index=False):
        assignment = pd.DataFrame([dict(series=row.series, source=row.source, start_session=row.min, end_session=row.max)])
        sub_bars = bars[bars.series.eq(row.series) & bars.source.eq(row.source)]
        sub_events = events[events.series.eq(row.series) & events.source.eq(row.source)]
        out.append(stitch(sub_bars, sub_events, assignment))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=OUTPUT_COLUMNS)
