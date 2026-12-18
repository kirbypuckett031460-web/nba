from __future__ import annotations

from datetime import date, datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from .performance import _canonical_team, _canonicalizer, _results_for_season, _season_for_date, _season_start


def _record_payload(wins: int, losses: int, pushes: int = 0) -> dict[str, Any]:
    decisions = wins + losses
    pct = round((wins / decisions) * 100.0, 1) if decisions > 0 else 0.0
    record = f"{wins}-{losses}-{pushes}" if pushes > 0 else f"{wins}-{losses}"
    return {
        "record": record,
        "wins": wins,
        "losses": losses,
        "pushes": pushes,
        "pct": pct,
        "sample_size": wins + losses + pushes,
    }


def _window_mask(series: pd.Series, start_date: date, end_date: date) -> pd.Series:
    return (series >= start_date) & (series <= end_date)


def _moneyline_window_stats(df: pd.DataFrame, start_date: date, end_date: date) -> dict[str, Any]:
    if df.empty:
        return _record_payload(0, 0, 0)
    window = df[_window_mask(df["game_date_et"], start_date, end_date)].copy()
    if window.empty:
        return _record_payload(0, 0, 0)
    wins = int(window["ml_win"].sum())
    losses = int((~window["ml_win"]).sum())
    return _record_payload(wins, losses, 0)


def _totals_window_stats(df: pd.DataFrame, start_date: date, end_date: date) -> dict[str, Any]:
    if df.empty:
        return _record_payload(0, 0, 0)
    window = df[_window_mask(df["game_date_et"], start_date, end_date)].copy()
    if window.empty:
        return _record_payload(0, 0, 0)
    wins = int(window["tot_win"].sum())
    losses = int(window["tot_loss"].sum())
    pushes = int(window["tot_push"].sum())
    return _record_payload(wins, losses, pushes)


def _daily_trend(ml_df: pd.DataFrame, tot_df: pd.DataFrame, days: int, end_date: date) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for delta in range(days - 1, -1, -1):
        d = end_date - timedelta(days=delta)
        ml_stats = _moneyline_window_stats(ml_df, d, d)
        tot_stats = _totals_window_stats(tot_df, d, d)
        if ml_stats["sample_size"] == 0 and tot_stats["sample_size"] == 0:
            continue
        out.append(
            {
                "date": d.isoformat(),
                "moneyline": ml_stats,
                "totals": tot_stats,
            }
        )
    return out


def _totals_side_split(df: pd.DataFrame, start_date: date, end_date: date) -> dict[str, Any]:
    if df.empty:
        return {"Over": _record_payload(0, 0, 0), "Under": _record_payload(0, 0, 0)}
    window = df[_window_mask(df["game_date_et"], start_date, end_date)].copy()
    out: dict[str, Any] = {}
    for side in ["Over", "Under"]:
        side_df = window[window["total_pick"] == side].copy()
        wins = int(side_df["tot_win"].sum())
        losses = int(side_df["tot_loss"].sum())
        pushes = int(side_df["tot_push"].sum())
        out[side] = _record_payload(wins, losses, pushes)
    return out


def _totals_line_buckets(df: pd.DataFrame, start_date: date, end_date: date) -> list[dict[str, Any]]:
    if df.empty:
        return []
    window = df[_window_mask(df["game_date_et"], start_date, end_date)].copy()
    if window.empty:
        return []
    bins = [0, 220, 230, 240, 1000]
    labels = ["<220", "220-229.5", "230-239.5", "240+"]
    window["line_bucket"] = pd.cut(window["total_line"], bins=bins, labels=labels, right=False)
    out: list[dict[str, Any]] = []
    for label in labels:
        bucket = window[window["line_bucket"] == label]
        if bucket.empty:
            continue
        wins = int(bucket["tot_win"].sum())
        losses = int(bucket["tot_loss"].sum())
        pushes = int(bucket["tot_push"].sum())
        payload = _record_payload(wins, losses, pushes)
        payload["bucket"] = label
        out.append(payload)
    return out


def _totals_projection_contradictions(df: pd.DataFrame, start_date: date, end_date: date) -> dict[str, Any] | None:
    needed_cols = {"model_projected_total", "total_line", "total_pick"}
    if not needed_cols.issubset(set(df.columns)):
        return None
    window = df[_window_mask(df["game_date_et"], start_date, end_date)].copy()
    if window.empty:
        return None
    window["model_projected_total"] = pd.to_numeric(window["model_projected_total"], errors="coerce")
    window["total_line"] = pd.to_numeric(window["total_line"], errors="coerce")
    window = window[pd.notna(window["model_projected_total"]) & pd.notna(window["total_line"])].copy()
    if window.empty:
        return None
    gap = window["model_projected_total"] - window["total_line"]
    contradictions = ((gap > 0) & (window["total_pick"] == "Under")) | ((gap < 0) & (window["total_pick"] == "Over"))
    return {
        "count": int(contradictions.sum()),
        "sample_size": int(len(window)),
        "pct": round(float(contradictions.mean()) * 100.0, 1),
    }


def _opportunity_notes(
    totals_ytd: dict[str, Any],
    totals_side_ytd: dict[str, Any],
    line_buckets_ytd: list[dict[str, Any]],
    contradiction_stats: dict[str, Any] | None,
) -> list[str]:
    notes: list[str] = []
    ytd_pct = float(totals_ytd.get("pct", 0.0))
    if ytd_pct < 52.0:
        notes.append(
            "Totals YTD is near break-even; continue tightening pick selection in weaker market segments."
        )

    over = totals_side_ytd.get("Over", {})
    under = totals_side_ytd.get("Under", {})
    over_pct = float(over.get("pct", 0.0))
    under_pct = float(under.get("pct", 0.0))
    over_n = int(over.get("sample_size", 0))
    if over_n >= 80 and over_pct + 2.5 < under_pct:
        notes.append(
            "Over picks are underperforming Under picks; reduce marginal Over exposure and demand stronger Over signals."
        )

    high_line_bucket = next((b for b in line_buckets_ytd if b.get("bucket") == "240+"), None)
    if high_line_bucket and int(high_line_bucket.get("sample_size", 0)) >= 8 and float(high_line_bucket.get("pct", 0.0)) < 48.0:
        notes.append(
            "Very high totals (240+) are underperforming; keep conservative bias unless projection shows clear separation."
        )

    if contradiction_stats and int(contradiction_stats.get("sample_size", 0)) >= 80 and float(contradiction_stats.get("pct", 0.0)) > 15.0:
        notes.append(
            "A meaningful share of totals picks oppose projection direction; review thresholding between market anchor and model projection."
        )

    if not notes:
        notes.append("No major structural red flags this week; continue monitoring segment drift and calibration.")
    return notes


def build_diagnostics_report(
    history_df: pd.DataFrame,
    timezone: str = "America/New_York",
    as_of_date: date | None = None,
) -> dict[str, Any]:
    if as_of_date is None:
        as_of_date = datetime.now(ZoneInfo(timezone)).date()

    yesterday = as_of_date - timedelta(days=1)
    season_start = _season_start(as_of_date)
    season = _season_for_date(as_of_date)
    last7_start = yesterday - timedelta(days=6)

    if history_df.empty:
        return {
            "generated_at": datetime.utcnow().isoformat() + "Z",
            "as_of_date_et": as_of_date.isoformat(),
            "season": season,
            "notes": ["No pick history available yet."],
            "records": {
                "moneyline_ytd": _record_payload(0, 0, 0),
                "totals_ytd": _record_payload(0, 0, 0),
                "moneyline_last_7_days": _record_payload(0, 0, 0),
                "totals_last_7_days": _record_payload(0, 0, 0),
            },
            "totals_side_split": {
                "ytd": {"Over": _record_payload(0, 0, 0), "Under": _record_payload(0, 0, 0)},
                "last_7_days": {"Over": _record_payload(0, 0, 0), "Under": _record_payload(0, 0, 0)},
            },
            "totals_line_buckets_ytd": [],
            "totals_projection_direction_contradictions_ytd": None,
            "daily_trend_last_14_days": [],
            "coverage": {"history_rows": 0, "matched_result_rows": 0},
        }

    canon_lookup = _canonicalizer()
    hist = history_df.copy()
    hist["commence_time"] = pd.to_datetime(hist["commence_time"], utc=True, errors="coerce")
    hist = hist.dropna(subset=["commence_time"]).copy()
    hist["game_date_et"] = hist["commence_time"].dt.tz_convert(timezone).dt.date
    hist = hist[(hist["game_date_et"] >= season_start) & (hist["game_date_et"] <= yesterday)].copy()
    if hist.empty:
        return {
            "generated_at": datetime.utcnow().isoformat() + "Z",
            "as_of_date_et": as_of_date.isoformat(),
            "season": season,
            "notes": ["No completed games in the current season window yet."],
            "records": {
                "moneyline_ytd": _record_payload(0, 0, 0),
                "totals_ytd": _record_payload(0, 0, 0),
                "moneyline_last_7_days": _record_payload(0, 0, 0),
                "totals_last_7_days": _record_payload(0, 0, 0),
            },
            "totals_side_split": {
                "ytd": {"Over": _record_payload(0, 0, 0), "Under": _record_payload(0, 0, 0)},
                "last_7_days": {"Over": _record_payload(0, 0, 0), "Under": _record_payload(0, 0, 0)},
            },
            "totals_line_buckets_ytd": [],
            "totals_projection_direction_contradictions_ytd": None,
            "daily_trend_last_14_days": [],
            "coverage": {"history_rows": int(len(history_df)), "matched_result_rows": 0},
        }

    target_dates = sorted({d for d in hist["game_date_et"].dropna().tolist()})
    hist["home_canon"] = hist["home_team"].map(lambda x: _canonical_team(str(x), canon_lookup))
    hist["away_canon"] = hist["away_team"].map(lambda x: _canonical_team(str(x), canon_lookup))
    results = _results_for_season(season=season, canon_lookup=canon_lookup, target_dates=target_dates)
    merged = (
        hist.merge(results, on=["game_date_et", "home_canon", "away_canon"], how="inner")
        if not results.empty
        else pd.DataFrame()
    )

    if merged.empty:
        return {
            "generated_at": datetime.utcnow().isoformat() + "Z",
            "as_of_date_et": as_of_date.isoformat(),
            "season": season,
            "notes": ["No matching final results available yet for graded diagnostics."],
            "records": {
                "moneyline_ytd": _record_payload(0, 0, 0),
                "totals_ytd": _record_payload(0, 0, 0),
                "moneyline_last_7_days": _record_payload(0, 0, 0),
                "totals_last_7_days": _record_payload(0, 0, 0),
            },
            "totals_side_split": {
                "ytd": {"Over": _record_payload(0, 0, 0), "Under": _record_payload(0, 0, 0)},
                "last_7_days": {"Over": _record_payload(0, 0, 0), "Under": _record_payload(0, 0, 0)},
            },
            "totals_line_buckets_ytd": [],
            "totals_projection_direction_contradictions_ytd": None,
            "daily_trend_last_14_days": [],
            "coverage": {"history_rows": int(len(hist)), "matched_result_rows": 0},
        }

    ml_df = merged.copy()
    ml_df["moneyline_pick"] = ml_df["moneyline_pick"].astype(str)
    ml_df = ml_df[~ml_df["moneyline_pick"].str.contains("Pass", case=False, na=False)].copy()
    ml_df["ml_pick_team"] = ml_df["moneyline_pick"].str.replace(" ML", "", regex=False)
    ml_df["ml_pick_canon"] = ml_df["ml_pick_team"].map(lambda x: _canonical_team(str(x), canon_lookup))
    ml_df["ml_win"] = ml_df["ml_pick_canon"] == ml_df["winner_canon"]

    tot_df = merged.copy()
    tot_df["total_pick"] = tot_df["total_pick"].astype(str)
    tot_df["total_line"] = pd.to_numeric(tot_df["total_line"], errors="coerce")
    tot_df = tot_df[tot_df["total_pick"].isin(["Over", "Under"]) & pd.notna(tot_df["total_line"])].copy()
    tot_df["tot_win"] = np.where(
        (tot_df["total_pick"] == "Over") & (tot_df["total_points"] > tot_df["total_line"]),
        True,
        np.where(
            (tot_df["total_pick"] == "Under") & (tot_df["total_points"] < tot_df["total_line"]),
            True,
            False,
        ),
    )
    tot_df["tot_push"] = tot_df["total_points"] == tot_df["total_line"]
    tot_df["tot_loss"] = (~tot_df["tot_win"]) & (~tot_df["tot_push"])

    ml_ytd = _moneyline_window_stats(ml_df, season_start, yesterday)
    ml_last7 = _moneyline_window_stats(ml_df, last7_start, yesterday)
    tot_ytd = _totals_window_stats(tot_df, season_start, yesterday)
    tot_last7 = _totals_window_stats(tot_df, last7_start, yesterday)
    totals_side_ytd = _totals_side_split(tot_df, season_start, yesterday)
    totals_side_last7 = _totals_side_split(tot_df, last7_start, yesterday)
    line_buckets_ytd = _totals_line_buckets(tot_df, season_start, yesterday)
    contradiction_stats = _totals_projection_contradictions(merged, season_start, yesterday)

    notes = _opportunity_notes(
        totals_ytd=tot_ytd,
        totals_side_ytd=totals_side_ytd,
        line_buckets_ytd=line_buckets_ytd,
        contradiction_stats=contradiction_stats,
    )

    return {
        "generated_at": datetime.utcnow().isoformat() + "Z",
        "as_of_date_et": as_of_date.isoformat(),
        "season": season,
        "records": {
            "moneyline_ytd": ml_ytd,
            "totals_ytd": tot_ytd,
            "moneyline_last_7_days": ml_last7,
            "totals_last_7_days": tot_last7,
        },
        "totals_side_split": {
            "ytd": totals_side_ytd,
            "last_7_days": totals_side_last7,
        },
        "totals_line_buckets_ytd": line_buckets_ytd,
        "totals_projection_direction_contradictions_ytd": contradiction_stats,
        "daily_trend_last_14_days": _daily_trend(ml_df, tot_df, days=14, end_date=yesterday),
        "notes": notes,
        "coverage": {
            "history_rows": int(len(hist)),
            "matched_result_rows": int(len(merged)),
        },
    }
