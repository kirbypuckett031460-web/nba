from __future__ import annotations

import hmac
import json
import os
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd
import requests
import streamlit as st

from src.nba_model.pipeline import generate_predictions, load_predictions, train_and_save_model
from src.nba_model.settings import AppSettings


st.set_page_config(page_title="NBA Model Admin", page_icon="🏀", layout="wide")
settings = AppSettings()


def _check_passphrase(entered: str, expected: str) -> bool:
    return hmac.compare_digest((entered or "").strip(), (expected or "").strip())


def _auth_guard() -> bool:
    if "admin_auth_ok" not in st.session_state:
        st.session_state.admin_auth_ok = False

    if st.session_state.admin_auth_ok:
        return True

    st.title("NBA Model Admin")
    st.caption("Passphrase-protected control panel")
    if not settings.admin_passphrase:
        st.error("ADMIN_PASSPHRASE is not configured. Set it in environment/secrets before using admin tools.")
        return False

    entered = st.text_input("Enter admin passphrase", type="password")
    if st.button("Unlock Admin", use_container_width=True):
        st.session_state.admin_auth_ok = _check_passphrase(entered, settings.admin_passphrase)
        if not st.session_state.admin_auth_ok:
            st.error("Incorrect passphrase.")
            return False
        st.rerun()
    return False


def _dispatch_workflow(
    owner: str,
    repo: str,
    workflow_file: str,
    token: str,
    ref: str,
    inputs: dict[str, str] | None = None,
) -> tuple[bool, str]:
    url = f"https://api.github.com/repos/{owner}/{repo}/actions/workflows/{workflow_file}/dispatches"
    headers = {
        "Accept": "application/vnd.github+json",
        "Authorization": f"Bearer {token}",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    payload = {"ref": ref}
    if inputs:
        payload["inputs"] = inputs
    response = requests.post(url, headers=headers, json=payload, timeout=30)
    if response.status_code == 204:
        return True, "Workflow dispatch requested."
    return False, f"Dispatch failed ({response.status_code}): {response.text}"


if not _auth_guard():
    st.stop()

st.title("🏀 NBA Model Admin")
st.caption("Moneyline + Total Points model operations")

settings.ensure_paths()

left, right = st.columns([1, 1])
with left:
    st.subheader("Model Operations")
    force_retrain = st.checkbox("Force full retrain before generating picks", value=True)
    run_scope = st.radio(
        "Prediction scope",
        options=["Selected date (ET)", "All upcoming dates"],
        index=0,
    )
    default_et_date = datetime.now(ZoneInfo("America/New_York")).date()
    selected_date = st.date_input(
        "Prediction date (ET)",
        value=default_et_date,
        disabled=run_scope != "Selected date (ET)",
    )
    if st.button("Generate Latest Predictions", type="primary", use_container_width=True):
        target_date = selected_date.isoformat() if run_scope == "Selected date (ET)" else None
        try:
            with st.spinner("Running model + pulling live Odds API lines..."):
                payload = generate_predictions(
                    settings=settings,
                    force_retrain=force_retrain,
                    target_date=target_date,
                    target_timezone="America/New_York",
                )
            filter_label = (
                f" for {payload.get('filter_date')} ET"
                if payload.get("filter_date")
                else " for all upcoming dates"
            )
            if payload.get("slate_locked"):
                st.warning(
                    f"Slate is locked{filter_label}. Existing published picks were kept unchanged."
                )
            else:
                st.success(f"Generated {len(payload.get('games', []))} game predictions{filter_label}.")
        except Exception as exc:
            st.error(f"Prediction refresh failed: {exc}")

    if st.button("Train Model Only", use_container_width=True):
        try:
            with st.spinner("Training model from NBA stats history..."):
                bundle = train_and_save_model(settings=settings)
            st.success("Model retrained.")
            st.json(bundle.metrics)
        except Exception as exc:
            st.error(f"Model training failed: {exc}")

with right:
    st.subheader("GitHub Workflow Control")
    st.caption("Scheduled workflow runs automatically every day at 9:00 AM ET and once pre-lock.")
    branch_ref = st.text_input("Workflow branch ref", value=os.getenv("GITHUB_REF_NAME", "main"))
    if st.button("Run Daily Workflow Now", use_container_width=True):
        missing = [k for k, v in {
            "GITHUB_OWNER": settings.github_owner,
            "GITHUB_REPO": settings.github_repo,
            "GITHUB_TOKEN": settings.github_token,
            "GITHUB_WORKFLOW_FILE": settings.github_workflow_file,
        }.items() if not v]
        if missing:
            st.error(f"Missing required settings for dispatch: {', '.join(missing)}")
        else:
            dispatch_target_date = selected_date.isoformat() if run_scope == "Selected date (ET)" else "__ALL__"
            dispatch_inputs = {
                "target_date": dispatch_target_date,
                "target_timezone": "America/New_York",
            }
            ok, message = _dispatch_workflow(
                owner=settings.github_owner,
                repo=settings.github_repo,
                workflow_file=settings.github_workflow_file,
                token=settings.github_token,
                ref=branch_ref,
                inputs=dispatch_inputs,
            )
            if ok:
                date_msg = (
                    f" (target date: {dispatch_target_date} ET)"
                    if dispatch_target_date and dispatch_target_date != "__ALL__"
                    else " (all upcoming dates)"
                )
                st.success(f"{message}{date_msg}")
            else:
                st.error(message)

st.divider()
payload = load_predictions(settings.predictions_path)
games = payload.get("games", [])
st.write(f"Last refresh: `{payload.get('generated_at')}` | Model built: `{payload.get('model_generated_at')}`")
if payload.get("filter_date"):
    st.caption(
        f"Active prediction filter: {payload.get('filter_date')} ({payload.get('filter_timezone', 'America/New_York')})"
    )
if payload.get("model_metrics"):
    st.json(payload["model_metrics"])

if settings.diagnostics_path.exists():
    try:
        diagnostics_payload = json.loads(settings.diagnostics_path.read_text(encoding="utf-8"))
    except Exception:
        diagnostics_payload = None
    if diagnostics_payload:
        records = diagnostics_payload.get("records", {})
        ml_week = records.get("moneyline_last_7_days", {})
        tot_week = records.get("totals_last_7_days", {})
        st.subheader("Automated Diagnostics (Last 7 Days)")
        d1, d2 = st.columns(2)
        with d1:
            st.metric("Moneyline (7D)", ml_week.get("record", "0-0"))
            st.caption(f"{float(ml_week.get('pct', 0.0)):.1f}%")
        with d2:
            st.metric("Totals (7D)", tot_week.get("record", "0-0"))
            st.caption(f"{float(tot_week.get('pct', 0.0)):.1f}%")

        notes = diagnostics_payload.get("notes", [])
        if isinstance(notes, list) and notes:
            st.markdown("**Model opportunity notes**")
            for note in notes:
                st.markdown(f"- {note}")
        with st.expander("View full diagnostics JSON"):
            st.json(diagnostics_payload)

if not games:
    st.info("No prediction data found yet. Run generation to populate.")
    st.stop()

df = pd.DataFrame(games)
df["commence_time"] = pd.to_datetime(df["commence_time"], utc=True, errors="coerce")
df["game_time_local"] = df["commence_time"].dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d %I:%M %p ET")
if "total_line" in df.columns:
    df["total_line"] = pd.to_numeric(df["total_line"], errors="coerce").map(
        lambda v: round(float(v) * 2.0) / 2.0 if pd.notna(v) else v
    )
if "model_projected_total" in df.columns:
    df["model_projected_total"] = pd.to_numeric(df["model_projected_total"], errors="coerce").map(
        lambda v: int(round(float(v))) if pd.notna(v) else v
    )

display_cols = [
    "game_time_local",
    "away_team",
    "home_team",
    "moneyline_pick",
    "best_moneyline_edge_pct",
    "total_pick",
    "total_line",
    "model_projected_total",
    "over_edge_pct",
    "under_edge_pct",
]
available = [c for c in display_cols if c in df.columns]
st.subheader("Current Model Edges")
st.dataframe(
    df[available].sort_values("best_moneyline_edge_pct", ascending=False),
    use_container_width=True,
    hide_index=True,
)

st.caption(f"Admin loaded at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
