"""Sales Intelligence Copilot - Streamlit app (the 'Databricks App' layer).

Run:  streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import json

import pandas as pd
import plotly.express as px
import streamlit as st

from asic import config
from asic.lakehouse.io import connect

st.set_page_config(page_title="Sales Intelligence Copilot", page_icon="✈️", layout="wide")
AA_RED, GREY = "#C30019", "#9AA0A6"
CARRIER_COLORS = {"AA": AA_RED, "DL": "#0B2B5B", "UA": "#1A73E8", "WN": "#F9B612", "B6": "#00A3E0",
                  "NK": "#A3A300", "F9": "#2E7D32", "AS": "#01426A", "G4": "#F57C00"}


@st.cache_resource
def db():
    return connect(("silver", "gold", "governance"))


@st.cache_resource
def copilot():
    from asic.agent.agent import Copilot
    return Copilot()


def q(sql: str) -> pd.DataFrame:
    return db().sql(sql).df()


st.title("✈️ Sales Intelligence Copilot")
latest = q("SELECT max(yq) m, min(yq) f FROM gold.market_quarter").iloc[0]
st.caption(f"US domestic O&D markets · DOT DB1B + BTS On-Time · {latest.f}–{latest.m} · "
           "Delta lakehouse · local LLM via Ollama · public data only")

tab_chat, tab_market, tab_risk, tab_gov = st.tabs(["💬 Copilot", "📈 Market explorer", "⚠️ Share-shift risk", "🛡️ Governance"])

# ----------------------------------------------------------------- Copilot
with tab_chat:
    left, right = st.columns([3, 1])
    with right:
        st.markdown("**Try asking**")
        examples = ["Which AA markets are most at risk of losing share?",
                    "AA's market share between Dallas and New York over time",
                    "Brief me on Charlotte to Boston",
                    "Compare on-time rates for AA and Southwest out of Chicago last quarter",
                    "How is market share defined?"]
        for e in examples:
            if st.button(e, width="stretch"):
                st.session_state.pending = e
        try:
            ok, msg = copilot().llm.available()
        except Exception as e:  # noqa: BLE001
            ok, msg = False, str(e)
        st.markdown(f"Model: `{copilot().llm.model}` · {'🟢 ready' if ok else '🔴 ' + msg}")
    with left:
        st.session_state.setdefault("history", [])
        for turn in st.session_state.history:
            with st.chat_message("user"):
                st.write(turn["q"])
            with st.chat_message("assistant"):
                st.markdown(turn["text"])
                st.caption(turn["meta"])
                if turn["sql"]:
                    with st.expander("SQL & data behind this answer"):
                        for s in turn["sql"]:
                            st.code(s, language="sql")
                        for t in turn["tables"]:
                            st.dataframe(t, width="stretch", hide_index=True)
        prompt = st.chat_input("Ask about share, fares, reliability or risk…") or st.session_state.pop("pending", None)
        if prompt:
            with st.spinner("Planning → querying governed metrics → writing…"):
                a = copilot().ask(prompt)
            badge = "✅ all numbers traced to data" if not a.ungrounded else f"⚠️ unverified: {a.ungrounded}"
            st.session_state.history.append({
                "q": prompt, "text": a.text, "sql": a.sql, "tables": a.tables,
                "meta": f"intent: {a.intent} · status: {a.status} · {a.latency_s}s · {badge} · trace {a.trace_id}"})
            st.rerun()

# ----------------------------------------------------------------- Market explorer
with tab_market:
    mk = q(f"""SELECT market_id, market_code, market_name, max(market_passengers) pax
               FROM gold.market_quarter WHERE aa_passengers >= {config.MIN_AA_PAX}
               GROUP BY ALL ORDER BY pax DESC LIMIT 400""")
    default = mk.index[mk.market_code.eq("DFW-NYC")].tolist()
    choice = st.selectbox("Market", mk.market_code + " · " + mk.market_name, index=default[0] if default else 0)
    mid = mk.market_id.iloc[(mk.market_code + " · " + mk.market_name).tolist().index(choice)]
    d = q(f"SELECT * FROM gold.market_carrier_quarter WHERE market_id = '{mid}' ORDER BY yq")
    top = d.groupby("carrier").est_passengers.sum().nlargest(6).index
    d = d[d.carrier.isin(top)]
    c1, c2 = st.columns(2)
    c1.plotly_chart(px.line(d, x="yq", y="pax_share", color="carrier", markers=True, title="Passenger share",
                            color_discrete_map=CARRIER_COLORS).update_yaxes(tickformat=".0%"), width="stretch")
    c2.plotly_chart(px.line(d, x="yq", y="avg_fare", color="carrier", markers=True, title="Average one-way fare ($)",
                            color_discrete_map=CARRIER_COLORS), width="stretch")
    r = q(f"SELECT * FROM gold.carrier_reliability_quarter WHERE market_id = '{mid}' AND months_covered = 3 ORDER BY yq")
    if len(r):
        r = r[r.carrier.isin(r.groupby("carrier").scheduled_flights.sum().nlargest(5).index)]
        st.plotly_chart(px.line(r, x="yq", y="on_time_rate", color="carrier", markers=True,
                                title="Nonstop on-time rate", color_discrete_map=CARRIER_COLORS)
                        .update_yaxes(tickformat=".0%"), width="stretch")
    else:
        st.info("No nonstop reliability data for this market (connecting-only market).")

# ----------------------------------------------------------------- Risk
with tab_risk:
    try:
        s = q("SELECT * FROM gold.share_risk_scores ORDER BY risk_probability DESC")
        summ = json.loads((config.ARTIFACTS / "training_summary.json").read_text())
    except Exception:
        st.warning("Run the pipeline (make all) to train and score the model.")
        st.stop()
    lg = summ["results"]["lightgbm"]
    k = st.columns(4)
    k[0].metric("Markets scored", f"{len(s):,}", help=f"AA markets in {s.yq.iloc[0]}")
    k[1].metric("High-risk markets", int((s.risk_tier == 'High').sum()))
    k[2].metric("Test PR-AUC", f"{lg['test_pr_auc']:.2f}", help=f"base rate {lg['test_base_rate']:.2f}")
    k[3].metric("Test precision @ top 10%", f"{lg['test_precision_at_10pct']:.0%}")
    tier = st.multiselect("Tier", ["High", "Medium", "Low"], default=["High"])
    view = s[s.risk_tier.isin(tier)].copy()
    view["drivers"] = view.top_risk_drivers.apply(lambda j: ", ".join(x["label"] for x in json.loads(j or "[]")))
    st.dataframe(view[["market_code", "market_name", "risk_probability", "risk_tier", "aa_share", "aa_share_yoy_chg",
                       "top_competitor", "aa_passengers", "drivers"]],
                 column_config={"risk_probability": st.column_config.ProgressColumn("risk", format="%.2f", min_value=0, max_value=1),
                                "aa_share": st.column_config.NumberColumn(format="%.3f"),
                                "aa_share_yoy_chg": st.column_config.NumberColumn("YoY Δ share", format="%.3f"),
                                "aa_passengers": st.column_config.NumberColumn(format="%d")},
                 width="stretch", hide_index=True)
    imp = pd.read_csv(config.ARTIFACTS / "shap_importance.csv", index_col=0).head(12).reset_index()
    imp.columns = ["feature", "mean_abs_shap"]
    st.plotly_chart(px.bar(imp[::-1], x="mean_abs_shap", y="feature", orientation="h",
                           title="What drives risk (mean |SHAP|, test set)", color_discrete_sequence=[AA_RED]),
                    width="stretch")

# ----------------------------------------------------------------- Governance
with tab_gov:
    g1, g2 = st.columns(2)
    with g1:
        st.subheader("Data quality (latest run)")
        dq = q("SELECT * FROM governance.dq_results QUALIFY run_at = max(run_at) OVER ()")
        st.dataframe(dq[["status", "table_name", "check_name", "violations", "severity"]], hide_index=True,
                     width="stretch")
    with g2:
        st.subheader("Lineage (latest write per table)")
        lin = q("SELECT output_table, input_tables, row_count, delta_version, code_version, written_at "
                "FROM governance.lineage QUALIFY row_number() OVER (PARTITION BY output_table ORDER BY written_at DESC) = 1 "
                "ORDER BY output_table")
        st.dataframe(lin, hide_index=True, width="stretch")
    st.subheader("Model card")
    mc = config.ROOT / "docs" / "model_card.md"
    if mc.exists():
        with st.expander("share_shift_risk - model card", expanded=False):
            st.markdown(mc.read_text())
    mon = config.ARTIFACTS / "monitoring_report.md"
    if mon.exists():
        with st.expander("Monitoring report (drift + backtest)"):
            st.markdown(mon.read_text())
    st.subheader("Agent audit log")
    try:
        log = q("SELECT asked_at, question, intent, status, latency_s, model, ungrounded_numbers, rows_returned "
                "FROM governance.agent_audit_log ORDER BY asked_at DESC LIMIT 200")
        st.dataframe(log, hide_index=True, width="stretch")
    except Exception:
        st.caption("No questions asked yet.")
