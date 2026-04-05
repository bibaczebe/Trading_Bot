"""
TRADING BOT — Streamlit Dashboard
Real-time monitoring of all 6 agents, positions, equity curve, and trade history.

Run: streamlit run dashboard.py
URL: http://localhost:8501
"""
import sqlite3
import os
import time
import yaml
from datetime import datetime
from pathlib import Path
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

# ── Page config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Trading Bot Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Load config ────────────────────────────────────────────────────────────
@st.cache_data(ttl=60)
def load_config():
    with open("config.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)

CONFIG = load_config()
MODE = CONFIG.get("mode", "testnet")
IS_TESTNET = MODE == "testnet"

# ── DB path ────────────────────────────────────────────────────────────────
def get_db_path() -> str:
    key = "db_path_testnet" if IS_TESTNET else "db_path_mainnet"
    return CONFIG.get("learning", {}).get(key, f"data/trades_{MODE}.db")

# ── Custom CSS ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main { background: #0e1117; }
    .stMetric { background: #1e2130; border-radius: 8px; padding: 12px; }
    .agent-card {
        background: #1e2130; border-radius: 8px; padding: 10px 14px;
        margin: 4px 0; display: flex; align-items: center; gap: 10px;
    }
    .dot-green { width:12px;height:12px;background:#00ff88;border-radius:50%;display:inline-block; }
    .dot-yellow { width:12px;height:12px;background:#ffd700;border-radius:50%;display:inline-block; }
    .dot-red { width:12px;height:12px;background:#ff4444;border-radius:50%;display:inline-block; }
    .dot-gray { width:12px;height:12px;background:#888;border-radius:50%;display:inline-block; }
    .testnet-banner {
        background: #ffd700; color: #000; text-align: center;
        padding: 8px; font-weight: bold; border-radius: 6px; margin-bottom: 12px;
    }
    .mainnet-banner {
        background: #ff4444; color: #fff; text-align: center;
        padding: 8px; font-weight: bold; border-radius: 6px; margin-bottom: 12px;
    }
    .pnl-positive { color: #00ff88; font-weight: bold; }
    .pnl-negative { color: #ff4444; font-weight: bold; }
</style>
""", unsafe_allow_html=True)

# ── Mode banner ────────────────────────────────────────────────────────────
if IS_TESTNET:
    st.markdown('<div class="testnet-banner">⚠️ TESTNET MODE 🟡 — No real funds at risk</div>', unsafe_allow_html=True)
else:
    st.markdown('<div class="mainnet-banner">🔴 MAINNET MODE — REAL FUNDS</div>', unsafe_allow_html=True)

st.title("📊 Trading Bot Dashboard")

# ── Sidebar ────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Settings")
    refresh = st.slider("Auto-refresh (s)", 5, 60, CONFIG.get("dashboard", {}).get("refresh_interval_seconds", 10))
    st.info(f"Mode: **{MODE.upper()}**")
    st.info(f"Symbols: {', '.join(CONFIG.get('symbols', []))}")

    st.markdown("---")
    st.header("📋 Config Summary")
    risk_cfg = CONFIG.get("risk", {})
    st.markdown(f"""
    - Max Risk/Trade: **{risk_cfg.get('max_risk_per_trade', 0)*100:.0f}%**
    - Max Daily DD: **{risk_cfg.get('max_daily_drawdown', 0)*100:.0f}%**
    - Max Positions: **{risk_cfg.get('max_open_positions', 3)}**
    - Min RR: **{risk_cfg.get('min_risk_reward_ratio', 2.0)}**
    - Leverage: **x{risk_cfg.get('default_leverage', 5)}**
    """)

# ── Helper functions ───────────────────────────────────────────────────────

def get_agent_status() -> dict:
    """Read agent statuses from shared builtins (if main.py is running)."""
    try:
        import builtins
        agents = getattr(builtins, "TRADING_BOT_AGENTS", None)
        if agents:
            return {name: agent.status for name, agent in agents.items()}
    except Exception:
        pass
    # Fallback: check log file freshness
    log_path = CONFIG.get("logging", {}).get("log_file", "logs/system.log")
    if os.path.exists(log_path):
        age = time.time() - os.path.getmtime(log_path)
        if age < 120:
            return {a: "running" for a in ["scan", "research", "prediction", "risk", "execution", "learning"]}
    return {a: "offline" for a in ["scan", "research", "prediction", "risk", "execution", "learning"]}


def dot(status: str) -> str:
    mapping = {
        "running": "dot-green", "waiting": "dot-green", "scanning": "dot-green",
        "analyzing": "dot-yellow", "predicting": "dot-yellow", "executing": "dot-yellow",
        "evaluating": "dot-yellow", "learning": "dot-yellow", "retraining": "dot-yellow",
        "error": "dot-red", "idle": "dot-gray", "offline": "dot-gray", "stopped": "dot-gray",
    }
    css_class = mapping.get(status, "dot-gray")
    return f'<span class="{css_class}"></span>'


def load_trades() -> pd.DataFrame:
    db = get_db_path()
    if not os.path.exists(db):
        return pd.DataFrame()
    try:
        conn = sqlite3.connect(db)
        df = pd.read_sql_query("SELECT * FROM trades ORDER BY closed_at DESC", conn)
        conn.close()
        return df
    except Exception:
        return pd.DataFrame()


def load_daily_perf() -> pd.DataFrame:
    db = get_db_path()
    if not os.path.exists(db):
        return pd.DataFrame()
    try:
        conn = sqlite3.connect(db)
        df = pd.read_sql_query("SELECT * FROM performance_daily ORDER BY date DESC", conn)
        conn.close()
        return df
    except Exception:
        return pd.DataFrame()


def get_binance_balance() -> dict:
    """Try to get live balance from running bot, fallback to 0."""
    try:
        import builtins
        binance = getattr(builtins, "TRADING_BOT_BINANCE", None)
        if binance:
            import asyncio
            loop = asyncio.new_event_loop()
            balance = loop.run_until_complete(binance.get_usdt_balance())
            loop.close()
            return {"balance": balance}
    except Exception:
        pass
    return {"balance": 0.0}


def get_open_positions() -> list:
    try:
        import builtins
        agents = getattr(builtins, "TRADING_BOT_AGENTS", None)
        if agents and "execution" in agents:
            return agents["execution"].get_open_positions_summary()
    except Exception:
        pass
    return []


def read_log_tail(n: int = 100) -> list[str]:
    log_path = CONFIG.get("logging", {}).get("log_file", "logs/system.log")
    if not os.path.exists(log_path):
        return ["Log file not found."]
    try:
        with open(log_path, encoding="utf-8", errors="replace") as f:
            lines = f.readlines()
        return [l.rstrip() for l in lines[-n:]]
    except Exception:
        return []


# ══════════════════════════════════════════════════════════════════════════
# SECTION 1 — Agent Status + Key Metrics
# ══════════════════════════════════════════════════════════════════════════
col_agents, col_metrics = st.columns([1, 2])

with col_agents:
    st.subheader("🤖 Agent Status")
    statuses = get_agent_status()
    agent_names = {
        "scan": "1. Scan Agent",
        "research": "2. Research Agent",
        "prediction": "3. Prediction Agent",
        "risk": "4. Risk Agent",
        "execution": "5. Execution Agent",
        "learning": "6. Learning Agent",
    }
    for key, label in agent_names.items():
        status = statuses.get(key, "offline")
        st.markdown(
            f'<div class="agent-card">{dot(status)} <b>{label}</b> '
            f'<span style="color:#888;font-size:0.8em;margin-left:auto">{status}</span></div>',
            unsafe_allow_html=True
        )

with col_metrics:
    st.subheader("📈 Key Metrics")
    trades_df = load_trades()
    balance_info = get_binance_balance()

    if not trades_df.empty:
        wins = (trades_df["pnl_usdt"] > 0).sum()
        total = len(trades_df)
        win_rate = wins / total * 100
        total_pnl = trades_df["pnl_usdt"].sum()
        gross_profit = trades_df[trades_df["pnl_usdt"] > 0]["pnl_usdt"].sum()
        gross_loss = abs(trades_df[trades_df["pnl_usdt"] < 0]["pnl_usdt"].sum())
        profit_factor = gross_profit / gross_loss if gross_loss else 0
        equity_series = trades_df["pnl_usdt"].iloc[::-1].cumsum()
        max_dd = min(0, equity_series.min())
    else:
        win_rate = total_pnl = profit_factor = max_dd = total = 0

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Balance (USDT)", f"${balance_info['balance']:.2f}")
    m2.metric("Total PnL", f"${total_pnl:.2f}", delta=f"${total_pnl:.2f}")
    m3.metric("Win Rate", f"{win_rate:.1f}%")
    m4.metric("Profit Factor", f"{profit_factor:.2f}")
    m5.metric("Max Drawdown", f"${max_dd:.2f}")

st.markdown("---")

# ══════════════════════════════════════════════════════════════════════════
# SECTION 2 — Open Positions
# ══════════════════════════════════════════════════════════════════════════
st.subheader("📌 Open Positions")
open_pos = get_open_positions()
if open_pos:
    pos_df = pd.DataFrame(open_pos)
    st.dataframe(pos_df, use_container_width=True)
else:
    st.info("No open positions.")

# ══════════════════════════════════════════════════════════════════════════
# SECTION 3 — Equity Curve
# ══════════════════════════════════════════════════════════════════════════
st.subheader("📉 Equity Curve")
if not trades_df.empty:
    trades_chrono = trades_df.iloc[::-1].copy()
    trades_chrono["equity"] = trades_chrono["pnl_usdt"].cumsum()
    trades_chrono["date"] = pd.to_datetime(trades_chrono["closed_at"], unit="s")

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=trades_chrono["date"],
        y=trades_chrono["equity"],
        mode="lines+markers",
        name="Equity (USDT)",
        line=dict(color="#00ff88", width=2),
        fill="tozeroy",
        fillcolor="rgba(0,255,136,0.08)",
    ))
    fig.update_layout(
        paper_bgcolor="#0e1117",
        plot_bgcolor="#1e2130",
        font=dict(color="#eee"),
        xaxis=dict(gridcolor="#333"),
        yaxis=dict(gridcolor="#333", title="Cumulative PnL (USDT)"),
        height=300,
        margin=dict(l=10, r=10, t=10, b=10),
    )
    st.plotly_chart(fig, use_container_width=True)
else:
    st.info("No trade history yet. Equity curve will appear after first closed trade.")

# ══════════════════════════════════════════════════════════════════════════
# SECTION 4 — Recent Trades
# ══════════════════════════════════════════════════════════════════════════
st.subheader("🗂️ Recent Trades")
max_trades = CONFIG.get("dashboard", {}).get("max_closed_trades_shown", 20)
if not trades_df.empty:
    display_cols = ["symbol", "direction", "entry_price", "exit_price",
                    "pnl_usdt", "pnl_percent", "close_reason", "duration"]
    avail_cols = [c for c in display_cols if c in trades_df.columns]
    recent = trades_df.head(max_trades)[avail_cols].copy()

    def style_pnl(val):
        if isinstance(val, (int, float)):
            color = "#00ff88" if val >= 0 else "#ff4444"
            return f"color: {color}; font-weight: bold"
        return ""

    styled = recent.style.applymap(style_pnl, subset=["pnl_usdt"] if "pnl_usdt" in avail_cols else [])
    st.dataframe(styled, use_container_width=True)

    # PnL by symbol bar chart
    if "symbol" in trades_df.columns:
        sym_pnl = trades_df.groupby("symbol")["pnl_usdt"].sum().reset_index()
        fig2 = px.bar(
            sym_pnl, x="symbol", y="pnl_usdt",
            color="pnl_usdt",
            color_continuous_scale=["#ff4444", "#888", "#00ff88"],
            title="PnL by Symbol",
        )
        fig2.update_layout(
            paper_bgcolor="#0e1117", plot_bgcolor="#1e2130",
            font=dict(color="#eee"), height=250,
            margin=dict(l=10, r=10, t=40, b=10),
            showlegend=False,
        )
        st.plotly_chart(fig2, use_container_width=True)
else:
    st.info("No closed trades yet.")

# ══════════════════════════════════════════════════════════════════════════
# SECTION 5 — Live Log
# ══════════════════════════════════════════════════════════════════════════
st.subheader("📜 Live System Log")
max_lines = CONFIG.get("dashboard", {}).get("max_log_lines", 100)
log_lines = read_log_tail(max_lines)
log_text = "\n".join(log_lines[-50:])
st.code(log_text, language="text")

# ══════════════════════════════════════════════════════════════════════════
# SECTION 6 — Daily Performance Table
# ══════════════════════════════════════════════════════════════════════════
st.subheader("📅 Daily Performance")
daily_df = load_daily_perf()
if not daily_df.empty:
    st.dataframe(daily_df.head(14), use_container_width=True)
else:
    st.info("No daily performance data yet.")

# ══════════════════════════════════════════════════════════════════════════
# SECTION 7 — Claude API Token Usage
# ══════════════════════════════════════════════════════════════════════════
st.subheader("🧠 Claude API Token Usage")

def get_claude_usage() -> dict:
    try:
        import builtins
        agents = getattr(builtins, "TRADING_BOT_AGENTS", None)
        if agents and "research" in agents:
            claude = agents["research"].claude
            return claude.get_usage_report()
    except Exception:
        pass
    return {}

usage = get_claude_usage()
if usage:
    cu1, cu2, cu3, cu4, cu5 = st.columns(5)
    cu1.metric("Total API Calls", usage.get("total_calls", 0))
    cu2.metric("Input Tokens", f"{usage.get('total_input_tokens', 0):,}")
    cu3.metric("Output Tokens", f"{usage.get('total_output_tokens', 0):,}")
    cu4.metric("Total Tokens", f"{usage.get('total_tokens', 0):,}")
    cu5.metric("Est. Cost (USD)", f"${usage.get('estimated_cost_usd', 0):.4f}")

    st.markdown("**Calls by type:**")
    by_type = usage.get("calls_by_type", {})
    tok_by_type = usage.get("tokens_by_type", {})
    type_rows = []
    for t, count in by_type.items():
        tok = tok_by_type.get(t, {})
        in_t = tok.get("in", 0)
        out_t = tok.get("out", 0)
        cost = (in_t / 1_000_000 * 3.0) + (out_t / 1_000_000 * 15.0)
        type_rows.append({
            "Type": t,
            "Calls": count,
            "Input tokens": in_t,
            "Output tokens": out_t,
            "Est. cost USD": f"${cost:.5f}",
        })
    if type_rows:
        st.dataframe(pd.DataFrame(type_rows), use_container_width=True, hide_index=True)

    # Per-plan breakdown
    st.markdown("""
    **Szacowane zużycie na plan (claude-sonnet-4-6):**
    | Plan | Limit tokenów/mies. | Bot wystarczy na... |
    |---|---|---|
    | Free (brak) | 0 – musisz płacić | — |
    | Pay-as-you-go | bez limitu | zależnie od aktywności |
    | Typowa sesja (1h) | ~50k–200k tokenów | ≈ $0.10–$0.40 |
    | Dzień aktywnego tradingu | ~500k–2M tokenów | ≈ $1–$6 |
    """)
else:
    st.info("Token usage will appear here when the bot (main.py) is running.")

# ── Footer ─────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    f"<div style='text-align:center;color:#555;font-size:0.8em'>"
    f"Trading Bot Dashboard · {MODE.upper()} · "
    f"Last updated: {datetime.now().strftime('%H:%M:%S')}"
    f"</div>",
    unsafe_allow_html=True
)

# ── Auto-refresh ───────────────────────────────────────────────────────────
time.sleep(refresh)
st.rerun()
