"""
AGENT 6 — LEARNING AGENT
Records every trade to SQLite, runs postmortems on losses,
retrains XGBoost every N trades, sends weekly HTML reports.
"""
import asyncio
import json
import logging
import os
import sqlite3
import time
from dataclasses import asdict
from datetime import datetime, timedelta
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

from agents.execution_agent import ClosedTrade
from utils.binance_client import BinanceClient
from utils.claude_client import ClaudeClient
from utils.telegram_notifier import TelegramNotifier
from utils.indicators import compute_features_for_ml

logger = logging.getLogger(__name__)


class LearningAgent:
    def __init__(
        self,
        config: dict,
        binance: BinanceClient,
        claude: ClaudeClient,
        telegram: TelegramNotifier,
        input_queue: asyncio.Queue,
    ):
        self.config = config
        self.binance = binance
        self.claude = claude
        self.telegram = telegram
        self.input_queue = input_queue
        self.learn_cfg = config.get("learning", {})
        self.mode = config.get("mode", "testnet")
        self.running = False
        self.status = "idle"
        self.trades_since_retrain: int = 0
        self._db_conn: Optional[sqlite3.Connection] = None
        self._init_db()
        self._schedule_weekly_report()

    def _db_path(self) -> str:
        key = "db_path_testnet" if self.mode == "testnet" else "db_path_mainnet"
        return self.learn_cfg.get(key, f"data/trades_{self.mode}.db")

    def _init_db(self):
        db = self._db_path()
        os.makedirs(os.path.dirname(db), exist_ok=True)
        conn = sqlite3.connect(db)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS trades (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol TEXT,
                direction TEXT,
                entry_price REAL,
                exit_price REAL,
                position_size_usdt REAL,
                pnl_usdt REAL,
                pnl_percent REAL,
                close_reason TEXT,
                duration TEXT,
                opened_at REAL,
                closed_at REAL,
                order_id TEXT,
                confidence REAL,
                sentiment_score REAL,
                xgb_confidence REAL,
                llm_confidence REAL,
                rsi REAL,
                macd REAL,
                ema_trend TEXT,
                volume_spike INTEGER,
                signal_data TEXT,
                postmortem TEXT,
                created_at REAL DEFAULT (unixepoch())
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS performance_daily (
                date TEXT PRIMARY KEY,
                trades INTEGER,
                wins INTEGER,
                losses INTEGER,
                pnl_usdt REAL,
                win_rate REAL,
                profit_factor REAL
            )
        """)
        conn.commit()
        conn.close()
        logger.info(f"LearningAgent: DB initialized at {db}")

    async def run(self):
        self.running = True
        self.status = "running"
        logger.info("LearningAgent started.")
        while self.running:
            try:
                closed: ClosedTrade = await asyncio.wait_for(
                    self.input_queue.get(), timeout=5.0
                )
                self.status = "learning"
                await self._process_closed_trade(closed)
                self.status = "waiting"
            except asyncio.TimeoutError:
                continue
            except Exception as e:
                logger.error(f"LearningAgent error: {e}", exc_info=True)
                self.status = "error"
                await asyncio.sleep(2)

    async def stop(self):
        self.running = False
        self.status = "stopped"

    async def _process_closed_trade(self, trade: ClosedTrade):
        postmortem = None

        # Postmortem on losses
        if trade.pnl_usdt < 0:
            logger.info(f"[LearningAgent] Running postmortem for {trade.symbol}")
            postmortem = await asyncio.get_event_loop().run_in_executor(
                None,
                lambda: self.claude.postmortem_analysis(trade.__dict__)
            )
            pm_text = (
                f"📋 <b>POSTMORTEM — {trade.symbol}</b>\n"
                f"Loss: ${trade.pnl_usdt:.2f}\n\n"
            )
            if postmortem:
                for i, point in enumerate(postmortem.get("points", []), 1):
                    pm_text += f"{i}. {point}\n"
                pm_text += f"\nAgent at fault: {postmortem.get('agent_at_fault', '?')}\n"
                pm_text += f"Lesson: {postmortem.get('lesson', '?')}"
            await self.telegram.send_text(pm_text)

        # Save to DB
        self._save_trade(trade, postmortem)
        self._update_daily_performance(trade)

        self.trades_since_retrain += 1
        retrain_every = self.learn_cfg.get("retrain_every_n_trades", 50)
        if self.trades_since_retrain >= retrain_every:
            logger.info("[LearningAgent] Triggering XGBoost retrain...")
            asyncio.create_task(self._retrain_model())
            self.trades_since_retrain = 0

    def _save_trade(self, trade: ClosedTrade, postmortem: Optional[dict]):
        conn = sqlite3.connect(self._db_path())
        try:
            conn.execute("""
                INSERT INTO trades (
                    symbol, direction, entry_price, exit_price,
                    position_size_usdt, pnl_usdt, pnl_percent,
                    close_reason, duration, opened_at, closed_at, order_id,
                    postmortem
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
            """, (
                trade.symbol,
                trade.direction,
                trade.entry_price,
                trade.exit_price,
                trade.position_size_usdt,
                trade.pnl_usdt,
                trade.pnl_percent,
                trade.close_reason,
                trade.duration,
                trade.opened_at,
                trade.closed_at,
                trade.order_id,
                json.dumps(postmortem) if postmortem else None,
            ))
            conn.commit()
        except Exception as e:
            logger.error(f"DB save error: {e}")
        finally:
            conn.close()

    def _update_daily_performance(self, trade: ClosedTrade):
        date = datetime.fromtimestamp(trade.closed_at).strftime("%Y-%m-%d")
        conn = sqlite3.connect(self._db_path())
        try:
            row = conn.execute(
                "SELECT * FROM performance_daily WHERE date=?", (date,)
            ).fetchone()
            if row:
                trades = row[1] + 1
                wins = row[2] + (1 if trade.pnl_usdt > 0 else 0)
                losses = row[3] + (1 if trade.pnl_usdt < 0 else 0)
                pnl = row[4] + trade.pnl_usdt
                win_rate = wins / trades * 100
                gross_profit = conn.execute(
                    "SELECT SUM(pnl_usdt) FROM trades WHERE date(datetime(closed_at,'unixepoch'))=? AND pnl_usdt>0", (date,)
                ).fetchone()[0] or 0
                gross_loss = abs(conn.execute(
                    "SELECT SUM(pnl_usdt) FROM trades WHERE date(datetime(closed_at,'unixepoch'))=? AND pnl_usdt<0", (date,)
                ).fetchone()[0] or 1)
                profit_factor = gross_profit / gross_loss if gross_loss else 0
                conn.execute(
                    "UPDATE performance_daily SET trades=?,wins=?,losses=?,pnl_usdt=?,win_rate=?,profit_factor=? WHERE date=?",
                    (trades, wins, losses, pnl, win_rate, profit_factor, date)
                )
            else:
                wins = 1 if trade.pnl_usdt > 0 else 0
                losses = 1 if trade.pnl_usdt < 0 else 0
                conn.execute(
                    "INSERT INTO performance_daily (date,trades,wins,losses,pnl_usdt,win_rate,profit_factor) VALUES (?,1,?,?,?,?,?)",
                    (date, wins, losses, trade.pnl_usdt, wins * 100, 0)
                )
            conn.commit()
        except Exception as e:
            logger.error(f"Daily performance update error: {e}")
        finally:
            conn.close()

    async def _retrain_model(self):
        """Retrain XGBoost on all historical trade data."""
        self.status = "retraining"
        try:
            min_samples = self.learn_cfg.get("min_training_samples", 100)
            conn = sqlite3.connect(self._db_path())
            df = pd.read_sql_query(
                "SELECT * FROM trades WHERE rsi IS NOT NULL ORDER BY opened_at",
                conn
            )
            conn.close()

            if len(df) < min_samples:
                logger.info(f"[LearningAgent] Not enough samples to retrain ({len(df)}/{min_samples})")
                return

            # Label: 1 if trade was profitable
            df["label"] = (df["pnl_usdt"] > 0).astype(int)

            feature_cols = [
                "rsi", "macd", "sentiment_score", "xgb_confidence",
                "llm_confidence", "volume_spike"
            ]
            available = [c for c in feature_cols if c in df.columns]
            if len(available) < 3:
                logger.warning("[LearningAgent] Not enough feature columns for retraining")
                return

            X = df[available].fillna(0).values
            y = df["label"].values

            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42
            )

            model = XGBClassifier(
                n_estimators=100,
                max_depth=4,
                learning_rate=0.1,
                use_label_encoder=False,
                eval_metric="logloss",
                verbosity=0,
            )
            model.fit(X_train, y_train)
            acc = accuracy_score(y_test, model.predict(X_test))

            model_path = self.config.get("prediction", {}).get(
                "xgboost_model_path", "models/xgboost_model.pkl"
            )
            os.makedirs(os.path.dirname(model_path), exist_ok=True)
            joblib.dump(model, model_path)
            logger.info(f"[LearningAgent] Model retrained. Accuracy: {acc:.2%}. Saved to {model_path}")
            await self.telegram.send_text(
                f"🤖 <b>Model Retrained</b>\nSamples: {len(df)}\nAccuracy: {acc:.2%}"
            )
        except Exception as e:
            logger.error(f"Retrain error: {e}", exc_info=True)
        finally:
            self.status = "waiting"

    def _schedule_weekly_report(self):
        """Schedule weekly report — checked in background loop."""
        self._last_weekly_report = time.time()

    async def maybe_send_weekly_report(self):
        """Call this periodically from main loop."""
        seconds_per_week = 7 * 24 * 3600
        if time.time() - self._last_weekly_report >= seconds_per_week:
            await self._send_weekly_report()
            self._last_weekly_report = time.time()

    async def _send_weekly_report(self):
        """Generate and send weekly performance report."""
        try:
            conn = sqlite3.connect(self._db_path())
            week_ago = time.time() - 7 * 86400
            trades_df = pd.read_sql_query(
                "SELECT * FROM trades WHERE closed_at >= ?", conn, params=(week_ago,)
            )
            conn.close()

            if trades_df.empty:
                await self.telegram.send_text("📊 No trades this week.")
                return

            wins = (trades_df["pnl_usdt"] > 0).sum()
            losses = (trades_df["pnl_usdt"] < 0).sum()
            total = len(trades_df)
            win_rate = wins / total * 100 if total else 0
            total_pnl = trades_df["pnl_usdt"].sum()
            gross_profit = trades_df[trades_df["pnl_usdt"] > 0]["pnl_usdt"].sum()
            gross_loss = abs(trades_df[trades_df["pnl_usdt"] < 0]["pnl_usdt"].sum())
            profit_factor = gross_profit / gross_loss if gross_loss else 0
            avg_rr = trades_df["pnl_percent"].mean()
            max_dd = trades_df["pnl_usdt"].cumsum().min()

            report = (
                f"📈 <b>WEEKLY REPORT</b>\n"
                f"Period: {datetime.fromtimestamp(week_ago).strftime('%d %b')} – Today\n\n"
                f"Trades: {total} (W:{wins} / L:{losses})\n"
                f"Win Rate: <b>{win_rate:.1f}%</b>\n"
                f"Total PnL: <b>${total_pnl:.2f}</b>\n"
                f"Profit Factor: <b>{profit_factor:.2f}</b>\n"
                f"Avg Return: {avg_rr:.2f}%\n"
                f"Max Drawdown: ${max_dd:.2f}"
            )
            await self.telegram.send_text(report)

            # Save HTML report
            html = self._generate_html_report(trades_df, win_rate, total_pnl, profit_factor)
            report_path = f"reports/weekly_{datetime.now().strftime('%Y%m%d')}.html"
            with open(report_path, "w", encoding="utf-8") as f:
                f.write(html)
            logger.info(f"[LearningAgent] Weekly report saved: {report_path}")

        except Exception as e:
            logger.error(f"Weekly report error: {e}")

    def _generate_html_report(self, df: pd.DataFrame, win_rate: float,
                               total_pnl: float, profit_factor: float) -> str:
        rows = ""
        for _, row in df.iterrows():
            color = "green" if row["pnl_usdt"] > 0 else "red"
            rows += (
                f"<tr>"
                f"<td>{row['symbol']}</td>"
                f"<td>{row['direction']}</td>"
                f"<td>{row['entry_price']:.4f}</td>"
                f"<td>{row['exit_price']:.4f}</td>"
                f"<td style='color:{color}'>${row['pnl_usdt']:.2f} ({row['pnl_percent']:.2f}%)</td>"
                f"<td>{row['close_reason']}</td>"
                f"<td>{row['duration']}</td>"
                f"</tr>\n"
            )
        return f"""<!DOCTYPE html>
<html><head><title>Trading Bot Weekly Report</title>
<style>body{{font-family:Arial;background:#1a1a2e;color:#eee}}
table{{width:100%;border-collapse:collapse}}
th,td{{padding:8px;border:1px solid #444;text-align:center}}
th{{background:#16213e}}h1,h2{{color:#0f3460}}</style></head>
<body>
<h1>Weekly Performance Report</h1>
<h2>Summary</h2>
<p>Total Trades: {len(df)} | Win Rate: {win_rate:.1f}% |
   Total PnL: ${total_pnl:.2f} | Profit Factor: {profit_factor:.2f}</p>
<h2>Trades</h2>
<table><tr><th>Symbol</th><th>Dir</th><th>Entry</th><th>Exit</th>
<th>PnL</th><th>Reason</th><th>Duration</th></tr>
{rows}</table></body></html>"""

    def get_stats(self) -> dict:
        """Get performance statistics for dashboard."""
        try:
            conn = sqlite3.connect(self._db_path())
            df = pd.read_sql_query("SELECT * FROM trades ORDER BY closed_at DESC", conn)
            conn.close()
            if df.empty:
                return {}
            wins = (df["pnl_usdt"] > 0).sum()
            total = len(df)
            total_pnl = df["pnl_usdt"].sum()
            gross_profit = df[df["pnl_usdt"] > 0]["pnl_usdt"].sum()
            gross_loss = abs(df[df["pnl_usdt"] < 0]["pnl_usdt"].sum())
            equity_curve = df["pnl_usdt"].cumsum().tolist()
            return {
                "total_trades": total,
                "win_rate": wins / total * 100 if total else 0,
                "total_pnl": total_pnl,
                "profit_factor": gross_profit / gross_loss if gross_loss else 0,
                "max_drawdown": min(equity_curve) if equity_curve else 0,
                "equity_curve": equity_curve,
                "recent_trades": df.head(20).to_dict("records"),
            }
        except Exception as e:
            logger.error(f"get_stats error: {e}")
            return {}
