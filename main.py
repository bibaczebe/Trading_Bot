"""
TRADING BOT — Main Orchestrator
Boots all 6 agents, wires queues, handles graceful shutdown.

Usage:
    python main.py
    python main.py --mode testnet
    python main.py --mode mainnet
"""
import asyncio
import logging
import logging.handlers
import os
import sys
import signal
import argparse
from dotenv import load_dotenv
import yaml

# ── Load environment ───────────────────────────────────────────────────────
load_dotenv()

# ── Load config ────────────────────────────────────────────────────────────
with open("config.yaml", "r", encoding="utf-8") as f:
    CONFIG = yaml.safe_load(f)


def setup_logging(config: dict):
    log_cfg = config.get("logging", {})
    level = getattr(logging, log_cfg.get("level", "INFO"))
    log_file = log_cfg.get("log_file", "logs/system.log")
    os.makedirs(os.path.dirname(log_file), exist_ok=True)

    fmt = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    root = logging.getLogger()
    root.setLevel(level)

    # Console handler
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    root.addHandler(ch)

    # File handler (rotating)
    fh = logging.handlers.RotatingFileHandler(
        log_file,
        maxBytes=log_cfg.get("max_bytes", 10_485_760),
        backupCount=log_cfg.get("backup_count", 5),
        encoding="utf-8",
    )
    fh.setFormatter(fmt)
    root.addHandler(fh)


logger = logging.getLogger("main")


async def main(mode: str):
    CONFIG["mode"] = mode
    testnet = mode == "testnet"

    # ── Select API keys ────────────────────────────────────────────────────
    if testnet:
        api_key = os.getenv("BINANCE_TESTNET_KEY", "")
        api_secret = os.getenv("BINANCE_TESTNET_SECRET", "")
    else:
        api_key = os.getenv("BINANCE_API_KEY", "")
        api_secret = os.getenv("BINANCE_API_SECRET", "")

    anthropic_key = os.getenv("ANTHROPIC_API_KEY", "")
    news_key = os.getenv("NEWS_API_KEY", "")
    tg_token = os.getenv("TELEGRAM_BOT_TOKEN", "")
    tg_chat_id = os.getenv("TELEGRAM_CHAT_ID", "")

    logger.info(f"{'='*60}")
    logger.info(f"TRADING BOT starting in {mode.upper()} mode")
    logger.info(f"{'='*60}")

    # ── Imports (here to avoid circular at module level) ──────────────────
    from utils.binance_client import BinanceClient
    from utils.telegram_notifier import TelegramNotifier
    from utils.claude_client import ClaudeClient
    from utils.rss_parser import RSSParser
    from agents.scan_agent import ScanAgent
    from agents.research_agent import ResearchAgent
    from agents.prediction_agent import PredictionAgent
    from agents.risk_agent import RiskAgent
    from agents.execution_agent import ExecutionAgent
    from agents.learning_agent import LearningAgent

    # ── Initialize utilities ───────────────────────────────────────────────
    binance = BinanceClient(CONFIG, testnet=testnet)
    await binance.connect(api_key, api_secret)

    telegram = TelegramNotifier(
        token=tg_token,
        chat_id=tg_chat_id,
        enabled=CONFIG.get("telegram", {}).get("enabled", True),
    )

    claude = ClaudeClient(
        api_key=anthropic_key,
        model=CONFIG.get("claude", {}).get("model", "claude-sonnet-4-6"),
        max_tokens=CONFIG.get("claude", {}).get("max_tokens", 1024),
        temperature=CONFIG.get("claude", {}).get("temperature", 0.3),
    )

    feeds = CONFIG.get("research", {}).get("rss_feeds", [])
    rss = RSSParser(feeds=feeds, newsapi_key=news_key)

    # ── Create inter-agent queues ──────────────────────────────────────────
    # Scan → Research → Prediction → Risk → Execution → Learning
    scan_to_research: asyncio.Queue = asyncio.Queue(maxsize=50)
    research_to_prediction: asyncio.Queue = asyncio.Queue(maxsize=50)
    prediction_to_risk: asyncio.Queue = asyncio.Queue(maxsize=20)
    risk_to_execution: asyncio.Queue = asyncio.Queue(maxsize=20)
    execution_to_learning: asyncio.Queue = asyncio.Queue(maxsize=100)

    # ── Initialize agents ──────────────────────────────────────────────────
    scan_agent = ScanAgent(CONFIG, binance, scan_to_research)
    research_agent = ResearchAgent(CONFIG, rss, claude, scan_to_research, research_to_prediction)
    prediction_agent = PredictionAgent(CONFIG, claude, research_to_prediction, prediction_to_risk)
    risk_agent = RiskAgent(CONFIG, binance, telegram, prediction_to_risk, risk_to_execution)
    execution_agent = ExecutionAgent(
        CONFIG, binance, telegram, risk_agent, risk_to_execution, execution_to_learning
    )
    learning_agent = LearningAgent(CONFIG, binance, claude, telegram, execution_to_learning)

    # ── Store agents for dashboard access ─────────────────────────────────
    AGENTS = {
        "scan": scan_agent,
        "research": research_agent,
        "prediction": prediction_agent,
        "risk": risk_agent,
        "execution": execution_agent,
        "learning": learning_agent,
    }

    # Save agent refs globally for dashboard
    import builtins
    builtins.TRADING_BOT_AGENTS = AGENTS
    builtins.TRADING_BOT_BINANCE = binance

    # ── Startup notification ───────────────────────────────────────────────
    await telegram.send_text(
        f"🚀 <b>Trading Bot Started</b>\n"
        f"Mode: <b>{'TESTNET 🟡' if testnet else 'MAINNET 🔴'}</b>\n"
        f"Pairs: {', '.join(CONFIG.get('symbols', []))}"
    )

    # ── Weekly report scheduler ────────────────────────────────────────────
    async def weekly_report_loop():
        while True:
            await asyncio.sleep(3600)  # check every hour
            try:
                await learning_agent.maybe_send_weekly_report()
            except Exception as e:
                logger.error(f"Weekly report loop error: {e}")

    # ── Run all agents concurrently ────────────────────────────────────────
    tasks = [
        asyncio.create_task(scan_agent.run(), name="scan_agent"),
        asyncio.create_task(research_agent.run(), name="research_agent"),
        asyncio.create_task(prediction_agent.run(), name="prediction_agent"),
        asyncio.create_task(risk_agent.run(), name="risk_agent"),
        asyncio.create_task(execution_agent.run(), name="execution_agent"),
        asyncio.create_task(learning_agent.run(), name="learning_agent"),
        asyncio.create_task(weekly_report_loop(), name="weekly_report"),
    ]

    logger.info("All agents running. Press Ctrl+C to stop.")

    # ── Graceful shutdown ──────────────────────────────────────────────────
    loop = asyncio.get_event_loop()
    stop_event = asyncio.Event()

    def _signal_handler():
        logger.info("Shutdown signal received.")
        stop_event.set()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, _signal_handler)
        except NotImplementedError:
            pass  # Windows fallback

    try:
        await stop_event.wait()
    except KeyboardInterrupt:
        pass
    finally:
        logger.info("Shutting down agents...")
        for agent in [scan_agent, research_agent, prediction_agent,
                      risk_agent, execution_agent, learning_agent]:
            await agent.stop()

        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

        await binance.close()
        await telegram.send_text("🛑 <b>Trading Bot Stopped</b>")
        logger.info("Trading Bot stopped cleanly.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Trading Bot")
    parser.add_argument(
        "--mode",
        choices=["testnet", "mainnet"],
        default=None,
        help="Override mode from config.yaml",
    )
    args = parser.parse_args()

    setup_logging(CONFIG)

    mode = args.mode or CONFIG.get("mode", "testnet")
    try:
        asyncio.run(main(mode))
    except KeyboardInterrupt:
        pass
