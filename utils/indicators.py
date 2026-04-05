"""
Technical Indicators — RSI, MACD, Bollinger Bands, EMA, VWAP.
Uses pandas + ta library. Input: list of OHLCV klines from Binance.
"""
import logging
from dataclasses import dataclass
from typing import Optional
import numpy as np
import pandas as pd
import ta

logger = logging.getLogger(__name__)


@dataclass
class IndicatorSnapshot:
    symbol: str
    timeframe: str
    timestamp: float

    close: float
    high: float
    low: float
    volume: float

    rsi: Optional[float] = None
    macd: Optional[float] = None
    macd_signal: Optional[float] = None
    macd_hist: Optional[float] = None

    bb_upper: Optional[float] = None
    bb_middle: Optional[float] = None
    bb_lower: Optional[float] = None
    bb_pct: Optional[float] = None    # Where price is within bands (0-1)

    ema20: Optional[float] = None
    ema50: Optional[float] = None
    ema200: Optional[float] = None

    vwap: Optional[float] = None
    volume_sma: Optional[float] = None
    volume_ratio: Optional[float] = None  # current vol / avg vol

    atr: Optional[float] = None           # Average True Range

    trend: Optional[str] = None           # "uptrend" | "downtrend" | "sideways"

    def to_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if v is not None}


def klines_to_df(klines: list) -> pd.DataFrame:
    """Convert Binance klines list to a DataFrame."""
    if not klines:
        return pd.DataFrame()
    cols = [
        "open_time", "open", "high", "low", "close", "volume",
        "close_time", "quote_volume", "trades",
        "taker_buy_base", "taker_buy_quote", "ignore",
    ]
    df = pd.DataFrame(klines, columns=cols)
    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = pd.to_numeric(df[c])
    df["open_time"] = pd.to_numeric(df["open_time"])
    df = df.sort_values("open_time").reset_index(drop=True)
    return df


def compute_indicators(
    df: pd.DataFrame,
    symbol: str,
    timeframe: str,
    rsi_period: int = 14,
    macd_fast: int = 12,
    macd_slow: int = 26,
    macd_signal_period: int = 9,
    bb_period: int = 20,
    bb_std: float = 2.0,
    ema_periods: list = None,
    vwap_window: int = 14,
) -> Optional[IndicatorSnapshot]:
    """Compute all indicators from a kline DataFrame. Returns latest snapshot."""
    if ema_periods is None:
        ema_periods = [20, 50, 200]
    if df.empty or len(df) < max(bb_period, macd_slow + macd_signal_period, ema_periods[-1], vwap_window) + 10:
        logger.warning(f"Not enough data for indicators: {symbol} {timeframe} ({len(df)} candles)")
        return None

    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    # RSI
    rsi_series = ta.momentum.RSIIndicator(close=close, window=rsi_period).rsi()

    # MACD
    macd_obj = ta.trend.MACD(
        close=close, window_slow=macd_slow, window_fast=macd_fast, window_sign=macd_signal_period
    )
    macd_series = macd_obj.macd()
    macd_sig = macd_obj.macd_signal()
    macd_hist_series = macd_obj.macd_diff()

    # Bollinger Bands
    bb = ta.volatility.BollingerBands(close=close, window=bb_period, window_dev=bb_std)
    bb_upper = bb.bollinger_hband()
    bb_middle = bb.bollinger_mavg()
    bb_lower = bb.bollinger_lband()
    bb_pband = bb.bollinger_pband()

    # EMAs
    ema_values = {}
    for period in ema_periods:
        if len(df) >= period:
            ema_values[period] = ta.trend.EMAIndicator(close=close, window=period).ema_indicator()

    # VWAP (approximate with rolling window)
    typical_price = (high + low + close) / 3
    tp_vol = typical_price * volume
    vwap_series = tp_vol.rolling(vwap_window).sum() / volume.rolling(vwap_window).sum()

    # ATR
    atr_series = ta.volatility.AverageTrueRange(high=high, low=low, close=close, window=14).average_true_range()

    # Volume ratio
    vol_sma = volume.rolling(20).mean()
    vol_ratio = volume / vol_sma

    # Latest values
    i = -1
    last_close = float(close.iloc[i])
    last_ema20 = float(ema_values.get(20, pd.Series([None])).iloc[i]) if 20 in ema_values else None
    last_ema50 = float(ema_values.get(50, pd.Series([None])).iloc[i]) if 50 in ema_values else None
    last_ema200 = float(ema_values.get(200, pd.Series([None])).iloc[i]) if 200 in ema_values else None

    # Trend determination
    trend = "sideways"
    if last_ema20 and last_ema50 and last_ema200:
        if last_ema20 > last_ema50 > last_ema200 and last_close > last_ema20:
            trend = "uptrend"
        elif last_ema20 < last_ema50 < last_ema200 and last_close < last_ema20:
            trend = "downtrend"

    snap = IndicatorSnapshot(
        symbol=symbol,
        timeframe=timeframe,
        timestamp=float(df["open_time"].iloc[i]) / 1000,
        close=last_close,
        high=float(high.iloc[i]),
        low=float(low.iloc[i]),
        volume=float(volume.iloc[i]),
        rsi=_safe_float(rsi_series.iloc[i]),
        macd=_safe_float(macd_series.iloc[i]),
        macd_signal=_safe_float(macd_sig.iloc[i]),
        macd_hist=_safe_float(macd_hist_series.iloc[i]),
        bb_upper=_safe_float(bb_upper.iloc[i]),
        bb_middle=_safe_float(bb_middle.iloc[i]),
        bb_lower=_safe_float(bb_lower.iloc[i]),
        bb_pct=_safe_float(bb_pband.iloc[i]),
        ema20=last_ema20,
        ema50=last_ema50,
        ema200=last_ema200,
        vwap=_safe_float(vwap_series.iloc[i]),
        volume_sma=_safe_float(vol_sma.iloc[i]),
        volume_ratio=_safe_float(vol_ratio.iloc[i]),
        atr=_safe_float(atr_series.iloc[i]),
        trend=trend,
    )
    return snap


def _safe_float(val) -> Optional[float]:
    try:
        f = float(val)
        return None if np.isnan(f) else f
    except Exception:
        return None


def detect_volume_spike(df: pd.DataFrame, threshold: float = 2.0) -> bool:
    """Returns True if last candle volume > threshold * average volume."""
    if len(df) < 20:
        return False
    avg = df["volume"].rolling(20).mean().iloc[-1]
    last = df["volume"].iloc[-1]
    return last > threshold * avg


def detect_unusual_move(df: pd.DataFrame, threshold_pct: float = 0.5) -> bool:
    """Returns True if last candle body > threshold_pct %."""
    if df.empty:
        return False
    last = df.iloc[-1]
    body_pct = abs(float(last["close"]) - float(last["open"])) / float(last["open"]) * 100
    return body_pct > threshold_pct


def compute_features_for_ml(snap: IndicatorSnapshot, sentiment_score: float = 0) -> dict:
    """Convert indicator snapshot to feature dict for XGBoost."""
    if snap is None:
        return {}
    return {
        "rsi": snap.rsi or 50,
        "macd": snap.macd or 0,
        "macd_signal": snap.macd_signal or 0,
        "macd_hist": snap.macd_hist or 0,
        "bb_pct": snap.bb_pct or 0.5,
        "ema20_dist": ((snap.close - snap.ema20) / snap.close * 100) if snap.ema20 else 0,
        "ema50_dist": ((snap.close - snap.ema50) / snap.close * 100) if snap.ema50 else 0,
        "ema200_dist": ((snap.close - snap.ema200) / snap.close * 100) if snap.ema200 else 0,
        "vwap_dist": ((snap.close - snap.vwap) / snap.close * 100) if snap.vwap else 0,
        "volume_ratio": snap.volume_ratio or 1,
        "atr_pct": (snap.atr / snap.close * 100) if snap.atr else 0,
        "sentiment_score": sentiment_score,
        "trend_uptrend": 1 if snap.trend == "uptrend" else 0,
        "trend_downtrend": 1 if snap.trend == "downtrend" else 0,
    }
