"""
Binance API Wrapper — supports testnet and mainnet Futures.
"""
import asyncio
import logging
from typing import Optional
from binance import AsyncClient, Client
from binance.exceptions import BinanceAPIException

logger = logging.getLogger(__name__)

TESTNET_URL = "https://testnet.binancefuture.com"
MAINNET_FUTURES_URL = "https://fapi.binance.com"


class BinanceClient:
    def __init__(self, config: dict, testnet: bool = True):
        self.config = config
        self.testnet = testnet
        self.client: Optional[AsyncClient] = None
        self._sync_client: Optional[Client] = None

    async def connect(self, api_key: str, api_secret: str):
        self.client = await AsyncClient.create(
            api_key=api_key,
            api_secret=api_secret,
            testnet=self.testnet,
        )
        logger.info(f"Binance {'Testnet' if self.testnet else 'Mainnet'} connected.")

    async def close(self):
        if self.client:
            await self.client.close_connection()

    # ── Market Data ────────────────────────────────────────────────────────

    async def get_futures_klines(self, symbol: str, interval: str, limit: int = 200):
        """Return OHLCV list for futures symbol."""
        try:
            return await self.client.futures_klines(
                symbol=symbol, interval=interval, limit=limit
            )
        except BinanceAPIException as e:
            logger.error(f"get_futures_klines {symbol}: {e}")
            return []

    async def get_futures_ticker(self, symbol: str) -> dict:
        try:
            return await self.client.futures_symbol_ticker(symbol=symbol)
        except BinanceAPIException as e:
            logger.error(f"get_futures_ticker {symbol}: {e}")
            return {}

    async def get_order_book(self, symbol: str, limit: int = 20) -> dict:
        try:
            return await self.client.futures_order_book(symbol=symbol, limit=limit)
        except BinanceAPIException as e:
            logger.error(f"get_order_book {symbol}: {e}")
            return {}

    async def get_24h_stats(self, symbol: str) -> dict:
        try:
            return await self.client.futures_ticker(symbol=symbol)
        except BinanceAPIException as e:
            logger.error(f"get_24h_stats {symbol}: {e}")
            return {}

    async def get_all_futures_tickers(self) -> list:
        try:
            return await self.client.futures_ticker()
        except BinanceAPIException as e:
            logger.error(f"get_all_futures_tickers: {e}")
            return []

    # ── Account ────────────────────────────────────────────────────────────

    async def get_futures_account(self) -> dict:
        try:
            return await self.client.futures_account()
        except BinanceAPIException as e:
            logger.error(f"get_futures_account: {e}")
            return {}

    async def get_futures_balance(self) -> list:
        try:
            return await self.client.futures_account_balance()
        except BinanceAPIException as e:
            logger.error(f"get_futures_balance: {e}")
            return []

    async def get_usdt_balance(self) -> float:
        balances = await self.get_futures_balance()
        for b in balances:
            if b.get("asset") == "USDT":
                return float(b.get("availableBalance", 0))
        return 0.0

    async def get_open_positions(self) -> list:
        try:
            positions = await self.client.futures_position_information()
            return [p for p in positions if float(p.get("positionAmt", 0)) != 0]
        except BinanceAPIException as e:
            logger.error(f"get_open_positions: {e}")
            return []

    async def get_open_orders(self, symbol: Optional[str] = None) -> list:
        try:
            if symbol:
                return await self.client.futures_get_open_orders(symbol=symbol)
            return await self.client.futures_get_open_orders()
        except BinanceAPIException as e:
            logger.error(f"get_open_orders: {e}")
            return []

    # ── Orders ─────────────────────────────────────────────────────────────

    async def set_leverage(self, symbol: str, leverage: int) -> dict:
        try:
            return await self.client.futures_change_leverage(
                symbol=symbol, leverage=leverage
            )
        except BinanceAPIException as e:
            logger.error(f"set_leverage {symbol} x{leverage}: {e}")
            return {}

    async def place_market_order(
        self,
        symbol: str,
        side: str,  # "BUY" | "SELL"
        quantity: float,
    ) -> dict:
        try:
            return await self.client.futures_create_order(
                symbol=symbol,
                side=side,
                type=Client.ORDER_TYPE_MARKET,
                quantity=quantity,
            )
        except BinanceAPIException as e:
            logger.error(f"place_market_order {symbol} {side} {quantity}: {e}")
            return {}

    async def place_limit_order(
        self,
        symbol: str,
        side: str,
        quantity: float,
        price: float,
    ) -> dict:
        try:
            return await self.client.futures_create_order(
                symbol=symbol,
                side=side,
                type=Client.ORDER_TYPE_LIMIT,
                timeInForce="GTC",
                quantity=quantity,
                price=str(round(price, 2)),
            )
        except BinanceAPIException as e:
            logger.error(f"place_limit_order {symbol}: {e}")
            return {}

    async def place_stop_loss(
        self,
        symbol: str,
        side: str,  # Opposite of position side
        quantity: float,
        stop_price: float,
    ) -> dict:
        try:
            return await self.client.futures_create_order(
                symbol=symbol,
                side=side,
                type="STOP_MARKET",
                stopPrice=str(round(stop_price, 2)),
                quantity=quantity,
                reduceOnly=True,
            )
        except BinanceAPIException as e:
            logger.error(f"place_stop_loss {symbol}: {e}")
            return {}

    async def place_take_profit(
        self,
        symbol: str,
        side: str,
        quantity: float,
        stop_price: float,
    ) -> dict:
        try:
            return await self.client.futures_create_order(
                symbol=symbol,
                side=side,
                type="TAKE_PROFIT_MARKET",
                stopPrice=str(round(stop_price, 2)),
                quantity=quantity,
                reduceOnly=True,
            )
        except BinanceAPIException as e:
            logger.error(f"place_take_profit {symbol}: {e}")
            return {}

    async def cancel_order(self, symbol: str, order_id: int) -> dict:
        try:
            return await self.client.futures_cancel_order(
                symbol=symbol, orderId=order_id
            )
        except BinanceAPIException as e:
            logger.error(f"cancel_order {symbol} #{order_id}: {e}")
            return {}

    async def cancel_all_orders(self, symbol: str) -> dict:
        try:
            return await self.client.futures_cancel_all_open_orders(symbol=symbol)
        except BinanceAPIException as e:
            logger.error(f"cancel_all_orders {symbol}: {e}")
            return {}

    async def close_position_market(self, symbol: str, position_amt: float) -> dict:
        """Close position at market price."""
        side = "SELL" if position_amt > 0 else "BUY"
        quantity = abs(position_amt)
        return await self.place_market_order(symbol, side, quantity)

    async def get_historical_klines(
        self, symbol: str, interval: str, start_str: str, limit: int = 1000
    ) -> list:
        try:
            return await self.client.futures_historical_klines(
                symbol=symbol,
                interval=interval,
                start_str=start_str,
                limit=limit,
            )
        except BinanceAPIException as e:
            logger.error(f"get_historical_klines {symbol}: {e}")
            return []
