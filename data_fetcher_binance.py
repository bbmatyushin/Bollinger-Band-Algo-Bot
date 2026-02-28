"""
data_fetcher.py — Загрузка исторических и текущих свечей
Использует Binance Futures API для загрузки истории (без API-ключа, публичный эндпоинт).
Bybit используется только для торговых операций.
"""

import time
import datetime
import logging

import pandas as pd
from binance.client import Client as BinanceClient

import config

logger = logging.getLogger(__name__)

# Глобальный клиент Binance (без ключей — только публичные данные)
_binance_client: BinanceClient | None = None


def get_binance_client() -> BinanceClient:
    global _binance_client
    if _binance_client is None:
        _binance_client = BinanceClient()
    return _binance_client


def fetch_klines_paged(
    symbol: str = None,
    interval: str = None,
    total_bars: int = None,
    delay: float | None = None,
) -> pd.DataFrame:
    """
    Постраничная загрузка свечей с Binance Futures.
    Загружает до `total_bars` свечей, двигаясь назад по времени.

    Параметры:
        symbol    — торговый инструмент (например, "ETHUSDT")
        interval  — таймфрейм Binance ("1m","5m","15m","1h","4h","1d")
        total_bars — сколько свечей загрузить

    Возвращает DataFrame с колонками:
        timestamp, open, high, low, close, volume
    """
    symbol = symbol or config.SYMBOL
    interval = interval or config.INTERVAL_BINANCE
    total_bars = total_bars or config.TOTAL_BARS
    delay = delay or config.REQUEST_DELAY

    client = get_binance_client()
    limit = 1000
    data: list = []
    end_time: int | None = None  # None = самая последняя свеча

    logger.info(f"Загружаем {total_bars} свечей {symbol} {interval} с Binance...")

    while len(data) < total_bars:
        bars_to_fetch = min(limit, total_bars - len(data))
        try:
            kwargs: dict = dict(
                symbol=symbol,
                interval=interval,
                limit=bars_to_fetch,
            )
            if end_time is not None:
                kwargs["endTime"] = end_time

            klines = client.futures_klines(**kwargs)
        except Exception as e:
            logger.error(f"Ошибка Binance API: {e}")
            break

        if not klines:
            break

        data = klines + data          # prepend: старые свечи в начало
        end_time = klines[0][0] - 1   # сдвигаемся назад по времени
        time.sleep(delay)

    if not data:
        raise RuntimeError("Не удалось загрузить свечи с Binance")

    df = pd.DataFrame(
        data,
        columns=[
            "timestamp", "open", "high", "low", "close", "volume",
            "close_time", "quote_asset_volume", "number_of_trades",
            "taker_buy_base", "taker_buy_quote", "ignore",
        ],
    )
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    for col in ("open", "high", "low", "close", "volume"):
        df[col] = df[col].astype(float)

    df = (
        df.drop_duplicates("timestamp")
        .sort_values("timestamp")
        .reset_index(drop=True)
    )
    logger.info(f"Загружено {len(df)} свечей. Последняя: {df['timestamp'].iloc[-1]}, close={df['close'].iloc[-1]}")
    return df[["timestamp", "open", "high", "low", "close", "volume"]]


def get_last_closed_candle(df_history: pd.DataFrame) -> pd.DataFrame | None:
    """
    Получить последнюю ЗАКРЫТУЮ свечу.
    Загружает последние несколько свечей и добавляет в df_history.

    Возвращает обновлённый DataFrame или None, если свеча ещё не закрыта.
    """
    try:
        new_candles = fetch_klines_paged(total_bars=200)
    except Exception as e:
        logger.error(f"Ошибка обновления свечей: {e}")
        return None

    # Последняя строка может быть незакрытой — берём предпоследнюю
    interval_sec = _interval_to_seconds(config.INTERVAL_BINANCE)
    now = datetime.datetime.now(datetime.timezone.utc)

    # Проверяем последнюю свечу — закрыта ли она
    last_candle = new_candles.iloc[-1]
    elapsed = (now - last_candle["timestamp"].to_pydatetime()).total_seconds()

    if elapsed < interval_sec:
        # Свеча ещё не закрыта — явно отрезаем её до конкатенации
        new_candles = new_candles.iloc[:-1].copy()
        logger.debug(f"Незакрытая свеча отрезана. Последняя закрытая: {new_candles.iloc[-1]['timestamp']}")
    else:
        logger.debug(f"Все свечи закрыты. Последняя: {last_candle['timestamp']}")

    if new_candles.empty:
        return None

    # Объединяем историю с новыми данными
    combined = (
        pd.concat([df_history, new_candles])
        .drop_duplicates("timestamp", keep="last")
        .sort_values("timestamp")
        .reset_index(drop=True)
    )

    # Ограничиваем по TOTAL_BARS
    if len(combined) > config.TOTAL_BARS:
        combined = combined.tail(config.TOTAL_BARS).reset_index(drop=True)

    logger.debug(
        f"[-3] {combined.iloc[-3]['timestamp']} close={combined.iloc[-3]['close']} | "
        f"[-2] {combined.iloc[-2]['timestamp']} close={combined.iloc[-2]['close']} | "
        f"[-1] {combined.iloc[-1]['timestamp']} close={combined.iloc[-1]['close']}"
    )

    return combined


def _interval_to_seconds(interval: str) -> int:
    """Конвертировать строковый интервал Binance в секунды."""
    mapping = {
        "1m": 60, "3m": 180, "5m": 300, "15m": 900, "30m": 1800,
        "1h": 3600, "2h": 7200, "4h": 14400, "6h": 21600, "12h": 43200,
        "1d": 86400, "1w": 604800,
    }
    return mapping.get(interval, 300)
