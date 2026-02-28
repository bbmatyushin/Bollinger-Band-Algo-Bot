"""
data_fetcher.py — Загрузка свечей с Bybit (без API-ключей, публичный эндпоинт)
Поддерживаемые значения Bybit: "1", "3", "5", "15", "30", "60", "120", "240", "360", "720", "D", "W".
"""

import time
import datetime
import logging

import pandas as pd
from pybit.unified_trading import HTTP

import config

logger = logging.getLogger(__name__)

# Публичный клиент Bybit — ключи не нужны для получения свечей
_bybit_public = HTTP(testnet=config.BYBIT_TESTNET)


def fetch_klines_paged(
    symbol: str = None,
    interval: str = None,
    total_bars: int = None,
    delay: float | None = None,
) -> pd.DataFrame:
    """
    Постраничная загрузка свечей с Bybit.
    Bybit отдаёт максимум 1000 свечей за запрос и движется от новых к старым.
    """
    symbol    = symbol    or config.SYMBOL
    interval  = interval  or config.INTERVAL_BYBIT
    total_bars = total_bars or config.TOTAL_BARS
    delay = delay         or config.REQUEST_DELAY

    data = []
    end_time = None  # None = с самой последней свечи

    logger.info(f"Загружаем {total_bars} свечей {symbol} {interval}m с Bybit...")

    while len(data) < total_bars:
        bars_to_fetch = min(1000, total_bars - len(data))
        for attempt in range(config.MAX_RETRIES):
            try:
                kwargs = dict(
                    category="linear",
                    symbol=symbol,
                    interval=interval,
                    limit=bars_to_fetch,
                )
                if end_time is not None:
                    kwargs["end"] = end_time

                resp = _bybit_public.get_kline(**kwargs)
                klines = resp["result"]["list"]  # Bybit возвращает от новых к старым
                break  # успех — выходим из retry-цикла
            except Exception as e:
                err = str(e)
                if "10006" in err or "Rate Limit" in err or "Too many" in err:
                    wait = 2 ** attempt  # 1, 2, 4, 8, 16 секунд
                    logger.warning(f"Rate limit, ждём {wait}с (попытка {attempt + 1}/{config.MAX_RETRIES})...")
                    time.sleep(wait)
                else:
                    logger.error(f"Ошибка Bybit API: {e}")
                    break
        else:
            logger.error("Превышено число попыток, останавливаем загрузку")
            break

        if not klines:
            break

        data = data + klines                    # добавляем в конец (они уже от новых к старым)
        end_time = int(klines[-1][0]) - 1       # сдвигаемся к более старым свечам
        time.sleep(delay)

    if not data:
        raise RuntimeError("Не удалось загрузить свечи с Bybit")

    df = pd.DataFrame(data, columns=[
        "timestamp", "open", "high", "low", "close", "volume", "turnover"
    ])
    df["timestamp"] = pd.to_datetime(df["timestamp"].astype(int), unit="ms", utc=True)
    for col in ("open", "high", "low", "close", "volume"):
        df[col] = df[col].astype(float)

    df = (
        df.drop_duplicates("timestamp")
        .sort_values("timestamp")          # сортируем от старых к новым
        .reset_index(drop=True)
    )

    logger.info(f"Загружено {len(df)} свечей. Последняя: {df['timestamp'].iloc[-1]} Close={df['close'].iloc[-1]}")
    logger.debug(f"Предпоследняя: {df['timestamp'].iloc[-2]} Close={df['close'].iloc[-2]}")

    return df[["timestamp", "open", "high", "low", "close", "volume"]]


def get_last_closed_candle(df_history: pd.DataFrame) -> pd.DataFrame | None:
    """
    Получить последние свечи и обновить историю.
    Возвращает обновлённый DataFrame или None если свеча ещё не закрыта.
    """
    try:
        new_candles = fetch_klines_paged(total_bars=200)
    except Exception as e:
        logger.error(f"Ошибка обновления свечей: {e}")
        return None

    interval_sec = int(config.INTERVAL_BYBIT) * 60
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


if __name__ == '__main__':
    fetch_klines_paged()