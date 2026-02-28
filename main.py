"""
main.py — Основной торговый бот (live-режим)

Запуск:
    python main.py

Алгоритм:
1. Загружает историю свечей с Binance Futures (публичный API)
2. Каждые 5 минут проверяет новую закрытую свечу
3. Пересчитывает индикаторы: BB, RSI, EMA, ATR, CSI, CSC
4. Проверяет сигнал входа на предпоследней свече
5. При сигнале открывает позицию на Bybit (рыночный ордер + SL)
6. Управляет выходом: по времени (EXIT_AFTER_BARS) или стоп-лоссу
7. Отправляет уведомления в Telegram (если включено)
"""

import time
import datetime
import logging
import sys
from collections import deque
from pathlib import Path
from logging.handlers import TimedRotatingFileHandler

import pandas as pd

import config
import notifier
import exchange
# from data_fetcher_binance import fetch_klines_paged, get_last_closed_candle
from data_fetcher_bybit import fetch_klines_paged, get_last_closed_candle
from indicators import compute_all, apply_signals

# ──────────────────────────────────────────────────────────────────────────────
# ЛОГИРОВАНИЕ
# ──────────────────────────────────────────────────────────────────────────────
handlers = [logging.StreamHandler(sys.stdout)]
if config.LOG_FILE:
    log_path = Path("logs", config.LOG_FILE)
    # handlers.append(logging.FileHandler(log_path, encoding="utf-8"))
    handlers.append(TimedRotatingFileHandler(
        filename=log_path,
        when='D',           # ротация в полночь
        interval=1,         # каждый день
        backupCount=21,     # хранить 21 старых файлов
        encoding='utf-8',
        delay=False,        # файл создаётся сразу
        utc=False,          # использовать локальное время
    ))

logging.basicConfig(
    level=getattr(logging, config.LOG_LEVEL, logging.INFO),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=handlers,
    datefmt="%Y-%m-%d %H:%M:%S"
)

logger = logging.getLogger("main")


# ──────────────────────────────────────────────────────────────────────────────
# СОСТОЯНИЕ
# ──────────────────────────────────────────────────────────────────────────────
class Position:
    def __init__(self, side: str, entry_price: float, stop_price: float,
                 qty: float, entry_bar: int, entry_time: datetime.datetime):
        self.side = side
        self.entry_price = entry_price
        self.stop_price = stop_price
        self.qty = qty
        self.entry_bar = entry_bar
        self.entry_time = entry_time

    def should_exit(self, current_bar: int, current_price: float,
                    low: float, high: float) -> tuple[bool, str]:
        """
        Проверить условия выхода.
        Возвращает (нужно_выйти, причина).
        """
        # Выход по времени
        if current_bar - self.entry_bar >= config.EXIT_AFTER_BARS:
            return True, "time_exit"

        # Выход по стоп-лоссу
        if self.side == "long" and low <= self.stop_price:
            return True, "stop_loss"
        if self.side == "short" and high >= self.stop_price:
            return True, "stop_loss"

        return False, ""

    def exit_price(self, reason: str, current_close: float) -> float:
        if reason == "stop_loss":
            return self.stop_price
        return current_close


# ──────────────────────────────────────────────────────────────────────────────
# ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ
# ──────────────────────────────────────────────────────────────────────────────
def can_enter(signal: str, entry_history: deque, open_positions: list) -> bool:
    """Проверить, можно ли открыть новую позицию."""
    if len(open_positions) >= config.MAX_OPEN_POSITIONS:
        logger.debug("Достигнут лимит открытых позиций")
        return False

    now = datetime.datetime.now(datetime.timezone.utc)
    for ts, sig in entry_history:
        if sig == signal and (now - ts).total_seconds() < config.ENTRY_COOLDOWN_SEC:
            logger.debug(f"Cooldown активен для сигнала '{signal}'")
            return False

    return True


def open_position(signal: str, row: pd.Series, bar_index: int,
                  open_positions: list, entry_history: deque) -> None:
    """Открыть позицию и зарегистрировать её."""
    side = "long" if signal == "buy" else "short"
    entry_price = float(row["close"])
    stop_price = (
        entry_price * (1 - config.STOP_LOSS_PCT)
        if side == "long"
        else entry_price * (1 + config.STOP_LOSS_PCT)
    )

    result = exchange.place_order(side, config.TRADE_QTY, stop_price)
    if result is None and exchange.is_connected():
        logger.warning("Ордер не выполнен, пропускаем.")
        return

    pos = Position(
        side=side,
        entry_price=entry_price,
        stop_price=stop_price,
        qty=config.TRADE_QTY,
        entry_bar=bar_index,
        entry_time=datetime.datetime.now(datetime.timezone.utc),
    )
    open_positions.append(pos)
    entry_history.append((pos.entry_time, signal))

    notifier.notify_open(side, entry_price, config.TRADE_QTY, stop_price)
    logger.info(f"Позиция открыта: {side.upper()} @ {entry_price:.4f}, SL={stop_price:.4f}")


def manage_positions(df: pd.DataFrame, bar_index: int, open_positions: list) -> None:
    """Проверить открытые позиции и закрыть при необходимости."""
    if not open_positions:
        return

    latest = df.iloc[-2]  # последняя закрытая свеча
    current_close = float(latest["close"])
    low = float(latest["low"])
    high = float(latest["high"])

    to_remove = []
    for pos in open_positions:
        should_exit, reason = pos.should_exit(bar_index, current_close, low, high)
        if should_exit:
            ep = pos.exit_price(reason, current_close)
            exchange.close_position(pos.side, pos.qty)
            notifier.notify_close(pos.side, pos.entry_price, ep, pos.qty, reason)
            pnl = (
                (ep - pos.entry_price) / pos.entry_price * 100
                if pos.side == "long"
                else (pos.entry_price - ep) / pos.entry_price * 100
            )
            logger.info(
                f"Позиция закрыта: {pos.side.upper()} | Причина: {reason} | "
                f"PnL: {pnl:+.2f}%"
            )
            to_remove.append(pos)

    for pos in to_remove:
        open_positions.remove(pos)


# ──────────────────────────────────────────────────────────────────────────────
# ГЛАВНЫЙ ЦИКЛ
# ──────────────────────────────────────────────────────────────────────────────
def main() -> None:
    logger.info("=" * 60)
    logger.info("Bollinger Band + CSI/CSC + RSI торговый бот")
    logger.info(f"Символ: {config.SYMBOL} | Интервал: {config.INTERVAL_BINANCE}")
    logger.info("=" * 60)

    notifier.notify_start()

    # Первоначальная загрузка истории
    logger.info("Загружаем историю свечей...")
    df = fetch_klines_paged()
    logger.info("Рассчитываем индикаторы...")
    df = compute_all(df)
    df = apply_signals(df)

    open_positions: list[Position] = []
    entry_history: deque = deque(maxlen=200)
    last_checked_minute: int | None = None
    bar_index: int = len(df) - 1

    logger.info("Бот в рабочем режиме. Ожидаем закрытия свечи...")

    while True:
        try:
            now = datetime.datetime.now(datetime.timezone.utc)
            interval_min = int(config.INTERVAL_BINANCE.replace("m", ""))

            # Проверяем в нужную минуту (после закрытия свечи)
            if now.minute % interval_min == 0 and now.second < 15:
                if last_checked_minute == now.minute:
                    time.sleep(1)
                    continue
                last_checked_minute = now.minute

                logger.debug("Новая минута, проверяем свечу...")

                # Обновляем данные
                updated_df = get_last_closed_candle(df)
                if updated_df is None:
                    time.sleep(1)
                    continue

                df = updated_df
                bar_index += 1

                # Пересчёт индикаторов
                df = compute_all(df)
                df = apply_signals(df)

                logger.debug(
                    f"Последние свечи: {df['timestamp'].iloc[-3]} close={df['close'].iloc[-3]} | "
                    f"{df['timestamp'].iloc[-2]} close={df['close'].iloc[-2]} | "
                    f"{df['timestamp'].iloc[-1]}close={df['close'].iloc[-1]}"
                )

                # Управление открытыми позициями
                manage_positions(df, bar_index, open_positions)

                # Проверка сигнала на предпоследней (закрытой) свече
                signal = df.iloc[-1].get("signal")

                if signal in ("buy", "sell"):
                    if signal == "buy":
                        signal_mark = "🟢 BUY"
                    else:
                        signal_mark = "🔴 SELL"
                else:
                    signal_mark = f"❌ {signal}"

                logger.info(
                    f"Свеча [-1] {df.iloc[-1]['timestamp']} | "
                    f"Close: {df.iloc[-1]['close']:.4f} | Сигнал: {signal_mark}"
                )

                if signal in ("buy", "sell") and can_enter(signal, entry_history, open_positions):
                    open_position(signal, df.iloc[-2], bar_index, open_positions, entry_history)

            time.sleep(1)

        except KeyboardInterrupt:
            logger.info("Бот остановлен пользователем.")
            notifier.send("🛑 Бот остановлен")
            break
        except Exception as e:
            logger.exception(f"Непредвиденная ошибка: {e}")
            notifier.notify_error(str(e))
            time.sleep(30)  # пауза перед следующей итерацией


if __name__ == "__main__":
    main()
