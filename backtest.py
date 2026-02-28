"""
backtest.py — Бэктест стратегии на исторических данных

Запуск:
    python backtest.py

Результаты сохраняются в:
    - trades_backtest.csv — все сделки с деталями
    - backtest_report.txt — текстовый отчёт

Подсказки по интерпретации:
    - Win Rate    > 50%   — стратегия прибыльная по числу сделок
    - Profit Factor > 1.5 — хорошее соотношение прибыли к убытку
    - Max Drawdown       — максимальная просадка
"""

import logging
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import pandas as pd

import config
from config import SYMBOL
from data_fetcher_binance import fetch_klines_paged
# from data_fetcher_bybit import fetch_klines_paged
from indicators import compute_all, apply_signals

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("backtest")

# ──────────────────────────────────────────────────────────────────────────────
# СТРУКТУРЫ ДАННЫХ
# ──────────────────────────────────────────────────────────────────────────────
@dataclass
class Trade:
    entry_time: datetime
    exit_time: datetime
    side: str
    entry_price: float
    exit_price: float
    pnl_pct: float
    reason: str
    entry_usdt: float  # ← стоимость входа в USDT
    exit_usdt: float  # ← стоимость выхода в USDT
    commission: float  # ← суммарная комиссия в USDT
    pnl_usdt: float  # ← чистый PnL в USDT после комиссии
    pnl_net_pct: float  # ← чистый PnL в % после комиссии


@dataclass
class BacktestState:
    in_position: bool = False
    entry_price: float = 0.0
    stop_price: float = 0.0
    entry_index: int = 0
    position_side: str = ""
    trades: list = field(default_factory=list)


# ──────────────────────────────────────────────────────────────────────────────
# ДВИЖОК БЭКТЕСТА
# ──────────────────────────────────────────────────────────────────────────────
def run_backtest(df: pd.DataFrame) -> list[Trade]:
    """Прогнать стратегию по историческим данным."""
    state = BacktestState()

    for i in range(1, len(df)):
        row = df.iloc[i]
        signal = row.get("signal")

        # ── Вход ──────────────────────────────────────────────────────────────
        if not state.in_position and signal in ("buy", "sell"):
            state.in_position = True
            state.entry_index = i
            state.entry_price = float(row["close"])
            state.position_side = "long" if signal == "buy" else "short"
            state.stop_price = (
                state.entry_price * (1 - config.STOP_LOSS_PCT)
                if state.position_side == "long"
                else state.entry_price * (1 + config.STOP_LOSS_PCT)
            )

        # ── Выход ─────────────────────────────────────────────────────────────
        elif state.in_position:
            low = float(row["low"])
            high = float(row["high"])
            bars_held = i - state.entry_index

            hit_stop = (
                low <= state.stop_price if state.position_side == "long"
                else high >= state.stop_price
            )
            hit_time = bars_held >= config.EXIT_AFTER_BARS

            if hit_stop or hit_time:
                exit_price = state.stop_price if hit_stop else float(row["close"])
                reason = "stop_loss" if hit_stop else "time_exit"

                entry_usdt = state.entry_price * TRADE_QTY
                exit_usdt = exit_price * TRADE_QTY

                commission_entry = entry_usdt * COMMISSION_PCT
                commission_exit = exit_usdt * COMMISSION_PCT
                commission_total = commission_entry + commission_exit

                gross_pnl_usdt = (
                    (exit_price - state.entry_price) * TRADE_QTY
                    if state.position_side == "long"
                    else (state.entry_price - exit_price) * TRADE_QTY
                )
                net_pnl_usdt = gross_pnl_usdt - commission_total
                net_pnl_pct = net_pnl_usdt / entry_usdt * 100

                pnl_gross_pct = (
                    (exit_price - state.entry_price) / state.entry_price * 100
                    if state.position_side == "long"
                    else (state.entry_price - exit_price) / state.entry_price * 100
                )

                state.trades.append(Trade(
                    entry_time=df.iloc[state.entry_index]["timestamp"],
                    exit_time=row["timestamp"],
                    side=state.position_side,
                    entry_price=state.entry_price,
                    exit_price=exit_price,
                    pnl_pct=pnl_gross_pct,
                    reason=reason,
                    entry_usdt=entry_usdt,
                    exit_usdt=exit_usdt,
                    commission=commission_total,
                    pnl_usdt=net_pnl_usdt,
                    pnl_net_pct=net_pnl_pct,
                ))
                state.in_position = False

    return state.trades


# ──────────────────────────────────────────────────────────────────────────────
# АНАЛИТИКА
# ──────────────────────────────────────────────────────────────────────────────
def compute_stats(trades: list[Trade]) -> dict:
    if not trades:
        return {}

    df = pd.DataFrame([t.__dict__ for t in trades])
    wins   = df[df["pnl_usdt"] > 0]   # считаем по чистому PnL
    losses = df[df["pnl_usdt"] <= 0]

    total_commission = df["commission"].sum()
    total_pnl_gross  = df["pnl_pct"].sum()
    total_pnl_net    = df["pnl_usdt"].sum()

    gross_profit = wins["pnl_usdt"].sum()   if len(wins)   else 0
    gross_loss   = abs(losses["pnl_usdt"].sum()) if len(losses) else 1e-10
    profit_factor = gross_profit / gross_loss

    cumulative  = df["pnl_usdt"].cumsum()
    rolling_max = cumulative.cummax()
    max_drawdown_usdt = (cumulative - rolling_max).min()

    longs  = df[df["side"] == "long"]
    shorts = df[df["side"] == "short"]

    return {
        "total_trades":        len(df),
        "wins":                len(wins),
        "losses":              len(losses),
        "win_rate_%":          round(len(wins) / len(df) * 100, 2),
        "total_pnl_gross_%":   round(total_pnl_gross, 2),
        "total_pnl_net_usdt":  round(total_pnl_net, 2),
        "total_commission_usdt": round(total_commission, 2),
        "profit_factor":       round(profit_factor, 3),
        "max_drawdown_usdt":   round(max_drawdown_usdt, 2),
        "avg_win_usdt":        round(wins["pnl_usdt"].mean(),   4) if len(wins)   else 0,
        "avg_loss_usdt":       round(losses["pnl_usdt"].mean(), 4) if len(losses) else 0,
        "long_trades":         len(longs),
        "short_trades":        len(shorts),
        "long_pnl_usdt":       round(longs["pnl_usdt"].sum(),  2),
        "short_pnl_usdt":      round(shorts["pnl_usdt"].sum(), 2),
        "stop_loss_exits":     len(df[df["reason"] == "stop_loss"]),
        "time_exits":          len(df[df["reason"] == "time_exit"]),
    }


def print_report(stats: dict, symbol: str) -> str:
    lines = [
        "=" * 55,
        f"        ОТЧЁТ БЭКТЕСТА {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "=" * 55,
        f"Настройки:           CSI_CONFIG: ",
        f"                       - min_cluster={config.CSI_CONFIG['min_cluster']}",
        f"                       - bull_quant={config.CSI_CONFIG['bull_quant']}",
        f"                       - bear_quant={config.CSI_CONFIG['bear_quant']}",
        f"                     BB_PERIOD={config.BB_PERIOD}, BB_STD={config.BB_STD}",
        f"                     RSI_THRESHOLD={config.RSI_THRESHOLD}, RSI_PERIOD={config.RSI_PERIOD}",
        "-" * 55,
        f"Объём сделки:        {TRADE_QTY} {symbol} | Комиссия: {COMMISSION_PCT*100:.2f}% × 2 стороны",
        "-" * 55,
        f"Всего сделок:        {stats['total_trades']}",
        f"  Лонг:              {stats['long_trades']}  (чистый PnL: {stats['long_pnl_usdt']:+.2f} USDT)",
        f"  Шорт:              {stats['short_trades']}  (чистый PnL: {stats['short_pnl_usdt']:+.2f} USDT)",
        f"Побед / Поражений:   {stats['wins']} / {stats['losses']}",
        f"Win Rate:            {stats['win_rate_%']:.2f}%",
        "-" * 55,
        f"PnL валовый:         {stats['total_pnl_gross_%']:+.2f}%",
        f"Комиссии итого:      -{stats['total_commission_usdt']:.2f} USDT",
        f"PnL чистый:          {stats['total_pnl_net_usdt']:+.2f} USDT",
        "-" * 55,
        f"Profit Factor:       {stats['profit_factor']:.3f}",
        f"Max Drawdown:        {stats['max_drawdown_usdt']:.2f} USDT",
        f"Ср. прибыль:         {stats['avg_win_usdt']:+.4f} USDT",
        f"Ср. убыток:          {stats['avg_loss_usdt']:+.4f} USDT",
        "-" * 55,
        f"Выходов по SL:       {stats['stop_loss_exits']}",
        f"Выходов по времени:  {stats['time_exits']}",
        "=" * 55,
    ]
    report = "\n".join(lines)
    print(report)
    return report + "\n\n"


# ──────────────────────────────────────────────────────────────────────────────
# ТОЧКА ВХОДА
# ──────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    COMMISSION_PCT = 0.0010  # 0.10% за каждую сторону сделки
    TRADE_QTY = 300.0 or config.TRADE_QTY  # объём в базовой валюте (ETH)
    CRYPTO_SYMBOL = "DOGEUSDT"

    logger.info(f"Загружаем {config.BACKTEST_BARS} свечей для бэктеста...")
    df = fetch_klines_paged(symbol=CRYPTO_SYMBOL, total_bars=config.BACKTEST_BARS, delay=0.3)

    logger.info("Рассчитываем индикаторы...")
    df = compute_all(df)
    df = apply_signals(df)

    signal_count = df["signal"].notna().sum()
    logger.info(f"Найдено сигналов: {signal_count}")

    logger.info("Запускаем бэктест...")
    trades = run_backtest(df)

    if not trades:
        logger.warning("Сделок не найдено. Проверьте параметры стратегии.")
        sys.exit(0)

    # Сохраняем сделки
    trades_df = pd.DataFrame([t.__dict__ for t in trades])
    trades_df.to_csv(Path("backtest_data", "trades_backtest.csv"), sep=";", index=False, encoding="utf-8")
    logger.info("Сделки сохранены в backtest_data/trades_backtest.csv")

    # Статистика
    stats = compute_stats(trades)
    report = print_report(stats, CRYPTO_SYMBOL)

    with open(Path("backtest_data", "backtest_report.txt"), "a", encoding="utf-8") as f:
        f.write(report)
    logger.info("Отчёт сохранён в backtest_data/backtest_report.txt")

    # Последние 10 сделок
    print("\nПервые 5 сделок:")
    print(trades_df.head(5).to_string(index=False))
    print("." * 160)
    print("Последние 5 сделок:")
    print(trades_df.tail(5).to_string(index=False))
