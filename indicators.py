"""
indicators.py — Расчёт технических индикаторов
Все функции принимают DataFrame с колонками: open, high, low, close, volume.
Каждая функция добавляет новые колонки и возвращает изменённый DataFrame.
"""

import logging
import numpy as np
import pandas as pd
from scipy.stats import zscore
import config

logger = logging.getLogger(__name__)


def compute_bollinger(df: pd.DataFrame) -> pd.DataFrame:
    """
    Полосы Боллинджера.
    Добавляет колонки: ma, std, upper, lower
    """
    df = df.copy()
    df["ma"] = df["close"].rolling(config.BB_PERIOD).mean()
    df["std"] = df["close"].rolling(config.BB_PERIOD).std()
    df["upper"] = df["ma"] + config.BB_STD * df["std"]
    df["lower"] = df["ma"] - config.BB_STD * df["std"]
    return df


def compute_rsi(df: pd.DataFrame, period: int = None) -> pd.DataFrame:
    """
    RSI (Relative Strength Index).
    Добавляет колонку: RSI
    """
    df = df.copy()
    period = period or config.RSI_PERIOD
    delta = df["close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(period, min_periods=1).mean()
    avg_loss = loss.rolling(period, min_periods=1).mean()
    rs = avg_gain / (avg_loss + 1e-10)
    df["RSI"] = 100 - (100 / (1 + rs))
    df["RSI"] = df["RSI"].bfill()
    return df


def compute_ema(df: pd.DataFrame, period: int = None) -> pd.DataFrame:
    """
    EMA (Exponential Moving Average) — фильтр тренда.
    Добавляет колонку: EMA
    """
    df = df.copy()
    period = period or config.EMA_PERIOD
    df["EMA"] = df["close"].ewm(span=period, adjust=False).mean()
    return df


def compute_atr(df: pd.DataFrame, period: int = None) -> pd.DataFrame:
    """
    ATR (Average True Range) — измеритель волатильности.
    Добавляет колонку: ATR
    """
    df = df.copy()
    period = period or config.ATR_PERIOD
    high_low = df["high"] - df["low"]
    high_close = (df["high"] - df["close"].shift(1)).abs()
    low_close = (df["low"] - df["close"].shift(1)).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    df["ATR"] = tr.rolling(period).mean().bfill()
    return df


def compute_csi(df: pd.DataFrame) -> pd.DataFrame:
    """
    CSI (Cluster Strength Index) — сила кластера свечи.
    Учитывает тело свечи, объём, диапазон и ATR.

    тело = |close - open|
    диапазон = high - low
    body_ratio = тело / диапазон

    Добавляет колонку: CSI
    """
    df = df.copy()
    body = (df["close"] - df["open"]).abs()
    rng = (df["high"] - df["low"]).replace(0, np.nan)
    body_ratio = body / rng

    direction = np.where(df["close"] > df["open"], 1, -1)

    vol_max = df["volume"].rolling(50).max().replace(0, np.nan)
    vol_score = df["volume"] / vol_max  # Высокий объём относительно недавней истории = подтверждение движения.

    hl_range = df["high"] - df["low"]
    # zscore по всему ряду; clip чтобы не уходить в экстремумы
    range_z = pd.Series(
        zscore(hl_range.fillna(hl_range.median())), index=df.index
    ).clip(-3, 3)

    high_close_prev = (df["high"] - df["close"].shift(1)).abs()
    low_close_prev = (df["low"] - df["close"].shift(1)).abs()
    tr = pd.concat([hl_range, high_close_prev, low_close_prev], axis=1).max(axis=1)
    atr = tr.rolling(config.ATR_PERIOD).mean().bfill()

    raw = direction * (0.5 * body_ratio.fillna(0) + 0.3 * vol_score.fillna(0) + 0.2 * range_z)
    df["CSI"] = raw / (atr + 1e-10)  # делится на ATR для нормализации
    return df


def compute_csc(df: pd.DataFrame) -> pd.DataFrame:
    """
    CSC (Cluster Signal Confirmation) — определение кластеров бычьего/медвежьего настроения.
    Требует наличия колонки CSI.

    CSC берёт значения CSI и ищет серии подряд идущих сильных свечей в одном направлении.
    Именно здесь работают три параметра из CSI_CONFIG.
    Чем выше bull_quant (например 0.85) — тем строже отбор, меньше свечей получают метку bull.
    Чем ниже (например 0.60) — тем мягче, больше свечей считаются бычьими.
    min_cluster = 3 — минимальная длина серии
    После разметки ищутся подряд идущие свечи одного типа.
    Если их набралось >= min_cluster — это кластер, он получает ID вроде bull_41823.

    Свеча помечается как:
        bull — если её CSI выше bull_thr (топ 25% самых сильных бычьих)
        bear — если её CSI ниже bear_thr (топ 25% самых сильных медвежьих)
        neutral — всё остальное

    Добавляет колонки: sentiment, cluster_id
    """
    df = df.copy()

    # Квантили считаем по последним CSC_LOOKBACK свечам
    sub = df.tail(min(config.CSC_LOOKBACK, len(df)))
    bull_thr = sub["CSI"].quantile(config.CSI_CONFIG["bull_quant"])
    bear_thr = sub["CSI"].quantile(config.CSI_CONFIG["bear_quant"])

    df["sentiment"] = np.where(
        df["CSI"] >= bull_thr, "bull",
        np.where(df["CSI"] <= bear_thr, "bear", "neutral"),
    )
    df["cluster_id"] = pd.Series(dtype="object")

    curr_type = None
    curr_start = None
    length = 0

    for i, s in df["sentiment"].items():
        if s == curr_type and s in ("bull", "bear"):
            length += 1
        else:
            if curr_type in ("bull", "bear") and length >= config.CSI_CONFIG["min_cluster"]:
                df.loc[curr_start : i - 1, "cluster_id"] = f"{curr_type}_{curr_start}"
            if s in ("bull", "bear"):
                curr_type, curr_start, length = s, i, 1
            else:
                curr_type, length = None, 0

    if curr_type in ("bull", "bear") and length >= config.CSI_CONFIG["min_cluster"]:
        df.loc[curr_start : df.index[-1], "cluster_id"] = f"{curr_type}_{curr_start}"

    return df


def compute_all(df: pd.DataFrame) -> pd.DataFrame:
    """
    Вычислить все индикаторы последовательно.
    Порядок важен: CSI должен быть раньше CSC.
    """
    df = compute_bollinger(df)
    df = compute_rsi(df)
    df = compute_ema(df)
    df = compute_atr(df)
    df = compute_csi(df)
    df = compute_csc(df)
    return df


def check_signal(row: pd.Series, prev_row: pd.Series, last_candle: bool = False) -> str | None:
    """
    Проверить условия входа для одной свечи.

    Лонг-условия:
      - Цена закрытия ниже нижней полосы Боллинджера
      - CSI > 0 и растёт (по сравнению с предыдущей свечёй)
      - Кластер бычий
      - RSI < RSI_THRESHOLD
      - (опц.) Цена выше EMA

    Шорт-условия:
      - Цена закрытия выше верхней полосы Боллинджера
      - CSI < 0 и падает
      - Кластер медвежий
      - RSI > 100 - RSI_THRESHOLD
      - (опц.) Цена ниже EMA

    Возвращает: 'buy', 'sell' или None
    """
    # Защита от NaN
    for col in ("lower", "upper", "CSI", "RSI"):
        if pd.isna(row.get(col)) or pd.isna(prev_row.get("CSI")):
            return None

    cluster = row.get("cluster_id")
    if not isinstance(cluster, str):
        return None

    # Фильтр волатильности ATR
    if config.ATR_MIN_MULTIPLIER > 0:
        atr_ok = row.get("ATR", 0) > config.ATR_MIN_MULTIPLIER * row["close"]
        if not atr_ok:
            return None

    rsi_th = config.RSI_THRESHOLD

    long_ok = (
        row["close"] < row["lower"]
        and row["CSI"] > 0
        and row["CSI"] > prev_row["CSI"]
        and cluster.startswith("bull")
        and row["RSI"] < rsi_th
    )
    if config.USE_EMA_FILTER and not pd.isna(row.get("EMA")):
        long_ok = long_ok and row["close"] > row["EMA"]

    short_ok = (
        row["close"] > row["upper"]
        and row["CSI"] < 0
        and row["CSI"] < prev_row["CSI"]
        and cluster.startswith("bear")
        and row["RSI"] > (100 - rsi_th)
    )
    if config.USE_EMA_FILTER and not pd.isna(row.get("EMA")):
        short_ok = short_ok and row["close"] < row["EMA"]

    # ── DEBUG лог индикаторов ──────────────────────────────────────────────
    # if logger.isEnabledFor(logging.DEBUG) and last_candle:
    if config.LOG_LEVEL == "DEBUG" and last_candle:
        ema_str = f"  EMA:     {row.get('EMA', float('nan')):.4f} (фильтр {'вкл' if config.USE_EMA_FILTER else 'выкл'})\n" if not pd.isna(
            row.get("EMA")) else ""
        logger.debug(
            f"\n── check_signal @ {row.get('timestamp', '?')} ──\n"
            f"  Close:   {row['close']:.4f}  |  lower: {row['lower']:.4f}  upper: {row['upper']:.4f}\n"
            f"  CSI:     {row['CSI']:.6f}  |  prev_CSI: {prev_row['CSI']:.6f}  |  delta: {row['CSI'] - prev_row['CSI']:+.6f}\n"
            f"  RSI:     {row['RSI']:.2f}  |  порог лонг: <{rsi_th}  порог шорт: >{100 - rsi_th}\n"
            f"  Кластер: {cluster}\n"
            f"{ema_str}"
            f"  LONG  условия: close<lower={row['close'] < row['lower']}  CSI>0={row['CSI'] > 0}  "
            f"CSI_растёт={row['CSI'] > prev_row['CSI']}  bull_cluster={cluster.startswith('bull')}  "
            f"RSI<th={row['RSI'] < rsi_th}  → LONG_OK={long_ok}\n"
            f"  SHORT условия: close>upper={row['close'] > row['upper']}  CSI<0={row['CSI'] < 0}  "
            f"CSI_падает={row['CSI'] < prev_row['CSI']}  bear_cluster={cluster.startswith('bear')}  "
            f"RSI>th={row['RSI'] > (100 - rsi_th)}  → SHORT_OK={short_ok}\n"
            f"  Итог: {'🟢 BUY' if long_ok else '🔴 SELL' if short_ok else '❌ нет сигнала'}"
        )
    # ──────────────────────────────────────────────────────────────────────

    if long_ok:
        return "buy"
    if short_ok:
        return "sell"
    return None


def apply_signals(df: pd.DataFrame) -> pd.DataFrame:
    """Добавить колонку 'signal' ко всему датафрейму."""
    df = df.copy()
    last_i = len(df) - 1
    signals = [None]
    for i in range(1, len(df)):
        last_candle = i == last_i
        # logger.debug(f">>> {i}/{last_i}")
        signals.append(check_signal(df.iloc[i], df.iloc[i - 1], last_candle=last_candle))
    df["signal"] = signals
    return df
