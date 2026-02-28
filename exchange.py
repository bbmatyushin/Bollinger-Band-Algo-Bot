"""
exchange.py — Работа с Bybit API через pybit
Открытие/закрытие позиций, получение текущей позиции.
"""

import logging
import config

logger = logging.getLogger(__name__)

try:
    from pybit.unified_trading import HTTP
    _bybit = HTTP(
        testnet=config.BYBIT_TESTNET,
        api_key=config.BYBIT_API_KEY,
        api_secret=config.BYBIT_API_SECRET,
    )
except Exception as e:
    _bybit = None
    logger.error(f"Не удалось подключиться к Bybit: {e}")


def is_connected() -> bool:
    return _bybit is not None


def place_order(side: str, qty: float, stop_loss: float) -> dict | None:
    """
    Открыть рыночный ордер с автоматическим стоп-лоссом.

    Параметры:
        side      — 'long' или 'short'
        qty       — объём (в базовой валюте)
        stop_loss — цена стоп-лосса

    Возвращает ответ Bybit или None при ошибке.
    """
    if _bybit is None:
        logger.error("Bybit не подключён, ордер не отправлен")
        return None

    set_leverage()
    bybit_side = "Buy" if side == "long" else "Sell"
    try:
        resp = _bybit.place_order(
            category="linear",
            symbol=config.SYMBOL,
            side=bybit_side,
            orderType="Market",
            qty=str(qty),
            timeInForce="GoodTillCancel",
            stopLoss=str(round(stop_loss, 4)),
        )
        logger.info(f"Ордер открыт: {side.upper()} {qty} @ market, SL={stop_loss:.4f}")
        return resp
    except Exception as e:
        logger.error(f"Ошибка открытия ордера: {e}")
        return None


def close_position(side: str, qty: float) -> dict | None:
    """
    Закрыть позицию рыночным ордером.

    Параметры:
        side — 'long' или 'short' (открытая позиция)
        qty  — объём для закрытия
    """
    if _bybit is None:
        logger.error("Bybit не подключён, позиция не закрыта")
        return None

    close_side = "Sell" if side == "long" else "Buy"
    try:
        resp = _bybit.place_order(
            category="linear",
            symbol=config.SYMBOL,
            side=close_side,
            orderType="Market",
            qty=str(qty),
            timeInForce="GoodTillCancel",
            reduceOnly=True,
        )
        logger.info(f"Позиция закрыта: {side.upper()} {qty}")
        return resp
    except Exception as e:
        logger.error(f"Ошибка закрытия позиции: {e}")
        return None


def get_position() -> dict | None:
    """
    Получить текущую открытую позицию по символу.
    Возвращает словарь с полями или None.
    """
    if _bybit is None:
        return None
    try:
        resp = _bybit.get_positions(category="linear", symbol=config.SYMBOL)
        result = resp.get("result", {}).get("list", [])
        for pos in result:
            if float(pos.get("size", 0)) > 0:
                return pos
        return None
    except Exception as e:
        logger.error(f"Ошибка получения позиции: {e}")
        return None


def get_account_balance() -> float | None:
    """Получить баланс USDT на фьючерсном счёте."""
    if _bybit is None:
        return None
    try:
        resp = _bybit.get_wallet_balance(accountType="UNIFIED")
        coins = resp["result"]["list"][0]["coin"]
        for coin in coins:
            if coin["coin"] == "USDT":
                return float(coin["availableToWithdraw"])
        return None
    except Exception as e:
        logger.error(f"Ошибка получения баланса: {e}")
        return None


def set_leverage(leverage: int = None) -> bool:
    """Установить плечо для символа перед открытием позиции."""
    if _bybit is None:
        return False
    leverage = leverage or config.LEVERAGE
    try:
        _bybit.set_leverage(
            category="linear",
            symbol=config.SYMBOL,
            buyLeverage=str(leverage),
            sellLeverage=str(leverage),
        )
        logger.info(f"Плечо установлено: x{leverage}")
        return True
    except Exception as e:
        # Bybit возвращает ошибку если плечо уже такое — это нормально
        logger.debug(f"set_leverage: {e}")
        return False
