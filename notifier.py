"""
notifier.py — Уведомления в Telegram (опционально)
Если TELEGRAM_ENABLED = False в config.py, все вызовы — безопасные заглушки.
"""

import logging
import config

logger = logging.getLogger(__name__)

try:
    import telebot
    _bot = telebot.TeleBot(config.TELEGRAM_BOT_TOKEN) if config.TELEGRAM_ENABLED else None
except ImportError:
    _bot = None
    if config.TELEGRAM_ENABLED:
        logger.warning("pyTelegramBotAPI не установлен. Telegram уведомления отключены.")


def send(text: str) -> None:
    """Отправить сообщение в Telegram. Молча игнорирует ошибки."""
    if not config.TELEGRAM_ENABLED or _bot is None:
        logger.info(f"[TG-заглушка] {text}")
        return
    try:
        _bot.send_message(config.TELEGRAM_CHAT_ID, text)
    except Exception as e:
        logger.warning(f"Ошибка Telegram: {e}")


def notify_start() -> None:
    send("📈 Бот запущен")


def notify_open(side: str, price: float, qty: float, stop: float) -> None:
    emoji = "🟢" if side == "long" else "🔴"
    send(
        f"{emoji} Открыта {side.upper()} | "
        f"Цена: {price:.4f} | Qty: {qty} | SL: {stop:.4f}"
    )


def notify_close(side: str, entry: float, exit_price: float, qty: float, reason: str) -> None:
    pnl_pct = (
        (exit_price - entry) / entry * 100
        if side == "long"
        else (entry - exit_price) / entry * 100
    )
    emoji = "✅" if pnl_pct >= 0 else "❌"
    send(
        f"{emoji} Закрыта {side.upper()} | "
        f"Вход: {entry:.4f} → Выход: {exit_price:.4f} | "
        f"PnL: {pnl_pct:+.2f}% | Причина: {reason}"
    )


def notify_error(msg: str) -> None:
    send(f"⚠️ Ошибка: {msg}")
