"""
╔══════════════════════════════════════════════════════════════╗
║   BOT DE TRADING CON ALERTAS A TELEGRAM                     ║
║   Estrategia: EMA + RSI + Volumen (adaptado a 1H)           ║
╚══════════════════════════════════════════════════════════════╝

INSTALACIÓN:
    pip install yfinance pandas requests schedule

CONFIGURACIÓN:
    1. Crea tu bot en Telegram hablando con @BotFather → /newbot
    2. Copia el TOKEN que te da BotFather
    3. Escríbele un mensaje a tu bot para activarlo
    4. Ve a: https://api.telegram.org/bot<TU_TOKEN>/getUpdates
       y copia tu CHAT_ID del campo "id"
    5. Pega ambos en las variables TELEGRAM_TOKEN y CHAT_ID abajo

EJECUCIÓN:
    python bot_trading_telegram.py

El bot revisará los activos cada hora y te mandará alertas
solo cuando detecte señales de COMPRA o VENTA claras.
"""

import time
import json
import datetime
import requests
import schedule

try:
    import yfinance as yf
    import pandas as pd
    import numpy as np
except ImportError:
    print("❌ Instala las dependencias: pip install yfinance pandas requests schedule")
    exit(1)


# ══════════════════════════════════════════
#   ⚙️  CONFIGURACIÓN — EDITA ESTO
# ══════════════════════════════════════════

TELEGRAM_TOKEN = "8651089375:AAGrfmRXcu7dDz1EXr9oSxdegG_3htXEFp8"
CHAT_ID        = "349787837"

# Activos a vigilar (símbolos de Yahoo Finance)
WATCHLIST = [
    "ETH-USD",    # Ethereum
    "BTC-USD",    # Bitcoin
    # "AAPL",     # Apple (descomenta para añadir)
    # "NVDA",     # Nvidia
    # "SOL-USD",  # Solana
]

# Intervalo de análisis en minutos
CHECK_INTERVAL_MINUTES = 60   # Cada hora
TIMEFRAME = "1h"              # Velas de 1 hora
PERIOD    = "7d"              # Últimos 7 días de histórico

# Umbrales de señal
RSI_COMPRA  = 50   # RSI mínimo para considerar compra
RSI_VENTA   = 50   # RSI máximo para considerar venta
RSI_SOBRECOMPRA = 72
RSI_SOBREVENTA  = 28
VOL_MINIMO  = 1.15  # El volumen debe ser 15% mayor que la media

# ══════════════════════════════════════════


# ── Estado interno (evita alertas repetidas) ──
last_signals = {}   # {"ETH-USD": "COMPRA", ...}


# ═══════════════════════════════════════════════
#   TELEGRAM
# ═══════════════════════════════════════════════

def send_telegram(message: str):
    """Envía un mensaje a Telegram."""
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    payload = {
        "chat_id": CHAT_ID,
        "text": message,
        "parse_mode": "HTML",
    }
    try:
        r = requests.post(url, json=payload, timeout=10)
        if r.status_code == 200:
            print(f"✅ Telegram enviado: {message[:60]}...")
        else:
            print(f"⚠️  Error Telegram: {r.text}")
    except Exception as e:
        print(f"❌ No se pudo enviar a Telegram: {e}")


def test_telegram():
    """Mensaje de prueba al arrancar el bot."""
    now = datetime.datetime.now().strftime("%d/%m/%Y %H:%M")
    msg = (
        "🤖 <b>Bot de Trading Activo</b>\n"
        "━━━━━━━━━━━━━━━━━━━━━\n"
        f"🕐 Arrancado: {now}\n"
        f"⏱ Revisión: cada {CHECK_INTERVAL_MINUTES} min\n"
        f"📊 Activos: {', '.join(WATCHLIST)}\n"
        "━━━━━━━━━━━━━━━━━━━━━\n"
        "Te avisaré cuando detecte señales de compra o venta. 🚀"
    )
    send_telegram(msg)


# ═══════════════════════════════════════════════
#   ANÁLISIS TÉCNICO
# ═══════════════════════════════════════════════

def get_data(ticker: str) -> pd.DataFrame:
    """Descarga datos OHLCV del activo."""
    try:
        df = yf.download(ticker, period=PERIOD, interval=TIMEFRAME, progress=False)
        if df.empty:
            return None
        df.columns = [c[0] if isinstance(c, tuple) else c for c in df.columns]
        return df
    except Exception as e:
        print(f"❌ Error descargando {ticker}: {e}")
        return None


def calculate_indicators(df: pd.DataFrame) -> dict:
    """Calcula EMA20, RSI14 y ratio de volumen."""
    close  = df["Close"]
    volume = df["Volume"]

    # EMA 20 velas
    ema20 = close.ewm(span=20, adjust=False).mean()

    # RSI 14
    delta = close.diff()
    gain  = delta.where(delta > 0, 0).rolling(14).mean()
    loss  = (-delta.where(delta < 0, 0)).rolling(14).mean()
    rs    = gain / loss.replace(0, np.nan)
    rsi   = 100 - (100 / (1 + rs))

    # Volumen relativo (vs media últimas 10 velas)
    vol_media = volume.rolling(10).mean()
    vol_ratio = volume / vol_media

    # MACD (12, 26, 9)
    ema12  = close.ewm(span=12, adjust=False).mean()
    ema26  = close.ewm(span=26, adjust=False).mean()
    macd   = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False).mean()
    hist   = macd - signal

    last = -1  # última vela cerrada
    prev = -2  # penúltima

    return {
        "precio":     round(float(close.iloc[last]), 6),
        "ema20":      round(float(ema20.iloc[last]), 6),
        "ema20_prev": round(float(ema20.iloc[prev]), 6),
        "rsi":        round(float(rsi.iloc[last]), 2),
        "rsi_prev":   round(float(rsi.iloc[prev]), 2),
        "vol_ratio":  round(float(vol_ratio.iloc[last]), 2),
        "macd":       round(float(macd.iloc[last]), 6),
        "macd_sig":   round(float(signal.iloc[last]), 6),
        "macd_prev":  round(float(macd.iloc[prev]), 6),
        "macd_sig_prev": round(float(signal.iloc[prev]), 6),
        "soporte":    round(float(df["Low"].tail(24).min()), 6),
        "resistencia":round(float(df["High"].tail(24).max()), 6),
    }


def detect_signal(ind: dict) -> str:
    """
    Lógica de señal:
      COMPRA si: precio > EMA20 + RSI > umbral + volumen alto + MACD cruce alcista
      VENTA  si: precio < EMA20 + RSI < umbral + volumen alto + MACD cruce bajista
      Señales extra: sobrecompra / sobreventa extrema
    """
    precio    = ind["precio"]
    ema20     = ind["ema20"]
    rsi       = ind["rsi"]
    vol       = ind["vol_ratio"]
    macd      = ind["macd"]
    macd_sig  = ind["macd_sig"]
    macd_prev = ind["macd_prev"]
    msig_prev = ind["macd_sig_prev"]

    sobre_ema   = precio > ema20
    bajo_ema    = precio < ema20
    vol_ok      = vol >= VOL_MINIMO
    cruce_alc   = (macd > macd_sig) and (macd_prev <= msig_prev)   # MACD cruza al alza
    cruce_baj   = (macd < macd_sig) and (macd_prev >= msig_prev)   # MACD cruza a la baja

    # Sobrecompra/sobreventa extrema (alertas de precaución)
    if rsi >= RSI_SOBRECOMPRA and sobre_ema:
        return "SOBRECOMPRA"
    if rsi <= RSI_SOBREVENTA and bajo_ema:
        return "SOBREVENTA"

    # Señal compra: precio sobre EMA + RSI alcista + volumen + MACD
    score_compra = sum([sobre_ema, rsi > RSI_COMPRA, vol_ok, cruce_alc])
    if score_compra >= 3:
        return "COMPRA"

    # Señal venta: precio bajo EMA + RSI bajista + volumen + MACD
    score_venta = sum([bajo_ema, rsi < RSI_VENTA, vol_ok, cruce_baj])
    if score_venta >= 3:
        return "VENTA"

    return "ESPERAR"


def build_message(ticker: str, signal: str, ind: dict) -> str:
    """Construye el mensaje formateado para Telegram."""
    now = datetime.datetime.now().strftime("%d/%m %H:%M")

    emojis = {
        "COMPRA":      "🟢",
        "VENTA":       "🔴",
        "SOBRECOMPRA": "⚠️",
        "SOBREVENTA":  "⚠️",
    }
    emoji = emojis.get(signal, "🟡")

    precio     = ind["precio"]
    ema20      = ind["ema20"]
    rsi        = ind["rsi"]
    vol        = ind["vol_ratio"]
    soporte    = ind["soporte"]
    resistencia= ind["resistencia"]

    # Calcular niveles
    if signal == "COMPRA":
        stop    = round(soporte * 0.995, 4)
        obj1    = round(precio + (precio - stop) * 1.5, 4)
        obj2    = round(precio + (precio - stop) * 2.5, 4)
        niveles = (
            f"🎯 <b>Entrada:</b> {precio}\n"
            f"🛡️ <b>Stop Loss:</b> {stop}\n"
            f"🏁 <b>Objetivo 1:</b> {obj1}\n"
            f"🏁 <b>Objetivo 2:</b> {obj2}\n"
            f"⚖️ <b>R/R:</b> ≈ 1 : 2.5"
        )
    elif signal == "VENTA":
        stop    = round(resistencia * 1.005, 4)
        obj1    = round(precio - (stop - precio) * 1.5, 4)
        obj2    = round(precio - (stop - precio) * 2.5, 4)
        niveles = (
            f"🎯 <b>Entrada corto:</b> {precio}\n"
            f"🛡️ <b>Stop Loss:</b> {stop}\n"
            f"🏁 <b>Objetivo 1:</b> {obj1}\n"
            f"🏁 <b>Objetivo 2:</b> {obj2}\n"
            f"⚖️ <b>R/R:</b> ≈ 1 : 2.5"
        )
    elif signal == "SOBRECOMPRA":
        niveles = (
            f"💡 Precio muy extendido al alza.\n"
            f"Considera tomar beneficios parciales o ajustar stop."
        )
    else:  # SOBREVENTA
        niveles = (
            f"💡 Precio muy extendido a la baja.\n"
            f"Posible rebote inminente. Espera confirmación antes de entrar."
        )

    msg = (
        f"{emoji} <b>SEÑAL {signal} — {ticker}</b>\n"
        f"━━━━━━━━━━━━━━━━━━━━━\n"
        f"⏱ Timeframe: 1H · {now}\n\n"
        f"💰 <b>Precio:</b> {precio}\n"
        f"📈 <b>EMA20:</b> {ema20}\n"
        f"📊 <b>RSI (14):</b> {rsi}\n"
        f"📦 <b>Volumen:</b> {vol}x media\n\n"
        f"━━━━━━━━━━━━━━━━━━━━━\n"
        f"{niveles}\n"
        f"━━━━━━━━━━━━━━━━━━━━━\n"
        f"⚠️ <i>Solo orientativo. No es asesoramiento financiero.</i>"
    )
    return msg


# ═══════════════════════════════════════════════
#   BUCLE PRINCIPAL
# ═══════════════════════════════════════════════

def analyze_all():
    """Analiza todos los activos y envía alertas si hay señal."""
    print(f"\n🔍 [{datetime.datetime.now().strftime('%H:%M:%S')}] Analizando {len(WATCHLIST)} activos...")

    for ticker in WATCHLIST:
        df = get_data(ticker)
        if df is None or len(df) < 30:
            print(f"  ⚠️  {ticker}: datos insuficientes")
            continue

        ind    = calculate_indicators(df)
        signal = detect_signal(ind)
        prev   = last_signals.get(ticker, "")

        print(f"  {ticker}: {signal} (RSI {ind['rsi']}, Vol {ind['vol_ratio']}x, Precio {ind['precio']})")

        # Solo alertar si la señal CAMBIA y no es ESPERAR
        if signal != "ESPERAR" and signal != prev:
            msg = build_message(ticker, signal, ind)
            send_telegram(msg)
            last_signals[ticker] = signal
        elif signal == "ESPERAR":
            last_signals[ticker] = ""   # Resetea para detectar próxima señal


def main():
    print("╔══════════════════════════════════════════╗")
    print("║  BOT TRADING → ALERTAS TELEGRAM          ║")
    print("╚══════════════════════════════════════════╝")

    if TELEGRAM_TOKEN == "PEGA_AQUI_TU_TOKEN_DE_BOTFATHER":
        print("\n❌ ERROR: Configura tu TELEGRAM_TOKEN y CHAT_ID primero.")
        print("   Lee las instrucciones al inicio del archivo.")
        exit(1)

    # Mensaje de bienvenida
    test_telegram()

    # Primera ejecución inmediata
    analyze_all()

    # Programar ejecución periódica
    schedule.every(CHECK_INTERVAL_MINUTES).minutes.do(analyze_all)

    print(f"\n⏳ Bot en marcha. Próxima revisión en {CHECK_INTERVAL_MINUTES} min.")
    print("   Pulsa CTRL+C para detener.\n")

    while True:
        schedule.run_pending()
        time.sleep(30)


if __name__ == "__main__":
    main()
