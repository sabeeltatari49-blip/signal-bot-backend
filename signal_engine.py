import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import json
import os
import pickle
from datetime import datetime
from pattern_engine import (
    train_pattern_model, load_pattern_model,
    extract_missed_trades, full_pattern_analysis
)

# ─── ASSETS ──────────────────────────────────────────────────────────────────

ASSETS = {
    "XAUUSD": {"ticker": "GC=F",   "name": "Gold",     "symbol": "XAU/USD", "pip": 0.01,  "lot_value": 100},
    "XAGUSD": {"ticker": "SI=F",   "name": "Silver",   "symbol": "XAG/USD", "pip": 0.001, "lot_value": 50},
    "BTCUSD": {"ticker": "BTC-USD","name": "Bitcoin",  "symbol": "BTC/USD", "pip": 1.0,   "lot_value": 1},
    "ETHUSD": {"ticker": "ETH-USD","name": "Ethereum", "symbol": "ETH/USD", "pip": 0.1,   "lot_value": 1},
}

CONFIDENCE_THRESHOLD = 50
MIN_INDICATOR_VOTES  = 3
DEMO_BALANCE_FILE    = "demo_account.json"
FEATURES = [
    "RSI", "MACD", "MACD_signal", "MACD_hist",
    "EMA20", "EMA50", "EMA200",
    "BB_pos", "BB_width", "ATR",
    "STOCH_K", "STOCH_D", "ADX",
    "MOM", "ROC", "Return_1", "Return_5", "Vol_ratio"
]

# ─── DEMO ACCOUNT ────────────────────────────────────────────────────────────

def load_demo():
    if os.path.exists(DEMO_BALANCE_FILE):
        with open(DEMO_BALANCE_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    # Default demo account
    default = {
        "balance": 1000.0,
        "initial_balance": 1000.0,
        "equity": 1000.0,
        "open_trades": [],
        "closed_trades": [],
        "total_profit": 0.0,
        "total_loss": 0.0,
        "wins": 0,
        "losses": 0
    }
    save_demo(default)
    return default

def save_demo(data):
    with open(DEMO_BALANCE_FILE, "w") as f:
        json.dump(data, f, indent=2)

def reset_demo():
    default = {
        "balance": 1000.0,
        "initial_balance": 1000.0,
        "equity": 1000.0,
        "open_trades": [],
        "closed_trades": [],
        "total_profit": 0.0,
        "total_loss": 0.0,
        "wins": 0,
        "losses": 0
    }
    save_demo(default)
    return default

def calculate_lot_size(balance, risk_pct, entry, sl, asset):
    """Risk 1% of balance per trade with small lot"""
    risk_amount = balance * (risk_pct / 100)
    sl_distance = abs(entry - sl)
    if sl_distance == 0:
        return 0.01
    lot = round(risk_amount / (sl_distance * ASSETS[asset]["lot_value"]), 2)
    lot = max(0.01, min(lot, 0.1))  # min 0.01, max 0.1 lot (small safe lots)
    return lot

def open_demo_trade(signal):
    demo = load_demo()
    entry  = signal["entry"]
    sl     = signal["sl"]
    tp     = signal["tp"]
    asset  = signal["asset"]
    direction = signal["direction"]

    lot = calculate_lot_size(demo["balance"], 1.0, entry, sl, asset)

    trade = {
        "id":           len(demo["open_trades"]) + len(demo["closed_trades"]) + 1,
        "asset":        asset,
        "direction":    direction,
        "entry":        entry,
        "sl":           sl,
        "tp":           tp,
        "original_sl":  sl,
        "original_tp":  tp,
        "lot":          lot,
        "status":       "OPEN",
        "breakeven":    False,
        "trailing":     False,
        "open_time":    datetime.utcnow().isoformat(),
        "close_time":   None,
        "close_price":  None,
        "pnl":          0.0,
        "instructions": []
    }
    demo["open_trades"].append(trade)
    save_demo(demo)
    print(f"[DEMO] Opened {direction} {asset} @ {entry} | Lot:{lot} | SL:{sl} | TP:{tp}")
    return trade

def update_demo_trades(asset, current_price):
    """
    Smart trade management:
    1. When price moves 50% toward TP → move SL to breakeven
    2. When price moves 75% toward TP → trail SL to lock in profit
    3. Close trade if SL or TP hit
    Returns list of instructions to show user
    """
    demo = load_demo()
    instructions = []
    trades_to_close = []

    for trade in demo["open_trades"]:
        if trade["asset"] != asset:
            continue

        entry     = trade["entry"]
        sl        = trade["sl"]
        tp        = trade["tp"]
        direction = trade["direction"]
        lot       = trade["lot"]
        total_move = abs(tp - entry)

        if direction == "BUY":
            current_move = current_price - entry
            move_pct     = current_move / total_move if total_move > 0 else 0

            # Move to breakeven at 50%
            if move_pct >= 0.5 and not trade["breakeven"] and current_price > entry:
                trade["sl"]        = entry + (total_move * 0.05)  # tiny profit above entry
                trade["breakeven"] = True
                msg = f"🔒 {asset} MOVE SL TO BREAKEVEN → New SL: ${round(trade['sl'],2)} (You are now risk-free!)"
                instructions.append(msg)
                print(f"[DEMO] {msg}")

            # Trail SL at 75%
            if move_pct >= 0.75 and not trade["trailing"] and trade["breakeven"]:
                trade["sl"]      = round(entry + (total_move * 0.5), 2)
                trade["trailing"] = True
                msg = f"📈 {asset} TRAIL SL → New SL: ${trade['sl']} (Locked in 50% profit!)"
                instructions.append(msg)
                print(f"[DEMO] {msg}")

            # Continue trailing
            if trade["trailing"]:
                new_trail_sl = round(current_price - (total_move * 0.25), 2)
                if new_trail_sl > trade["sl"]:
                    trade["sl"] = new_trail_sl
                    msg = f"📊 {asset} TRAILING STOP updated → SL: ${trade['sl']}"
                    instructions.append(msg)

            # Check TP hit
            if current_price >= tp:
                pnl = round((tp - entry) * lot * ASSETS[asset]["lot_value"], 2)
                trade["status"]      = "WIN"
                trade["close_price"] = tp
                trade["close_time"]  = datetime.utcnow().isoformat()
                trade["pnl"]         = pnl
                demo["balance"]     += pnl
                demo["total_profit"]+= pnl
                demo["wins"]        += 1
                trades_to_close.append(trade)
                msg = f"🎉 {asset} TP HIT! Profit: +${pnl} | Balance: ${round(demo['balance'],2)}"
                instructions.append(msg)
                print(f"[DEMO] {msg}")

            # Check SL hit
            elif current_price <= trade["sl"]:
                pnl = round((trade["sl"] - entry) * lot * ASSETS[asset]["lot_value"], 2)
                trade["status"]      = "WIN" if pnl > 0 else "LOSS"
                trade["close_price"] = trade["sl"]
                trade["close_time"]  = datetime.utcnow().isoformat()
                trade["pnl"]         = pnl
                demo["balance"]     += pnl
                if pnl > 0:
                    demo["total_profit"] += pnl
                    demo["wins"]         += 1
                    msg = f"✅ {asset} SL hit at profit! +${pnl} | Balance: ${round(demo['balance'],2)}"
                else:
                    demo["total_loss"] += abs(pnl)
                    demo["losses"]     += 1
                    msg = f"❌ {asset} SL hit. Loss: ${pnl} | Balance: ${round(demo['balance'],2)}"
                trades_to_close.append(trade)
                instructions.append(msg)
                print(f"[DEMO] {msg}")

        elif direction == "SELL":
            current_move = entry - current_price
            move_pct     = current_move / total_move if total_move > 0 else 0

            # Breakeven at 50%
            if move_pct >= 0.5 and not trade["breakeven"] and current_price < entry:
                trade["sl"]        = entry - (total_move * 0.05)
                trade["breakeven"] = True
                msg = f"🔒 {asset} MOVE SL TO BREAKEVEN → New SL: ${round(trade['sl'],2)} (Risk-free!)"
                instructions.append(msg)
                print(f"[DEMO] {msg}")

            # Trail at 75%
            if move_pct >= 0.75 and not trade["trailing"] and trade["breakeven"]:
                trade["sl"]       = round(entry - (total_move * 0.5), 2)
                trade["trailing"] = True
                msg = f"📉 {asset} TRAIL SL → New SL: ${trade['sl']} (Locked in 50% profit!)"
                instructions.append(msg)
                print(f"[DEMO] {msg}")

            # Continue trailing
            if trade["trailing"]:
                new_trail_sl = round(current_price + (total_move * 0.25), 2)
                if new_trail_sl < trade["sl"]:
                    trade["sl"] = new_trail_sl
                    msg = f"📊 {asset} TRAILING STOP updated → SL: ${trade['sl']}"
                    instructions.append(msg)

            # TP hit
            if current_price <= tp:
                pnl = round((entry - tp) * lot * ASSETS[asset]["lot_value"], 2)
                trade["status"]      = "WIN"
                trade["close_price"] = tp
                trade["close_time"]  = datetime.utcnow().isoformat()
                trade["pnl"]         = pnl
                demo["balance"]     += pnl
                demo["total_profit"]+= pnl
                demo["wins"]        += 1
                trades_to_close.append(trade)
                msg = f"🎉 {asset} TP HIT! Profit: +${pnl} | Balance: ${round(demo['balance'],2)}"
                instructions.append(msg)
                print(f"[DEMO] {msg}")

            # SL hit
            elif current_price >= trade["sl"]:
                pnl = round((entry - trade["sl"]) * lot * ASSETS[asset]["lot_value"], 2)
                trade["status"]      = "WIN" if pnl > 0 else "LOSS"
                trade["close_price"] = trade["sl"]
                trade["close_time"]  = datetime.utcnow().isoformat()
                trade["pnl"]         = pnl
                demo["balance"]     += pnl
                if pnl > 0:
                    demo["total_profit"] += pnl
                    demo["wins"]         += 1
                    msg = f"✅ {asset} SL hit at profit! +${pnl} | Balance: ${round(demo['balance'],2)}"
                else:
                    demo["total_loss"] += abs(pnl)
                    demo["losses"]     += 1
                    msg = f"❌ {asset} SL hit. Loss: ${pnl} | Balance: ${round(demo['balance'],2)}"
                trades_to_close.append(trade)
                instructions.append(msg)
                print(f"[DEMO] {msg}")

    # Move closed trades
    for t in trades_to_close:
        demo["open_trades"].remove(t)
        demo["closed_trades"].append(t)

    # Calculate equity (balance + open trade floating PnL)
    equity = demo["balance"]
    for t in demo["open_trades"]:
        if t["asset"] == asset:
            if t["direction"] == "BUY":
                floating = (current_price - t["entry"]) * t["lot"] * ASSETS[asset]["lot_value"]
            else:
                floating = (t["entry"] - current_price) * t["lot"] * ASSETS[asset]["lot_value"]
            equity += floating
    demo["equity"] = round(equity, 2)

    save_demo(demo)
    return instructions

def get_demo_summary():
    demo = load_demo()
    total = demo["wins"] + demo["losses"]
    win_rate = round(demo["wins"] / total * 100, 1) if total > 0 else 0
    profit = round(demo["balance"] - demo["initial_balance"], 2)
    return {
        "balance":         round(demo["balance"], 2),
        "equity":          round(demo["equity"], 2),
        "initial_balance": demo["initial_balance"],
        "profit":          profit,
        "profit_pct":      round(profit / demo["initial_balance"] * 100, 1),
        "total_profit":    round(demo["total_profit"], 2),
        "total_loss":      round(demo["total_loss"], 2),
        "wins":            demo["wins"],
        "losses":          demo["losses"],
        "win_rate":        win_rate,
        "open_trades":     len(demo["open_trades"]),
        "open_trade_list": demo["open_trades"],
        "closed_trades":   demo["closed_trades"][-20:]  # last 20
    }

# ─── DATA ────────────────────────────────────────────────────────────────────

def fetch_data(ticker):
    df = yf.download(ticker, period="730d", interval="1h", auto_adjust=True)
    df.columns = [c[0] if isinstance(c, tuple) else c for c in df.columns]
    df.dropna(inplace=True)
    print(f"  [{ticker}] Downloaded {len(df)} candles")
    return df

def add_indicators(df):
    c = df["Close"]
    delta = c.diff()
    gain  = delta.clip(lower=0).rolling(14).mean()
    loss  = -delta.clip(upper=0).rolling(14).mean()
    df["RSI"] = 100 - (100 / (1 + gain / loss))
    ema12 = c.ewm(span=12).mean()
    ema26 = c.ewm(span=26).mean()
    df["MACD"]        = ema12 - ema26
    df["MACD_signal"] = df["MACD"].ewm(span=9).mean()
    df["MACD_hist"]   = df["MACD"] - df["MACD_signal"]
    df["EMA20"]  = c.ewm(span=20).mean()
    df["EMA50"]  = c.ewm(span=50).mean()
    df["EMA200"] = c.ewm(span=200).mean()
    sma20 = c.rolling(20).mean()
    std20 = c.rolling(20).std()
    df["BB_upper"] = sma20 + 2 * std20
    df["BB_lower"] = sma20 - 2 * std20
    df["BB_width"] = df["BB_upper"] - df["BB_lower"]
    df["BB_pos"]   = (c - df["BB_lower"]) / df["BB_width"]
    hl = df["High"] - df["Low"]
    hc = (df["High"] - c.shift()).abs()
    lc = (df["Low"]  - c.shift()).abs()
    df["ATR"] = pd.concat([hl, hc, lc], axis=1).max(axis=1).rolling(14).mean()
    low14  = df["Low"].rolling(14).min()
    high14 = df["High"].rolling(14).max()
    df["STOCH_K"] = 100 * (c - low14) / (high14 - low14)
    df["STOCH_D"] = df["STOCH_K"].rolling(3).mean()
    plus_dm  = df["High"].diff().clip(lower=0)
    minus_dm = (-df["Low"].diff()).clip(lower=0)
    tr       = pd.concat([hl, hc, lc], axis=1).max(axis=1)
    atr14    = tr.rolling(14).mean()
    df["ADX"]      = 100 * (plus_dm.rolling(14).mean() / atr14 - minus_dm.rolling(14).mean() / atr14).abs().rolling(14).mean()
    df["MOM"]      = c.diff(10)
    df["ROC"]      = c.pct_change(10) * 100
    df["Return_1"] = c.pct_change(1)
    df["Return_5"] = c.pct_change(5)
    df["Vol_ratio"]= df["Volume"] / df["Volume"].rolling(20).mean()
    df.dropna(inplace=True)
    return df

# ─── INDICATOR VOTES ─────────────────────────────────────────────────────────

def indicator_votes(row):
    votes = []
    votes.append(1 if row["RSI"] < 35 else -1 if row["RSI"] > 65 else 0)
    if row["MACD"] > row["MACD_signal"] and row["MACD_hist"] > 0: votes.append(1)
    elif row["MACD"] < row["MACD_signal"] and row["MACD_hist"] < 0: votes.append(-1)
    else: votes.append(0)
    if row["EMA20"] > row["EMA50"] > row["EMA200"]: votes.append(1)
    elif row["EMA20"] < row["EMA50"] < row["EMA200"]: votes.append(-1)
    else: votes.append(0)
    votes.append(1 if row["BB_pos"] < 0.2 else -1 if row["BB_pos"] > 0.8 else 0)
    if row["STOCH_K"] < 25 and row["STOCH_K"] > row["STOCH_D"]: votes.append(1)
    elif row["STOCH_K"] > 75 and row["STOCH_K"] < row["STOCH_D"]: votes.append(-1)
    else: votes.append(0)
    if row["ADX"] > 25: votes.append(1 if row["EMA20"] > row["EMA50"] else -1)
    else: votes.append(0)
    if row["MOM"] > 0 and row["ROC"] > 0.3: votes.append(1)
    elif row["MOM"] < 0 and row["ROC"] < -0.3: votes.append(-1)
    else: votes.append(0)
    return votes.count(1), votes.count(-1), len(votes)

# ─── MODEL ───────────────────────────────────────────────────────────────────

def _model_path(asset):   return f"model_{asset}.pkl"
def _scaler_path(asset):  return f"scaler_{asset}.pkl"
def _history_path(asset): return f"history_{asset}.json"

def train_model(df, asset):
    future = df["Close"].shift(-8) / df["Close"] - 1
    df = df.copy()
    df["Label"] = 0
    df.loc[future > 0.003,  "Label"] = 1
    df.loc[future < -0.003, "Label"] = -1
    df.dropna(inplace=True)
    X = df[FEATURES].values
    y = df["Label"].values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    model = RandomForestClassifier(n_estimators=300, max_depth=10,
                                   min_samples_leaf=20, random_state=42,
                                   class_weight="balanced")
    model.fit(X_scaled, y)
    with open(_model_path(asset),  "wb") as f: pickle.dump(model,  f)
    with open(_scaler_path(asset), "wb") as f: pickle.dump(scaler, f)
    print(f"  [{asset}] Model trained on {len(df)} samples")
    return model, scaler

def load_model(asset):
    mp, sp = _model_path(asset), _scaler_path(asset)
    if os.path.exists(mp) and os.path.exists(sp):
        with open(mp, "rb") as f: model  = pickle.load(f)
        with open(sp, "rb") as f: scaler = pickle.load(f)
        return model, scaler
    return None, None

# ─── SIGNAL ──────────────────────────────────────────────────────────────────

def generate_signal(model, scaler, df, asset):
    latest    = df.iloc[-1]
    X_scaled  = scaler.transform(df[FEATURES].iloc[-1:].values)
    ml_pred   = model.predict(X_scaled)[0]
    proba     = model.predict_proba(X_scaled)[0]
    ml_conf   = round(max(proba) * 100, 1)
    buy_v, sell_v, total = indicator_votes(latest)
    close = float(latest["Close"])
    atr   = float(latest["ATR"])

    # ── Pattern Analysis (S/R, breakout, chart patterns, missed trade learning) ──
    pat_model  = _pattern_models.get(asset)
    pat_scaler = _pattern_scalers.get(asset)
    pattern    = full_pattern_analysis(df, asset, pat_model, pat_scaler)
    pat_dir    = pattern["direction"]   # BUY / SELL / WAIT
    pat_score  = pattern["score"]

    # ── Combine ML signal + Pattern signal ──
    direction = "WAIT"
    reason    = []
    instructions = []

    # Primary signal: ML confidence >= 50% AND enough indicator votes
    ml_buy  = ml_pred == 1  and buy_v  >= MIN_INDICATOR_VOTES and ml_conf >= CONFIDENCE_THRESHOLD
    ml_sell = ml_pred == -1 and sell_v >= MIN_INDICATOR_VOTES and ml_conf >= CONFIDENCE_THRESHOLD

    # VSISA signal (from skills doc — primary driver)
    vsisa     = pattern.get("vsisa", {})
    vsisa_score = vsisa.get("score", 0)
    vsisa_dir   = "BUY" if vsisa_score >= 2 else "SELL" if vsisa_score <= -2 else "WAIT"

    if ml_buy and pat_dir in ("BUY", "WAIT"):
        direction = "BUY"
        reason = [f"ML: BUY ({ml_conf}%)", f"{buy_v}/{total} indicators agree"]
    elif ml_sell and pat_dir in ("SELL", "WAIT"):
        direction = "SELL"
        reason = [f"ML: SELL ({ml_conf}%)", f"{sell_v}/{total} indicators agree"]
    # VSISA standalone — if structure is clear, take the trade
    elif vsisa_dir == "BUY" and pat_dir in ("BUY", "WAIT"):
        direction = "BUY"
        reason = [f"VSISA BUY (score:{vsisa_score})", vsisa.get("structure", "")]
    elif vsisa_dir == "SELL" and pat_dir in ("SELL", "WAIT"):
        direction = "SELL"
        reason = [f"VSISA SELL (score:{vsisa_score})", vsisa.get("structure", "")]
    elif pat_dir == "BUY"  and pat_score >= 2 and ml_conf >= 50:
        direction = "BUY"
        reason = [f"Pattern BUY (score:{pat_score})", f"ML: {ml_conf}% supporting"]
    elif pat_dir == "SELL" and pat_score <= -2 and ml_conf >= 50:
        direction = "SELL"
        reason = [f"Pattern SELL (score:{pat_score})", f"ML: {ml_conf}% supporting"]
    else:
        reason = [f"No consensus. ML:{ml_conf}% | BUY={buy_v} SELL={sell_v} | Pattern:{pat_dir}({pat_score})"]

    # Add pattern reasons
    reason += pattern["reasons"][:3]

    sl = tp = rr = None
    demo = load_demo()
    lot  = 0.01

    # Adjust SL/TP based on S/R levels
    sr = pattern["sr_levels"]
    nearest_sup = sr.get("nearest_support",    [{}])[0].get("price") if sr.get("nearest_support")    else None
    nearest_res = sr.get("nearest_resistance", [{}])[0].get("price") if sr.get("nearest_resistance") else None

    if direction == "BUY":
        sl = round(nearest_sup - atr * 0.3, 2) if nearest_sup else round(close - 1.5 * atr, 2)
        tp = round(nearest_res - atr * 0.1, 2) if nearest_res else round(close + 2.5 * atr, 2)
        if tp <= close: tp = round(close + 2.5 * atr, 2)
        if sl >= close: sl = round(close - 1.5 * atr, 2)
        rr_val = round((tp - close) / (close - sl), 2) if (close - sl) > 0 else 1.67
        rr  = f"1:{rr_val}"
        lot = calculate_lot_size(demo["balance"], 1.0, close, sl, asset)
        instructions = [
            f"📌 BUY {asset} NOW at market price ~${close}",
            f"🛑 Set Stop Loss at: ${sl}" + (f" (below support ${nearest_sup})" if nearest_sup else ""),
            f"🎯 Set Take Profit at: ${tp}" + (f" (below resistance ${nearest_res})" if nearest_res else ""),
            f"📦 Use small lot size: {lot}",
            f"🔒 When price reaches ${round(close + (tp-close)*0.5, 2)} → Move SL to breakeven",
            f"📈 When price reaches ${round(close + (tp-close)*0.75, 2)} → Trail SL to lock profit",
        ]
    elif direction == "SELL":
        sl = round(nearest_res + atr * 0.3, 2) if nearest_res else round(close + 1.5 * atr, 2)
        tp = round(nearest_sup + atr * 0.1, 2) if nearest_sup else round(close - 2.5 * atr, 2)
        if tp >= close: tp = round(close - 2.5 * atr, 2)
        if sl <= close: sl = round(close + 1.5 * atr, 2)
        rr_val = round((close - tp) / (sl - close), 2) if (sl - close) > 0 else 1.67
        rr  = f"1:{rr_val}"
        lot = calculate_lot_size(demo["balance"], 1.0, close, sl, asset)
        instructions = [
            f"📌 SELL {asset} NOW at market price ~${close}",
            f"🛑 Set Stop Loss at: ${sl}" + (f" (above resistance ${nearest_res})" if nearest_res else ""),
            f"🎯 Set Take Profit at: ${tp}" + (f" (above support ${nearest_sup})" if nearest_sup else ""),
            f"📦 Use small lot size: {lot}",
            f"🔒 When price reaches ${round(close - (close-tp)*0.5, 2)} → Move SL to breakeven",
            f"📉 When price reaches ${round(close - (close-tp)*0.75, 2)} → Trail SL to lock profit",
        ]

    # Per-indicator votes
    ind_keys  = ["RSI", "MACD", "EMA Trend", "Bollinger", "Stochastic", "ADX", "Momentum"]
    ind_votes = {}
    bg = sg = 0
    for k in ind_keys:
        if bg < buy_v:    ind_votes[k] = "BUY";  bg += 1
        elif sg < sell_v: ind_votes[k] = "SELL"; sg += 1
        else:             ind_votes[k] = "NEUTRAL"

    return {
        "asset": asset, "symbol": ASSETS[asset]["symbol"], "name": ASSETS[asset]["name"],
        "direction": direction, "entry": round(close, 2),
        "sl": sl, "tp": tp, "rr": rr, "lot": lot,
        "ml_confidence":    ml_conf,
        "buy_votes":        buy_v,
        "sell_votes":       sell_v,
        "total_indicators": total,
        "indicator_votes":  ind_votes,
        "reason":           reason,
        "instructions":     instructions,
        # Pattern analysis extras
        "pattern_score":    pat_score,
        "pattern_dir":      pat_dir,
        "trend":            pattern["trend"],
        "breakout":         pattern["breakout"],
        "chart_patterns":   [p["name"] for p in pattern["chart_patterns"]],
        "sr_levels":        {
            "nearest_support":    sr.get("nearest_support",    [])[:2],
            "nearest_resistance": sr.get("nearest_resistance", [])[:2],
        },
        "volume_signal":    pattern["volume"]["signal"],
        "volume_desc":      pattern["volume"]["desc"],
        "vsisa_direction":  pattern["vsisa"]["direction"],
        "vsisa_score":      pattern["vsisa"]["score"],
        "vsisa_structure":  pattern["vsisa"]["structure"],
        "vsisa_reasons":    pattern["vsisa"]["reasons"],
        "timestamp":        datetime.utcnow().isoformat(),
        "result": None, "pnl": None
    }

# ─── HISTORY ─────────────────────────────────────────────────────────────────

def load_history(asset):
    path = _history_path(asset)
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f: return json.load(f)
    return {"signals": []}

def load_all_history():
    all_signals = []
    for asset in ASSETS:
        for s in load_history(asset)["signals"]:
            all_signals.append(s)
    all_signals.sort(key=lambda x: x.get("timestamp", ""), reverse=True)
    return {"signals": all_signals}

def save_signal(signal):
    if signal["direction"] == "WAIT": return
    history = load_history(signal["asset"])
    history["signals"].append(signal)
    with open(_history_path(signal["asset"]), "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2, ensure_ascii=False)

def get_stats(asset=None):
    signals = load_history(asset)["signals"] if asset else load_all_history()["signals"]
    done     = [s for s in signals if s.get("result")]
    total    = len(done)
    wins     = sum(1 for s in done if s["result"] == "WIN")
    losses   = total - wins
    pnl      = round(sum(s.get("pnl", 0) for s in done), 2)
    win_rate = round(wins / total * 100, 1) if total > 0 else 0
    open_t   = len([s for s in signals if not s.get("result")])
    return {"total": total, "wins": wins, "losses": losses,
            "win_rate": win_rate, "total_pnl": pnl, "open_trades": open_t}

# ─── LIVE PRICE ──────────────────────────────────────────────────────────────

def get_live_price(asset):
    try:
        data = yf.Ticker(ASSETS[asset]["ticker"]).history(period="1d", interval="1m")
        if not data.empty:
            return round(float(data["Close"].iloc[-1]), 2)
    except: pass
    return None

def get_all_prices():
    return {asset: get_live_price(asset) for asset in ASSETS}

# ─── ENGINE ──────────────────────────────────────────────────────────────────

_models  = {}
_scalers = {}
_dfs     = {}
_latest_instructions = {}  # asset -> list of instructions
_pattern_models  = {}
_pattern_scalers = {}

def initialize():
    load_demo()  # ensure demo account exists
    for asset, info in ASSETS.items():
        print(f"\nInitializing {info['name']} ({asset})...")
        df = fetch_data(info["ticker"])
        df = add_indicators(df)
        _dfs[asset] = df

        # Use saved model if exists, only train if missing
        model, scaler = load_model(asset)
        if model is not None:
            print(f"  [{asset}] Loaded saved model.")
            _models[asset], _scalers[asset] = model, scaler
        else:
            print(f"  [{asset}] No saved model found, training...")
            _models[asset], _scalers[asset] = train_model(df, asset)

        # Use saved pattern model if exists, only train if missing
        pm, ps = load_pattern_model(asset)
        if pm is not None:
            print(f"  [{asset}] Loaded saved pattern model.")
            _pattern_models[asset], _pattern_scalers[asset] = pm, ps
        else:
            print(f"  [{asset}] No saved pattern model, training...")
            extract_missed_trades(df, asset)
            _pattern_models[asset], _pattern_scalers[asset] = train_pattern_model(df, asset)

    print("\nAll assets ready!")

def run_signal(asset):
    df = fetch_data(ASSETS[asset]["ticker"])
    df = add_indicators(df)
    _dfs[asset] = df
    price = get_live_price(asset) or float(df["Close"].iloc[-1])

    # Update demo trades with smart management
    instructions = update_demo_trades(asset, price)
    if instructions:
        _latest_instructions[asset] = instructions

    signal = generate_signal(_models[asset], _scalers[asset], df, asset)

    if signal["direction"] != "WAIT":
        save_signal(signal)
        # Only open if no existing open trade for this asset
        demo = load_demo()
        already_open = any(t["asset"] == asset and t["status"] == "OPEN" for t in demo["open_trades"])
        if not already_open:
            open_demo_trade(signal)
            print(f"[{asset}] {signal['direction']} @ {signal['entry']} TP:{signal['tp']} SL:{signal['sl']} Conf:{signal['ml_confidence']}%")
        else:
            print(f"[{asset}] Signal {signal['direction']} but trade already open, skipping.")
    else:
        print(f"[{asset}] No signal. {signal['reason'][0]}")

    return signal

def run_all_signals():
    return {asset: run_signal(asset) for asset in ASSETS}

def get_trade_instructions(asset):
    return _latest_instructions.get(asset, [])

if __name__ == "__main__":
    initialize()
    run_all_signals()
