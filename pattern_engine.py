"""
Pattern Engine — Advanced Technical Analysis Module
Learns from past missed trades, detects S/R levels, breakouts,
chart patterns, and improves signal quality over time.
"""

import numpy as np
import pandas as pd
import json
import os
import pickle
from datetime import datetime
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler

# ─── PATHS ───────────────────────────────────────────────────────────────────

def _pattern_model_path(asset):  return f"pattern_model_{asset}.pkl"
def _pattern_scaler_path(asset): return f"pattern_scaler_{asset}.pkl"
def _missed_trades_path(asset):  return f"missed_trades_{asset}.json"
def _sr_levels_path(asset):      return f"sr_levels_{asset}.json"

# ─── SUPPORT & RESISTANCE ─────────────────────────────────────────────────────

def detect_support_resistance(df, lookback=200, sensitivity=0.002):
    """
    Detect key S/R levels using pivot points and price clustering.
    sensitivity: % distance to cluster nearby levels together
    """
    recent = df.tail(lookback).copy()
    highs  = recent["High"].values
    lows   = recent["Low"].values
    closes = recent["Close"].values

    levels = []

    # Pivot highs (resistance)
    for i in range(2, len(highs) - 2):
        if highs[i] > highs[i-1] and highs[i] > highs[i-2] and \
           highs[i] > highs[i+1] and highs[i] > highs[i+2]:
            levels.append({"price": float(highs[i]), "type": "resistance", "touches": 1})

    # Pivot lows (support)
    for i in range(2, len(lows) - 2):
        if lows[i] < lows[i-1] and lows[i] < lows[i-2] and \
           lows[i] < lows[i+1] and lows[i] < lows[i+2]:
            levels.append({"price": float(lows[i]), "type": "support", "touches": 1})

    # Cluster nearby levels
    clustered = []
    used = set()
    for i, lvl in enumerate(levels):
        if i in used:
            continue
        group = [lvl["price"]]
        for j, other in enumerate(levels):
            if j != i and j not in used:
                if abs(lvl["price"] - other["price"]) / lvl["price"] < sensitivity:
                    group.append(other["price"])
                    used.add(j)
        used.add(i)
        avg_price = float(np.mean(group))
        clustered.append({
            "price":   round(avg_price, 4),
            "type":    lvl["type"],
            "touches": len(group),
            "strength": "strong" if len(group) >= 3 else "moderate" if len(group) == 2 else "weak"
        })

    # Sort by touches (strongest first)
    clustered.sort(key=lambda x: x["touches"], reverse=True)

    current_price = float(closes[-1])

    # Tag nearest levels
    supports    = sorted([l for l in clustered if l["price"] < current_price], key=lambda x: x["price"], reverse=True)
    resistances = sorted([l for l in clustered if l["price"] > current_price], key=lambda x: x["price"])

    return {
        "current_price":      round(current_price, 4),
        "nearest_support":    supports[:3]    if supports    else [],
        "nearest_resistance": resistances[:3] if resistances else [],
        "all_levels":         clustered[:20],
        "updated":            datetime.utcnow().isoformat()
    }


def save_sr_levels(asset, levels):
    with open(_sr_levels_path(asset), "w") as f:
        json.dump(levels, f, indent=2)


def load_sr_levels(asset):
    path = _sr_levels_path(asset)
    if os.path.exists(path):
        with open(path, "r") as f:
            return json.load(f)
    return {}


def get_sr_context(df, asset):
    """Returns S/R analysis + whether price is near a key level."""
    levels = detect_support_resistance(df)
    save_sr_levels(asset, levels)

    current = levels["current_price"]
    context = {"near_support": False, "near_resistance": False, "level_price": None, "level_strength": None}

    for sup in levels["nearest_support"]:
        dist_pct = abs(current - sup["price"]) / current * 100
        if dist_pct < 0.3:  # within 0.3%
            context["near_support"]   = True
            context["level_price"]    = sup["price"]
            context["level_strength"] = sup["strength"]
            break

    for res in levels["nearest_resistance"]:
        dist_pct = abs(current - res["price"]) / current * 100
        if dist_pct < 0.3:
            context["near_resistance"] = True
            context["level_price"]     = res["price"]
            context["level_strength"]  = res["strength"]
            break

    return levels, context

# ─── BREAKOUT DETECTION ───────────────────────────────────────────────────────

def detect_breakout(df, sr_levels):
    """
    Detect if price just broke above resistance or below support.
    Returns breakout info or None.
    """
    if not sr_levels:
        return None

    closes  = df["Close"].values
    volumes = df["Volume"].values
    current = float(closes[-1])
    prev    = float(closes[-2])
    avg_vol = float(np.mean(volumes[-20:]))
    cur_vol = float(volumes[-1])
    vol_surge = cur_vol > avg_vol * 1.5  # 50% above average volume

    for res in sr_levels.get("nearest_resistance", []):
        level = res["price"]
        # Price crossed above resistance
        if prev < level < current:
            return {
                "type":      "BULLISH_BREAKOUT",
                "direction": "BUY",
                "level":     level,
                "strength":  res["strength"],
                "vol_surge": vol_surge,
                "confirmed": vol_surge and res["strength"] in ("strong", "moderate"),
                "message":   f"🚀 Bullish breakout above ${level} resistance ({res['strength']})"
            }

    for sup in sr_levels.get("nearest_support", []):
        level = sup["price"]
        # Price crossed below support
        if prev > level > current:
            return {
                "type":      "BEARISH_BREAKOUT",
                "direction": "SELL",
                "level":     level,
                "strength":  sup["strength"],
                "vol_surge": vol_surge,
                "confirmed": vol_surge and sup["strength"] in ("strong", "moderate"),
                "message":   f"📉 Bearish breakdown below ${level} support ({sup['strength']})"
            }

    return None

# ─── CHART PATTERN DETECTION ─────────────────────────────────────────────────

def detect_chart_patterns(df):
    """
    Detect common chart patterns from recent candles.
    Returns list of detected patterns.
    """
    patterns = []
    c = df["Close"].values
    h = df["High"].values
    l = df["Low"].values
    o = df["Open"].values

    if len(c) < 50:
        return patterns

    # ── Candlestick patterns (last 3 candles) ──
    c1, c2, c3 = c[-3], c[-2], c[-1]
    o1, o2, o3 = o[-3], o[-2], o[-1]
    h1, h2, h3 = h[-3], h[-2], h[-1]
    l1, l2, l3 = l[-3], l[-2], l[-1]

    body2 = abs(c2 - o2)
    body3 = abs(c3 - o3)
    range2 = h2 - l2
    range3 = h3 - l3

    # Doji (indecision)
    if range3 > 0 and body3 / range3 < 0.1:
        patterns.append({"name": "Doji", "direction": "NEUTRAL",
                         "desc": "Indecision candle — possible reversal ahead"})

    # Hammer (bullish reversal at bottom)
    lower_wick3 = min(o3, c3) - l3
    upper_wick3 = h3 - max(o3, c3)
    if range3 > 0 and lower_wick3 > 2 * body3 and upper_wick3 < body3 * 0.3:
        patterns.append({"name": "Hammer", "direction": "BUY",
                         "desc": "🔨 Hammer — bullish reversal signal"})

    # Shooting Star (bearish reversal at top)
    if range3 > 0 and upper_wick3 > 2 * body3 and lower_wick3 < body3 * 0.3:
        patterns.append({"name": "Shooting Star", "direction": "SELL",
                         "desc": "⭐ Shooting Star — bearish reversal signal"})

    # Bullish Engulfing
    if o2 > c2 and c3 > o3 and c3 > o2 and o3 < c2:
        patterns.append({"name": "Bullish Engulfing", "direction": "BUY",
                         "desc": "📈 Bullish Engulfing — strong buy signal"})

    # Bearish Engulfing
    if c2 > o2 and o3 > c3 and o3 > c2 and c3 < o2:
        patterns.append({"name": "Bearish Engulfing", "direction": "SELL",
                         "desc": "📉 Bearish Engulfing — strong sell signal"})

    # Morning Star (3-candle bullish reversal)
    if o1 > c1 and body2 < abs(c1 - o1) * 0.3 and c3 > o3 and c3 > (o1 + c1) / 2:
        patterns.append({"name": "Morning Star", "direction": "BUY",
                         "desc": "🌅 Morning Star — strong bullish reversal"})

    # Evening Star (3-candle bearish reversal)
    if c1 > o1 and body2 < abs(c1 - o1) * 0.3 and o3 > c3 and c3 < (o1 + c1) / 2:
        patterns.append({"name": "Evening Star", "direction": "SELL",
                         "desc": "🌆 Evening Star — strong bearish reversal"})

    # ── Trend patterns (last 20-50 candles) ──
    recent_h = h[-20:]
    recent_l = l[-20:]
    recent_c = c[-20:]

    # Higher Highs + Higher Lows = Uptrend
    hh = all(recent_h[i] >= recent_h[i-1] for i in range(-5, 0))
    hl = all(recent_l[i] >= recent_l[i-1] for i in range(-5, 0))
    if hh and hl:
        patterns.append({"name": "Uptrend", "direction": "BUY",
                         "desc": "📈 Strong uptrend — Higher Highs & Higher Lows"})

    # Lower Highs + Lower Lows = Downtrend
    lh = all(recent_h[i] <= recent_h[i-1] for i in range(-5, 0))
    ll = all(recent_l[i] <= recent_l[i-1] for i in range(-5, 0))
    if lh and ll:
        patterns.append({"name": "Downtrend", "direction": "SELL",
                         "desc": "📉 Strong downtrend — Lower Highs & Lower Lows"})

    # Double Bottom (bullish)
    lows50 = l[-50:]
    min1_idx = np.argmin(lows50[:25])
    min2_idx = np.argmin(lows50[25:]) + 25
    if abs(lows50[min1_idx] - lows50[min2_idx]) / lows50[min1_idx] < 0.005:
        patterns.append({"name": "Double Bottom", "direction": "BUY",
                         "desc": "W 双底 Double Bottom — strong bullish reversal"})

    # Double Top (bearish)
    highs50 = h[-50:]
    max1_idx = np.argmax(highs50[:25])
    max2_idx = np.argmax(highs50[25:]) + 25
    if abs(highs50[max1_idx] - highs50[max2_idx]) / highs50[max1_idx] < 0.005:
        patterns.append({"name": "Double Top", "direction": "SELL",
                         "desc": "M 双顶 Double Top — strong bearish reversal"})

    return patterns

# ─── MISSED TRADE LEARNING ────────────────────────────────────────────────────

PATTERN_FEATURES = [
    "RSI", "MACD", "MACD_hist", "EMA20", "EMA50", "EMA200",
    "BB_pos", "BB_width", "ATR", "STOCH_K", "STOCH_D", "ADX",
    "MOM", "ROC", "Return_1", "Return_5", "Vol_ratio",
    # Extra pattern features
    "body_ratio", "upper_wick_ratio", "lower_wick_ratio",
    "price_vs_ema20", "price_vs_ema50", "price_vs_ema200",
    "atr_ratio", "vol_trend"
]


def add_pattern_features(df):
    """Add extra features for pattern learning."""
    c = df["Close"]
    o = df["Open"]
    h = df["High"]
    l = df["Low"]

    body  = (c - o).abs()
    rng   = h - l
    df["body_ratio"]        = body / rng.replace(0, np.nan)
    df["upper_wick_ratio"]  = (h - c.combine(o, max)) / rng.replace(0, np.nan)
    df["lower_wick_ratio"]  = (c.combine(o, min) - l) / rng.replace(0, np.nan)
    df["price_vs_ema20"]    = (c - df["EMA20"]) / df["EMA20"]
    df["price_vs_ema50"]    = (c - df["EMA50"]) / df["EMA50"]
    df["price_vs_ema200"]   = (c - df["EMA200"]) / df["EMA200"]
    df["atr_ratio"]         = df["ATR"] / c
    df["vol_trend"]         = df["Volume"].rolling(5).mean() / df["Volume"].rolling(20).mean()
    df.fillna(0, inplace=True)
    return df


def extract_missed_trades(df, asset, threshold=0.005):
    """
    Scan historical data for candles where price moved significantly
    but no signal was generated — these are 'missed trades'.
    Labels: 1=should have bought, -1=should have sold, 0=no trade
    """
    df = df.copy()
    df = add_pattern_features(df)

    future_return = df["Close"].shift(-10) / df["Close"] - 1
    labels = np.zeros(len(df))
    labels[future_return >  threshold] =  1   # missed BUY
    labels[future_return < -threshold] = -1   # missed SELL

    missed = []
    for i in range(len(df)):
        if labels[i] != 0:
            row = df.iloc[i]
            feat = {}
            for f in PATTERN_FEATURES:
                feat[f] = float(row.get(f, 0))
            missed.append({
                "timestamp": str(df.index[i]),
                "label":     int(labels[i]),
                "features":  feat,
                "close":     float(row["Close"]),
                "future_return": float(future_return.iloc[i]) if not pd.isna(future_return.iloc[i]) else 0
            })

    # Save missed trades
    path = _missed_trades_path(asset)
    with open(path, "w") as f:
        json.dump({"asset": asset, "missed": missed[-500:], "total": len(missed),
                   "updated": datetime.utcnow().isoformat()}, f, indent=2)

    print(f"  [{asset}] Found {len(missed)} missed trade patterns")
    return missed


def train_pattern_model(df, asset):
    """
    Train a pattern recognition model on historical data
    including missed trades to improve future signal detection.
    """
    df = df.copy()
    df = add_pattern_features(df)

    # Label: what happened 10 candles later
    future = df["Close"].shift(-10) / df["Close"] - 1
    df["PatternLabel"] = 0
    df.loc[future >  0.004, "PatternLabel"] =  1
    df.loc[future < -0.004, "PatternLabel"] = -1
    df.dropna(inplace=True)

    available = [f for f in PATTERN_FEATURES if f in df.columns]
    X = df[available].values
    y = df["PatternLabel"].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = GradientBoostingClassifier(
        n_estimators=200, max_depth=4,
        learning_rate=0.05, subsample=0.8,
        random_state=42
    )
    model.fit(X_scaled, y)

    with open(_pattern_model_path(asset),  "wb") as f: pickle.dump(model,  f)
    with open(_pattern_scaler_path(asset), "wb") as f: pickle.dump(scaler, f)

    print(f"  [{asset}] Pattern model trained on {len(df)} samples")
    return model, scaler


def load_pattern_model(asset):
    mp = _pattern_model_path(asset)
    sp = _pattern_scaler_path(asset)
    if os.path.exists(mp) and os.path.exists(sp):
        with open(mp, "rb") as f: model  = pickle.load(f)
        with open(sp, "rb") as f: scaler = pickle.load(f)
        return model, scaler
    return None, None


def get_pattern_signal(model, scaler, df):
    """Run pattern model on latest candle."""
    if model is None:
        return 0, 0.0
    df2 = add_pattern_features(df.copy())
    available = [f for f in PATTERN_FEATURES if f in df2.columns]
    row = df2[available].iloc[-1:].values
    row_scaled = scaler.transform(row)
    pred  = model.predict(row_scaled)[0]
    proba = model.predict_proba(row_scaled)[0]
    conf  = round(max(proba) * 100, 1)
    return int(pred), conf

# ─── TREND ANALYSIS ───────────────────────────────────────────────────────────

def analyze_trend(df):
    """Multi-timeframe trend analysis."""
    c = df["Close"]

    # Short term (last 20 candles)
    short_slope  = float(np.polyfit(range(20), c.values[-20:], 1)[0])
    # Medium term (last 50 candles)
    medium_slope = float(np.polyfit(range(50), c.values[-50:], 1)[0])
    # Long term (last 200 candles)
    long_slope   = float(np.polyfit(range(200), c.values[-200:], 1)[0])

    def slope_to_trend(s, price):
        pct = s / price * 100
        if pct >  0.01: return "BULLISH"
        if pct < -0.01: return "BEARISH"
        return "SIDEWAYS"

    price = float(c.iloc[-1])
    short_trend  = slope_to_trend(short_slope,  price)
    medium_trend = slope_to_trend(medium_slope, price)
    long_trend   = slope_to_trend(long_slope,   price)

    # Trend alignment
    trends = [short_trend, medium_trend, long_trend]
    bull_count = trends.count("BULLISH")
    bear_count = trends.count("BEARISH")

    if bull_count == 3:   alignment = "STRONG_BULL"
    elif bull_count == 2: alignment = "BULL"
    elif bear_count == 3: alignment = "STRONG_BEAR"
    elif bear_count == 2: alignment = "BEAR"
    else:                 alignment = "MIXED"

    return {
        "short":     short_trend,
        "medium":    medium_trend,
        "long":      long_trend,
        "alignment": alignment,
        "bias":      "BUY" if bull_count >= 2 else "SELL" if bear_count >= 2 else "WAIT"
    }

# ─── VOLUME ANALYSIS ─────────────────────────────────────────────────────────

def analyze_volume(df):
    """Detect volume patterns — accumulation, distribution, climax."""
    vol   = df["Volume"].values
    close = df["Close"].values

    avg20  = float(np.mean(vol[-20:]))
    latest = float(vol[-1])
    vol_ratio = latest / avg20 if avg20 > 0 else 1.0

    price_up = float(close[-1]) > float(close[-2])
    high_vol = vol_ratio > 1.5

    signal = "NEUTRAL"
    desc   = "Normal volume"

    if high_vol and price_up:
        signal = "ACCUMULATION"
        desc   = f"📊 High volume buying ({vol_ratio:.1f}x avg) — Accumulation"
    elif high_vol and not price_up:
        signal = "DISTRIBUTION"
        desc   = f"📊 High volume selling ({vol_ratio:.1f}x avg) — Distribution"
    elif vol_ratio > 3.0:
        signal = "CLIMAX"
        desc   = f"🔥 Volume climax ({vol_ratio:.1f}x avg) — possible reversal"

    return {
        "signal":    signal,
        "vol_ratio": round(vol_ratio, 2),
        "avg20":     round(avg20, 0),
        "latest":    round(latest, 0),
        "desc":      desc
    }


# ─── VOLUME SPREAD IMBALANCE SHIFT ANALYSIS (VSISA) ─────────────────────────
# Based on SKILLS.docx — VSISA rules (Urdu + English)
# Core rule: Big volume = ambiguous (50/50). REACTION candle confirms direction.
# Strength on downbars. Weakness on upbars.

def analyze_vsisa(df):
    if len(df) < 10:
        return {"direction": "WAIT", "score": 0, "structure": None, "reasons": []}

    c = df["Close"].values
    o = df["Open"].values
    h = df["High"].values
    l = df["Low"].values
    v = df["Volume"].values

    avg_vol = float(np.mean(v[-20:]))
    reasons  = []
    score    = 0
    structure = None

    def spread(i):         return float(h[i] - l[i])
    def body(i):           return float(abs(c[i] - o[i]))
    def is_bull(i):        return c[i] > o[i]
    def is_bear(i):        return c[i] < o[i]
    def big_vol(i):        return v[i] > avg_vol * 1.5
    def low_vol(i):        return v[i] < avg_vol * 0.7
    def upper_wick(i):     return float(h[i] - max(c[i], o[i]))
    def lower_wick(i):     return float(min(c[i], o[i]) - l[i])
    def has_upper_wick(i): return upper_wick(i) > body(i) * 0.5
    def has_lower_wick(i): return lower_wick(i) > body(i) * 0.5
    def small_body(i):     return body(i) < spread(i) * 0.35 if spread(i) > 0 else False

    # ── 2-Bar Setup (Skills pg 5-9) ──────────────────────────────────────────
    # Normal vol move → sudden big vol opposite candle = aggressive entry
    # BEARISH: normal bull → big vol bear (no upper wick = clean aggressive selling)
    if is_bull(-2) and not big_vol(-2) and is_bear(-1) and big_vol(-1):
        if not has_upper_wick(-1):
            score -= 3
            structure = "2-Bar Bearish"
            reasons.append("📉 2-Bar Bearish: Normal bull → Big vol bear (no wick) = Aggressive SELLING — Enter now")
        else:
            # Upper wick = supply but wait for reaction confirmation
            score -= 1
            structure = "2-Bar Bearish (await reaction)"
            reasons.append("⚠️ 2-Bar Bearish: Upper wick on bear — wait for low vol reaction to confirm")

    # BULLISH: normal bear → big vol bull (no lower wick = clean aggressive buying)
    elif is_bear(-2) and not big_vol(-2) and is_bull(-1) and big_vol(-1):
        if not has_lower_wick(-1):
            score += 3
            structure = "2-Bar Bullish"
            reasons.append("📈 2-Bar Bullish: Normal bear → Big vol bull (no wick) = Aggressive BUYING — Enter now")
        else:
            score += 1
            structure = "2-Bar Bullish (await reaction)"
            reasons.append("⚠️ 2-Bar Bullish: Lower wick on bull — wait for low vol reaction to confirm")

    # ── 3-Bar Setup (Skills pg 4) ─────────────────────────────────────────────
    # 3 big vol bars → low vol reaction opposite = confirmed direction
    if len(df) >= 5:
        # BEARISH 3-bar: 3 big vol bulls → low vol bear reaction
        if all(big_vol(i) and is_bull(i) for i in [-4, -3, -2]) and is_bear(-1) and low_vol(-1):
            score -= 3
            structure = "3-Bar Bearish"
            reasons.append("📉 3-Bar Bearish: 3 big vol bulls → low vol bear = SELLING confirmed")

        # BULLISH 3-bar: 3 big vol bears → low vol bull reaction
        elif all(big_vol(i) and is_bear(i) for i in [-4, -3, -2]) and is_bull(-1) and low_vol(-1):
            score += 3
            structure = "3-Bar Bullish"
            reasons.append("📈 3-Bar Bullish: 3 big vol bears → low vol bull = BUYING confirmed")

    # ── Structure 1 & 9: Imbalance Shift (Skills pg 11) ──────────────────────
    # Big vol DOWN → low vol UP = sellers gone, buyers taking over (BUY)
    if big_vol(-2) and is_bear(-2) and is_bull(-1) and low_vol(-1):
        score += 3
        structure = structure or "Structure 1/9: Imbalance Shift Sell→Buy"
        reasons.append("🔄 Imbalance Shift: Big vol DOWN → Low vol UP = Buyers taking over (BUY)")

    # Big vol UP → low vol DOWN = buyers gone, sellers taking over (SELL)
    elif big_vol(-2) and is_bull(-2) and is_bear(-1) and low_vol(-1):
        score -= 3
        structure = structure or "Structure 1/9: Imbalance Shift Buy→Sell"
        reasons.append("🔄 Imbalance Shift: Big vol UP → Low vol DOWN = Sellers taking over (SELL)")

    # ── Structure 2: Buying at bottom — long lower wick (Skills pg 12) ────────
    # Big vol bear candle with long lower wick = buyers absorbed sellers
    if big_vol(-1) and is_bear(-1) and lower_wick(-1) > spread(-1) * 0.4:
        score += 2
        structure = structure or "Structure 2: Buying at Bottom"
        reasons.append("📈 Structure 2: Big vol bear + long lower wick = Buyers absorbed sellers")

    # ── Structure 3: Backholding (Skills pg 13) ───────────────────────────────
    # Big vol bear candle with small body = buyers blocked sellers (backholding)
    # Then low vol bullish reaction = confirmed buying
    if big_vol(-2) and is_bear(-2) and small_body(-2) and is_bull(-1) and low_vol(-1):
        score += 3
        structure = structure or "Structure 3: Backholding → BUY"
        reasons.append("🛡️ Structure 3: Backholding (big vol small bear) → low vol bull = BUY confirmed")
    elif big_vol(-1) and is_bear(-1) and small_body(-1):
        score += 1
        structure = structure or "Structure 3: Backholding (await reaction)"
        reasons.append("🛡️ Structure 3: Backholding detected — wait for low vol bullish reaction")

    # ── Structure 5: Low vol range after move = imbalance shift (Skills pg 14) ─
    # Market up on low vol → bearish reaction on low vol = shift to selling
    if all(v[i] < avg_vol * 0.65 for i in [-5, -4, -3, -2, -1]):
        if c[-5] < c[-1]:  # moved up on low vol
            score -= 2
            structure = structure or "Structure 5: Low vol up = Sell imbalance"
            reasons.append("⚠️ Structure 5: Market up on low vol = Selling imbalance building (SELL)")
        else:              # moved down on low vol
            score += 2
            structure = structure or "Structure 5: Low vol down = Buy imbalance"
            reasons.append("⚠️ Structure 5: Market down on low vol = Buying imbalance building (BUY)")

    # ── Structure 7: High vol resistance break = supply hit (Skills pg 16) ────
    # Resistance break on HIGH vol + upper wick = supply hit, expect reversal
    if big_vol(-1) and is_bull(-1) and has_upper_wick(-1):
        score -= 2
        structure = structure or "Structure 7: Supply at Resistance"
        reasons.append("🔴 Structure 7: High vol bull + upper wick = Supply hit at resistance (SELL)")

    # ── Structure 8: Fresh supply at new high (Skills pg 17) ─────────────────
    # New high on big vol → low vol bearish reaction = fresh supply, sell entry
    if len(df) >= 20:
        new_high = h[-2] > max(h[-22:-2])
        if new_high and big_vol(-2) and is_bear(-1) and low_vol(-1):
            score -= 3
            structure = "Structure 8: Fresh Supply at New High"
            reasons.append("🔴 Structure 8: New high + big vol → low vol bear = Fresh supply (SELL)")

    # ── Aggressive selling confirmation (Skills pg 9) ─────────────────────────
    # Bullish candle big vol + next bar big vol engulfs it = aggressive selling
    if big_vol(-2) and is_bull(-2) and big_vol(-1) and is_bear(-1):
        if c[-1] < o[-2]:  # engulfed
            score -= 3
            structure = structure or "Aggressive Selling: Engulf"
            reasons.append("📉 Aggressive Selling: Big vol bull engulfed by big vol bear = SELL now")
        else:
            score -= 1
            reasons.append("📉 Big vol up → Big vol down = Supply pressure building")

    # ── Aggressive buying confirmation ────────────────────────────────────────
    if big_vol(-2) and is_bear(-2) and big_vol(-1) and is_bull(-1):
        if c[-1] > o[-2]:  # engulfed
            score += 3
            structure = structure or "Aggressive Buying: Engulf"
            reasons.append("📈 Aggressive Buying: Big vol bear engulfed by big vol bull = BUY now")
        else:
            score += 1
            reasons.append("📈 Big vol down → Big vol up = Demand pressure building")

    direction = "BUY" if score >= 2 else "SELL" if score <= -2 else "WAIT"

    return {
        "direction": direction,
        "score":     score,
        "structure": structure,
        "reasons":   reasons
    }

    """Detect volume patterns — accumulation, distribution, climax."""
    vol   = df["Volume"].values
    close = df["Close"].values

    avg20  = float(np.mean(vol[-20:]))
    avg5   = float(np.mean(vol[-5:]))
    latest = float(vol[-1])

    vol_ratio = latest / avg20 if avg20 > 0 else 1.0

    # Price direction on high volume
    price_up   = float(close[-1]) > float(close[-2])
    high_vol   = vol_ratio > 1.5

    signal = "NEUTRAL"
    desc   = "Normal volume"

    if high_vol and price_up:
        signal = "ACCUMULATION"
        desc   = f"📊 High volume buying ({vol_ratio:.1f}x avg) — Accumulation"
    elif high_vol and not price_up:
        signal = "DISTRIBUTION"
        desc   = f"📊 High volume selling ({vol_ratio:.1f}x avg) — Distribution"
    elif vol_ratio > 3.0:
        signal = "CLIMAX"
        desc   = f"🔥 Volume climax ({vol_ratio:.1f}x avg) — possible reversal"

    return {
        "signal":    signal,
        "vol_ratio": round(vol_ratio, 2),
        "avg20":     round(avg20, 0),
        "latest":    round(latest, 0),
        "desc":      desc
    }

# ─── FULL PATTERN ANALYSIS ────────────────────────────────────────────────────

def full_pattern_analysis(df, asset, pattern_model=None, pattern_scaler=None):
    """
    Run all pattern analysis and return a combined result.
    This is called alongside the main ML signal.
    """
    sr_levels, sr_context = get_sr_context(df, asset)
    breakout    = detect_breakout(df, sr_levels)
    patterns    = detect_chart_patterns(df)
    trend       = analyze_trend(df)
    volume      = analyze_volume(df)
    vsisa       = analyze_vsisa(df)
    pat_pred, pat_conf = get_pattern_signal(pattern_model, pattern_scaler, df)

    # Score: combine all signals into a direction vote
    score = 0
    reasons = []

    # Trend alignment
    if trend["alignment"] in ("STRONG_BULL", "BULL"):
        score += 2
        reasons.append(f"📈 Trend: {trend['alignment']} ({trend['short']}/{trend['medium']}/{trend['long']})")
    elif trend["alignment"] in ("STRONG_BEAR", "BEAR"):
        score -= 2
        reasons.append(f"📉 Trend: {trend['alignment']} ({trend['short']}/{trend['medium']}/{trend['long']})")

    # Breakout
    if breakout and breakout["confirmed"]:
        if breakout["direction"] == "BUY":  score += 3
        else:                               score -= 3
        reasons.append(breakout["message"])

    # S/R context
    if sr_context["near_support"]:
        score += 1
        reasons.append(f"🟢 Near support ${sr_context['level_price']} ({sr_context['level_strength']})")
    if sr_context["near_resistance"]:
        score -= 1
        reasons.append(f"🔴 Near resistance ${sr_context['level_price']} ({sr_context['level_strength']})")

    # Chart patterns
    for p in patterns[:3]:
        if p["direction"] == "BUY":   score += 1
        elif p["direction"] == "SELL": score -= 1
        reasons.append(p["desc"])

    # Volume
    if volume["signal"] == "ACCUMULATION": score += 1; reasons.append(volume["desc"])
    elif volume["signal"] == "DISTRIBUTION": score -= 1; reasons.append(volume["desc"])
    elif volume["signal"] == "CLIMAX": reasons.append(volume["desc"])

    # ── VSISA (Volume Spread Imbalance Shift Analysis) ──
    score += vsisa["score"]
    reasons.extend(vsisa["reasons"][:3])

    # Pattern model (learned from missed trades)
    if pat_pred == 1:  score += 2; reasons.append(f"🤖 Pattern ML: BUY ({pat_conf}%)")
    elif pat_pred == -1: score -= 2; reasons.append(f"🤖 Pattern ML: SELL ({pat_conf}%)")

    # Final direction
    if score >= 3:    direction = "BUY"
    elif score <= -3: direction = "SELL"
    else:             direction = "WAIT"

    return {
        "direction":       direction,
        "score":           score,
        "reasons":         reasons,
        "trend":           trend,
        "breakout":        breakout,
        "sr_levels":       sr_levels,
        "sr_context":      sr_context,
        "chart_patterns":  patterns,
        "volume":          volume,
        "vsisa":           vsisa,
        "pattern_ml_pred": pat_pred,
        "pattern_ml_conf": pat_conf,
    }
