"""
Outcome Tracker
───────────────
Automatically monitors every BUY/SELL signal after it fires and records
the real outcome (WIN / LOSS / BREAKEVEN) regardless of whether the user
actually took the trade.

For every open signal it checks:
  - Did price hit Take Profit?  → WIN
  - Did price hit Stop Loss?    → LOSS
  - Did price close near entry? → BREAKEVEN
  - Still running?              → OPEN

Results are written back into the signal history JSON files so the
History screen always shows accurate outcomes.
"""

import json
import os
import threading
import time
from datetime import datetime, timezone
import yfinance as yf

from signal_engine import (
    ASSETS, load_history, _history_path, get_live_price
)

# How often to check open signals (seconds)
CHECK_INTERVAL = 60

# Max candles to look forward before marking a signal as EXPIRED
MAX_HOURS_OPEN = 72   # 3 days

# ─── HELPERS ─────────────────────────────────────────────────────────────────

def _now_iso():
    return datetime.now(timezone.utc).isoformat()

def _hours_since(ts_str):
    try:
        ts = datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        delta = datetime.now(timezone.utc) - ts
        return delta.total_seconds() / 3600
    except Exception:
        return 0

def _save_history(asset, history):
    with open(_history_path(asset), "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2, ensure_ascii=False)

# ─── OUTCOME EVALUATION ──────────────────────────────────────────────────────

def evaluate_signal(signal, current_price):
    """
    Given a signal dict and the current live price, determine outcome.
    Returns: (result, pnl_pct, close_price, note)
    """
    direction = signal.get("direction")
    entry     = signal.get("entry")
    tp        = signal.get("tp")
    sl        = signal.get("sl")

    if not all([direction, entry, tp, sl]):
        return None, None, None, "Missing data"

    entry = float(entry)
    tp    = float(tp)
    sl    = float(sl)
    price = float(current_price)

    if direction == "BUY":
        if price >= tp:
            pnl_pct = round((tp - entry) / entry * 100, 3)
            return "WIN",  pnl_pct, tp,    f"✅ TP hit at ${tp}"
        if price <= sl:
            pnl_pct = round((sl - entry) / entry * 100, 3)
            return "LOSS", pnl_pct, sl,    f"❌ SL hit at ${sl}"
        # Floating
        pnl_pct = round((price - entry) / entry * 100, 3)
        return None, pnl_pct, price, "⏳ Still open"

    elif direction == "SELL":
        if price <= tp:
            pnl_pct = round((entry - tp) / entry * 100, 3)
            return "WIN",  pnl_pct, tp,    f"✅ TP hit at ${tp}"
        if price >= sl:
            pnl_pct = round((entry - sl) / entry * 100, 3)
            return "LOSS", pnl_pct, sl,    f"❌ SL hit at ${sl}"
        pnl_pct = round((entry - price) / entry * 100, 3)
        return None, pnl_pct, price, "⏳ Still open"

    return None, None, None, "Unknown direction"


def evaluate_expired(signal):
    """
    Signal has been open too long — evaluate based on current price vs entry.
    """
    entry     = float(signal.get("entry", 0))
    direction = signal.get("direction")
    price     = get_live_price(signal.get("asset", "XAUUSD")) or entry

    if direction == "BUY":
        pnl_pct = round((price - entry) / entry * 100, 3)
    else:
        pnl_pct = round((entry - price) / entry * 100, 3)

    result = "WIN" if pnl_pct > 0 else "LOSS" if pnl_pct < 0 else "BREAKEVEN"
    return result, pnl_pct, price, f"⏰ Expired after {MAX_HOURS_OPEN}h — closed at ${price}"

# ─── MAIN TRACKER LOOP ───────────────────────────────────────────────────────

def check_all_open_signals():
    """
    Scan all signal history files, find open signals, check outcomes.
    Updates the JSON files in place.
    """
    updated_count = 0

    for asset in ASSETS:
        history = load_history(asset)
        signals = history.get("signals", [])
        changed = False

        for sig in signals:
            # Skip already resolved
            if sig.get("result") in ("WIN", "LOSS", "BREAKEVEN", "EXPIRED"):
                continue
            # Skip WAIT signals
            if sig.get("direction") == "WAIT":
                continue

            ts = sig.get("timestamp", "")
            hours_open = _hours_since(ts)

            # Expired — too old
            if hours_open > MAX_HOURS_OPEN:
                result, pnl_pct, close_price, note = evaluate_expired(sig)
                sig["result"]      = result
                sig["pnl_pct"]     = pnl_pct
                sig["close_price"] = close_price
                sig["close_time"]  = _now_iso()
                sig["outcome_note"]= note
                sig["hours_open"]  = round(hours_open, 1)
                changed = True
                updated_count += 1
                print(f"[TRACKER] {asset} signal EXPIRED → {result} ({pnl_pct:+.3f}%)")
                continue

            # Get live price
            price = get_live_price(asset)
            if price is None:
                continue

            result, pnl_pct, close_price, note = evaluate_signal(sig, price)

            # Update floating P&L even if still open
            sig["floating_pnl_pct"] = pnl_pct
            sig["current_price"]    = price

            if result is not None:
                sig["result"]      = result
                sig["pnl_pct"]     = pnl_pct
                sig["close_price"] = close_price
                sig["close_time"]  = _now_iso()
                sig["outcome_note"]= note
                sig["hours_open"]  = round(hours_open, 1)
                changed = True
                updated_count += 1
                print(f"[TRACKER] {asset} → {result} | {pnl_pct:+.3f}% | {note}")

        if changed:
            _save_history(asset, history)

    return updated_count


def get_signal_performance():
    """
    Aggregate performance stats across all assets including
    signals you never traded — pure signal accuracy report.
    """
    all_stats = {}

    for asset in list(ASSETS.keys()) + ["ALL"]:
        if asset == "ALL":
            signals = []
            for a in ASSETS:
                signals += load_history(a).get("signals", [])
        else:
            signals = load_history(asset).get("signals", [])

        # All non-WAIT signals
        fired    = [s for s in signals if s.get("direction") != "WAIT"]
        resolved = [s for s in fired   if s.get("result") in ("WIN", "LOSS", "BREAKEVEN")]
        open_s   = [s for s in fired   if not s.get("result")]

        wins      = [s for s in resolved if s["result"] == "WIN"]
        losses    = [s for s in resolved if s["result"] == "LOSS"]
        breakeven = [s for s in resolved if s["result"] == "BREAKEVEN"]

        total_pnl = sum(s.get("pnl_pct", 0) for s in resolved)
        avg_win   = sum(s.get("pnl_pct", 0) for s in wins)   / len(wins)   if wins   else 0
        avg_loss  = sum(s.get("pnl_pct", 0) for s in losses) / len(losses) if losses else 0
        win_rate  = round(len(wins) / len(resolved) * 100, 1) if resolved else 0

        # Best and worst signals
        best  = max(resolved, key=lambda s: s.get("pnl_pct", 0), default=None)
        worst = min(resolved, key=lambda s: s.get("pnl_pct", 0), default=None)

        # Streak
        streak = 0
        streak_type = None
        for s in reversed(resolved):
            r = s["result"]
            if streak_type is None:
                streak_type = r
                streak = 1
            elif r == streak_type:
                streak += 1
            else:
                break

        all_stats[asset] = {
            "total_fired":    len(fired),
            "resolved":       len(resolved),
            "open":           len(open_s),
            "wins":           len(wins),
            "losses":         len(losses),
            "breakeven":      len(breakeven),
            "win_rate":       win_rate,
            "total_pnl_pct":  round(total_pnl, 3),
            "avg_win_pct":    round(avg_win,   3),
            "avg_loss_pct":   round(avg_loss,  3),
            "current_streak": streak,
            "streak_type":    streak_type,
            "best_signal":    {
                "asset":     best["asset"]     if best else None,
                "direction": best["direction"] if best else None,
                "pnl_pct":   best.get("pnl_pct") if best else None,
                "timestamp": best.get("timestamp","")[:16] if best else None,
            },
            "worst_signal": {
                "asset":     worst["asset"]     if worst else None,
                "direction": worst["direction"] if worst else None,
                "pnl_pct":   worst.get("pnl_pct") if worst else None,
                "timestamp": worst.get("timestamp","")[:16] if worst else None,
            },
            "recent": [
                {
                    "asset":     s.get("asset"),
                    "direction": s.get("direction"),
                    "entry":     s.get("entry"),
                    "tp":        s.get("tp"),
                    "sl":        s.get("sl"),
                    "result":    s.get("result"),
                    "pnl_pct":   s.get("pnl_pct"),
                    "floating":  s.get("floating_pnl_pct"),
                    "timestamp": s.get("timestamp","")[:16],
                    "close_time":s.get("close_time","")[:16] if s.get("close_time") else None,
                    "hours_open":s.get("hours_open"),
                    "outcome_note": s.get("outcome_note"),
                    "ml_confidence": s.get("ml_confidence"),
                    "chart_patterns": s.get("chart_patterns", []),
                }
                for s in reversed(fired[-50:])
            ]
        }

    return all_stats


# ─── BACKGROUND THREAD ───────────────────────────────────────────────────────

def start_outcome_tracker():
    """Start the outcome tracker as a background daemon thread."""
    def _loop():
        print("[TRACKER] Outcome tracker started — checking every 60s")
        while True:
            try:
                n = check_all_open_signals()
                if n > 0:
                    print(f"[TRACKER] Updated {n} signal outcomes")
            except Exception as e:
                print(f"[TRACKER] Error: {e}")
            time.sleep(CHECK_INTERVAL)

    t = threading.Thread(target=_loop, daemon=True)
    t.start()
    return t
