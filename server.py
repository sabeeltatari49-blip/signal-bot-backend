from flask import Flask, jsonify, request
from flask_cors import CORS
from signal_engine import (initialize, run_signal, run_all_signals,
                            get_live_price, get_all_prices,
                            get_stats, load_history, load_all_history,
                            get_demo_summary, reset_demo, get_trade_instructions,
                            ASSETS)
from pattern_engine import (load_sr_levels, detect_chart_patterns,
                             analyze_trend, analyze_volume,
                             extract_missed_trades, train_pattern_model,
                             add_pattern_features)
from outcome_tracker import (start_outcome_tracker, get_signal_performance,
                              check_all_open_signals)
import schedule
import time
import threading

app = Flask(__name__)
CORS(app)

latest_signals = {asset: {"direction": "WAIT", "reason": ["Initializing..."], "asset": asset} for asset in ASSETS}

def job():
    results = run_all_signals()
    for asset, signal in results.items():
        latest_signals[asset] = signal

schedule.every(1).hours.do(job)

def scheduler_thread():
    while True:
        schedule.run_pending()
        time.sleep(30)

# ─── ROUTES ──────────────────────────────────────────────────────────────────

@app.route("/assets")
def get_assets():       return jsonify(list(ASSETS.keys()))

@app.route("/signal/<asset>")
def get_signal(asset):  return jsonify(latest_signals.get(asset.upper(), {}))

@app.route("/signals")
def get_all_signals():  return jsonify(latest_signals)

@app.route("/price/<asset>")
def get_price(asset):   return jsonify({"asset": asset.upper(), "price": get_live_price(asset.upper())})

@app.route("/prices")
def get_prices():       return jsonify(get_all_prices())

@app.route("/history/<asset>")
def get_asset_history(asset): return jsonify(load_history(asset.upper()))

@app.route("/history")
def get_history():      return jsonify(load_all_history())

@app.route("/stats/<asset>")
def get_asset_stats(asset): return jsonify(get_stats(asset.upper()))

@app.route("/stats")
def get_all_stats():    return jsonify(get_stats())

@app.route("/demo")
def get_demo():         return jsonify(get_demo_summary())

@app.route("/demo/reset", methods=["GET", "POST"])
def do_reset_demo():    return jsonify(reset_demo())

@app.route("/instructions/<asset>")
def get_instructions(asset): return jsonify({"instructions": get_trade_instructions(asset.upper())})

@app.route("/run/<asset>")
def force_run(asset):
    asset  = asset.upper()
    result = run_signal(asset)
    latest_signals[asset] = result
    return jsonify(result)

@app.route("/run")
def force_run_all():
    results = run_all_signals()
    latest_signals.update(results)
    return jsonify(results)

# ─── PATTERN / S&R ROUTES ────────────────────────────────────────────────────

@app.route("/sr/<asset>")
def get_sr(asset):
    """Get Support & Resistance levels for an asset."""
    return jsonify(load_sr_levels(asset.upper()))

@app.route("/patterns/<asset>")
def get_patterns(asset):
    """Get detected chart patterns for an asset."""
    from signal_engine import _dfs, add_indicators, fetch_data
    asset = asset.upper()
    df = _dfs.get(asset)
    if df is None:
        return jsonify({"error": "Asset not initialized yet"}), 404
    patterns = detect_chart_patterns(df)
    trend    = analyze_trend(df)
    volume   = analyze_volume(df)
    return jsonify({
        "asset":          asset,
        "chart_patterns": patterns,
        "trend":          trend,
        "volume":         volume,
        "timestamp":      __import__('datetime').datetime.utcnow().isoformat()
    })

@app.route("/missed/<asset>")
def get_missed_trades(asset):
    """Get missed trade patterns learned from history."""
    import json, os
    path = f"missed_trades_{asset.upper()}.json"
    if os.path.exists(path):
        with open(path) as f:
            return jsonify(json.load(f))
    return jsonify({"asset": asset.upper(), "missed": [], "total": 0})

@app.route("/retrain/<asset>")
def retrain_pattern(asset):
    """Force retrain pattern model for an asset."""
    from signal_engine import _dfs, _pattern_models, _pattern_scalers
    asset = asset.upper()
    df = _dfs.get(asset)
    if df is None:
        return jsonify({"error": "Asset not initialized"}), 404
    missed = extract_missed_trades(df, asset)
    m, s   = train_pattern_model(df, asset)
    _pattern_models[asset]  = m
    _pattern_scalers[asset] = s
    return jsonify({"status": "ok", "asset": asset, "missed_patterns": len(missed)})

@app.route("/analysis/<asset>")
def get_full_analysis(asset):
    """Get full pattern + S/R + trend analysis for an asset."""
    return jsonify(latest_signals.get(asset.upper(), {}))

# ─── OUTCOME / PERFORMANCE ROUTES ────────────────────────────────────────────

@app.route("/performance")
def get_performance():
    """Full signal performance report — all assets, all signals, auto-tracked outcomes."""
    return jsonify(get_signal_performance())

@app.route("/performance/<asset>")
def get_asset_performance(asset):
    """Performance report for a single asset."""
    perf = get_signal_performance()
    return jsonify(perf.get(asset.upper(), {}))

@app.route("/outcomes/refresh")
def refresh_outcomes():
    """Force-check all open signals right now."""
    n = check_all_open_signals()
    return jsonify({"updated": n, "message": f"Checked and updated {n} signal outcomes"})

# ─── STARTUP (runs under both gunicorn and direct python) ────────────────────
def _startup():
    print("=" * 55)
    print("  XAUUSD / XAGUSD / BTCUSD / ETHUSD Signal Bot")
    print("  Demo Account: $1000")
    print("=" * 55)
    initialize()
    job()
    threading.Thread(target=scheduler_thread, daemon=True).start()
    start_outcome_tracker()
    print("\nBackend ready.")

_startup()

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
