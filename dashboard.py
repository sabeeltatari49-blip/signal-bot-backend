import tkinter as tk
from tkinter import ttk
import requests
import threading
import time
from datetime import datetime

BASE_URL = "http://127.0.0.1:5000"

BG    = "#0A0A0A"
BG2   = "#111111"
BG3   = "#1A1A1A"
GOLD  = "#FFD700"
GREEN = "#00FF88"
RED   = "#FF4444"
ORANGE= "#FFA500"
GREY  = "#888888"
WHITE = "#FFFFFF"
BLUE  = "#4FC3F7"
PURPLE= "#CE93D8"

ASSET_COLORS = {
    "XAUUSD": GOLD,
    "XAGUSD": "#C0C0C0",
    "BTCUSD": ORANGE,
    "ETHUSD": PURPLE,
}

ASSET_ICONS = {
    "XAUUSD": "🥇",
    "XAGUSD": "🥈",
    "BTCUSD": "₿",
    "ETHUSD": "⟠",
}

class Dashboard(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Multi-Asset Signal Dashboard")
        self.configure(bg=BG)
        self.geometry("1300x800")
        self.resizable(True, True)
        self._prev_prices = {}
        self._build_ui()
        self._start_refresh()

    def _build_ui(self):
        # Top bar
        top = tk.Frame(self, bg=BG2, pady=8)
        top.pack(fill="x")

        tk.Label(top, text="📊 MULTI-ASSET SIGNAL DASHBOARD",
                 font=("Consolas", 15, "bold"), bg=BG2, fg=GOLD).pack(side="left", padx=16)

        self.status_dot = tk.Label(top, text="⬤ CONNECTING",
                                   font=("Consolas", 10, "bold"), bg=BG2, fg=ORANGE)
        self.status_dot.pack(side="left", padx=10)

        # Price ticker on top right
        self.price_frame = tk.Frame(top, bg=BG2)
        self.price_frame.pack(side="right", padx=16)
        self.price_labels = {}
        for asset in ["XAUUSD", "XAGUSD", "BTCUSD", "ETHUSD"]:
            color = ASSET_COLORS[asset]
            icon  = ASSET_ICONS[asset]
            f = tk.Frame(self.price_frame, bg=BG2)
            f.pack(side="left", padx=10)
            tk.Label(f, text=f"{icon} {asset}", font=("Consolas", 8), bg=BG2, fg=GREY).pack()
            lbl = tk.Label(f, text="---", font=("Consolas", 11, "bold"), bg=BG2, fg=color)
            lbl.pack()
            self.price_labels[asset] = lbl

        # Notebook tabs
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TNotebook",           background=BG,  borderwidth=0)
        style.configure("TNotebook.Tab",       background=BG2, foreground=GREY,
                        font=("Consolas", 10, "bold"), padding=[14, 6])
        style.map("TNotebook.Tab",
                  background=[("selected", BG3)],
                  foreground=[("selected", GOLD)])

        self.notebook = ttk.Notebook(self)
        self.notebook.pack(fill="both", expand=True, padx=8, pady=(6, 0))

        self.asset_tabs = {}
        for asset in ["XAUUSD", "XAGUSD", "BTCUSD", "ETHUSD"]:
            icon  = ASSET_ICONS[asset]
            frame = tk.Frame(self.notebook, bg=BG)
            self.notebook.add(frame, text=f" {icon} {asset} ")
            self.asset_tabs[asset] = self._build_asset_tab(frame, asset)

        # Demo account tab
        demo_tab = tk.Frame(self.notebook, bg=BG)
        self.notebook.add(demo_tab, text=" 💰 DEMO ACCOUNT ")
        self._build_demo_tab(demo_tab)

        # Overview tab
        overview = tk.Frame(self.notebook, bg=BG)
        self.notebook.add(overview, text=" 📋 OVERVIEW ")
        self._build_overview_tab(overview)

        # Bottom bar
        self.bottom_var = tk.StringVar(value="Starting...")
        tk.Label(self, textvariable=self.bottom_var, font=("Consolas", 9),
                 bg=BG3, fg=GREY, anchor="w", pady=3).pack(fill="x", side="bottom", padx=8)

    # ─── ASSET TAB ───────────────────────────────────────────────────────────

    def _build_asset_tab(self, parent, asset):
        color = ASSET_COLORS[asset]
        widgets = {}

        body = tk.Frame(parent, bg=BG)
        body.pack(fill="both", expand=True, padx=8, pady=6)

        # Left
        left = tk.Frame(body, bg=BG)
        left.pack(side="left", fill="both", expand=True, padx=(0, 5))

        # Signal box
        sf = tk.LabelFrame(left, text=f" 📡 {asset} SIGNAL ",
                           font=("Consolas", 10, "bold"), bg=BG2, fg=color, bd=1, relief="solid")
        sf.pack(fill="x", pady=(0, 6))

        widgets["dir_var"] = tk.StringVar(value="⏳  WAITING")
        widgets["dir_lbl"] = tk.Label(sf, textvariable=widgets["dir_var"],
                                      font=("Consolas", 20, "bold"), bg=BG2, fg=ORANGE)
        widgets["dir_lbl"].pack(pady=(8, 4))

        g = tk.Frame(sf, bg=BG2)
        g.pack(fill="x", padx=14, pady=(0, 8))
        for i, (lbl, key, clr) in enumerate([
            ("Entry",       "entry_var", WHITE),
            ("Take Profit", "tp_var",    GREEN),
            ("Stop Loss",   "sl_var",    RED),
            ("Risk/Reward", "rr_var",    color),
            ("Confidence",  "conf_var",  color),
        ]):
            widgets[key] = tk.StringVar(value="-")
            tk.Label(g, text=lbl, font=("Consolas", 10), bg=BG2, fg=GREY, anchor="w").grid(row=i, column=0, sticky="w", padx=(0,16), pady=1)
            tk.Label(g, textvariable=widgets[key], font=("Consolas", 10, "bold"), bg=BG2, fg=clr, anchor="e").grid(row=i, column=1, sticky="e")
            g.columnconfigure(1, weight=1)

        widgets["reason_var"] = tk.StringVar(value="")
        tk.Label(sf, textvariable=widgets["reason_var"], font=("Consolas", 8),
                 bg=BG2, fg=GREY, wraplength=480, justify="left").pack(padx=14, pady=(0, 8))

        # Indicators
        ind_f = tk.LabelFrame(left, text=" 📊 INDICATOR VOTES ",
                              font=("Consolas", 10, "bold"), bg=BG2, fg=color, bd=1, relief="solid")
        ind_f.pack(fill="both", expand=True)

        widgets["ind_labels"] = {}
        indicators = [
            ("RSI",        "Relative Strength Index"),
            ("MACD",       "MACD Histogram"),
            ("EMA Trend",  "EMA 20 / 50 / 200"),
            ("Bollinger",  "Bollinger Band Position"),
            ("Stochastic", "Stochastic K/D"),
            ("ADX",        "Trend Strength"),
            ("Momentum",   "Price Momentum / ROC"),
        ]
        hdr = tk.Frame(ind_f, bg=BG3)
        hdr.pack(fill="x", padx=6, pady=(4,2))
        tk.Label(hdr, text="Indicator",   font=("Consolas", 9, "bold"), bg=BG3, fg=GREY, width=14, anchor="w").pack(side="left", padx=4)
        tk.Label(hdr, text="Description", font=("Consolas", 9, "bold"), bg=BG3, fg=GREY, anchor="w").pack(side="left", padx=4, fill="x", expand=True)
        tk.Label(hdr, text="Vote",        font=("Consolas", 9, "bold"), bg=BG3, fg=GREY, width=10).pack(side="right", padx=4)

        for key, desc in indicators:
            row = tk.Frame(ind_f, bg=BG2)
            row.pack(fill="x", padx=6, pady=1)
            tk.Label(row, text=key,  font=("Consolas", 9, "bold"), bg=BG2, fg=WHITE, width=14, anchor="w").pack(side="left", padx=4)
            tk.Label(row, text=desc, font=("Consolas", 9),         bg=BG2, fg=GREY,  anchor="w").pack(side="left", padx=4, fill="x", expand=True)
            lbl = tk.Label(row, text="...", font=("Consolas", 9, "bold"), bg=BG2, fg=GREY, width=10)
            lbl.pack(side="right", padx=4)
            widgets["ind_labels"][key] = lbl

        pf = tk.Frame(ind_f, bg=BG2)
        pf.pack(fill="x", padx=6, pady=6)
        tk.Label(pf, text="BUY",  font=("Consolas", 9, "bold"), bg=BG2, fg=GREEN).pack(side="left")
        widgets["buy_bar"]  = ttk.Progressbar(pf, length=100, maximum=7)
        widgets["buy_bar"].pack(side="left", padx=4)
        tk.Label(pf, text="SELL", font=("Consolas", 9, "bold"), bg=BG2, fg=RED).pack(side="left", padx=(8,0))
        widgets["sell_bar"] = ttk.Progressbar(pf, length=100, maximum=7)
        widgets["sell_bar"].pack(side="left", padx=4)
        widgets["votes_lbl"] = tk.Label(pf, text="", font=("Consolas", 9), bg=BG2, fg=GREY)
        widgets["votes_lbl"].pack(side="left", padx=8)

        # Right
        right = tk.Frame(body, bg=BG)
        right.pack(side="right", fill="both", expand=True, padx=(5, 0))

        # Stats
        stat_f = tk.LabelFrame(right, text=" 📈 PERFORMANCE ",
                               font=("Consolas", 10, "bold"), bg=BG2, fg=color, bd=1, relief="solid")
        stat_f.pack(fill="x", pady=(0, 6))
        sg = tk.Frame(stat_f, bg=BG2)
        sg.pack(fill="x", padx=14, pady=8)
        widgets["stat_vars"] = {}
        for i, (lbl, clr) in enumerate([
            ("Total Signals", WHITE), ("Open Trades", ORANGE),
            ("Wins", GREEN),          ("Losses", RED),
            ("Win Rate", color),      ("Total P&L", GREEN),
        ]):
            var = tk.StringVar(value="-")
            widgets["stat_vars"][lbl] = var
            tk.Label(sg, text=lbl, font=("Consolas", 10), bg=BG2, fg=GREY, anchor="w").grid(row=i//2, column=(i%2)*2,   sticky="w", padx=(0,10), pady=1)
            tk.Label(sg, textvariable=var, font=("Consolas", 10, "bold"), bg=BG2, fg=clr, anchor="w").grid(row=i//2, column=(i%2)*2+1, sticky="w")

        # Activity log
        log_f = tk.LabelFrame(right, text=" 🤖 AI ACTIVITY LOG ",
                              font=("Consolas", 10, "bold"), bg=BG2, fg=color, bd=1, relief="solid")
        log_f.pack(fill="x", pady=(0, 6))
        widgets["log"] = tk.Text(log_f, height=6, bg=BG3, fg=GREEN,
                                 font=("Consolas", 9), state="disabled", relief="flat", wrap="word")
        widgets["log"].pack(fill="x", padx=6, pady=6)
        widgets["log"].tag_config("buy",  foreground=GREEN)
        widgets["log"].tag_config("sell", foreground=RED)
        widgets["log"].tag_config("wait", foreground=ORANGE)
        widgets["log"].tag_config("info", foreground=GREY)
        widgets["log"].tag_config("price",foreground=WHITE)

        # History
        hist_f = tk.LabelFrame(right, text=" 🕐 SIGNAL HISTORY ",
                               font=("Consolas", 10, "bold"), bg=BG2, fg=color, bd=1, relief="solid")
        hist_f.pack(fill="both", expand=True)
        cols = ("Time", "Dir", "Entry", "TP", "SL", "Conf", "Result", "P&L")
        tree = ttk.Treeview(hist_f, columns=cols, show="headings", height=6)
        style = ttk.Style()
        style.configure("Treeview", background=BG3, foreground=WHITE,
                        fieldbackground=BG3, font=("Consolas", 9), rowheight=20)
        style.configure("Treeview.Heading", background=BG2, foreground=GOLD,
                        font=("Consolas", 9, "bold"))
        style.map("Treeview", background=[("selected", BG3)])
        for col, w in zip(cols, [120, 50, 75, 75, 75, 50, 55, 60]):
            tree.heading(col, text=col)
            tree.column(col, width=w, anchor="center")
        tree.tag_configure("WIN",  foreground=GREEN)
        tree.tag_configure("LOSS", foreground=RED)
        tree.tag_configure("OPEN", foreground=ORANGE)
        sb = ttk.Scrollbar(hist_f, orient="vertical", command=tree.yview)
        tree.configure(yscrollcommand=sb.set)
        tree.pack(side="left", fill="both", expand=True, padx=(6,0), pady=6)
        sb.pack(side="right", fill="y", pady=6, padx=(0,6))
        widgets["tree"] = tree

        return widgets

    # ─── OVERVIEW TAB ────────────────────────────────────────────────────────

    def _build_demo_tab(self, parent):
        self.demo_widgets = {}

        # Balance cards
        top = tk.Frame(parent, bg=BG)
        top.pack(fill="x", padx=8, pady=8)

        cards = [
            ("💰 Balance",    "balance_var",   GOLD),
            ("📊 Equity",     "equity_var",    BLUE),
            ("📈 Total P&L",  "profit_var",    GREEN),
            ("🏆 Win Rate",   "winrate_var",   GOLD),
            ("✅ Wins",       "wins_var",      GREEN),
            ("❌ Losses",     "losses_var",    RED),
        ]
        for label, key, color in cards:
            f = tk.Frame(top, bg=BG2, padx=12, pady=10, relief="solid", bd=1)
            f.pack(side="left", fill="both", expand=True, padx=4)
            tk.Label(f, text=label, font=("Consolas", 9), bg=BG2, fg=GREY).pack()
            var = tk.StringVar(value="-")
            tk.Label(f, textvariable=var, font=("Consolas", 14, "bold"), bg=BG2, fg=color).pack()
            self.demo_widgets[key] = var

        # Reset button
        btn_frame = tk.Frame(parent, bg=BG)
        btn_frame.pack(fill="x", padx=8)
        tk.Button(btn_frame, text="🔄 RESET DEMO ACCOUNT ($1000)",
                  font=("Consolas", 10, "bold"), bg=BG3, fg=GOLD,
                  relief="flat", cursor="hand2",
                  command=self._reset_demo).pack(side="right", padx=4, pady=4)

        body = tk.Frame(parent, bg=BG)
        body.pack(fill="both", expand=True, padx=8, pady=4)

        # Open trades
        left = tk.Frame(body, bg=BG)
        left.pack(side="left", fill="both", expand=True, padx=(0,4))

        open_f = tk.LabelFrame(left, text=" 📂 OPEN TRADES ",
                               font=("Consolas", 10, "bold"), bg=BG2, fg=GOLD, bd=1, relief="solid")
        open_f.pack(fill="both", expand=True)
        cols = ("Asset", "Dir", "Entry", "SL", "TP", "Lot", "Breakeven", "Trailing")
        self.open_tree = ttk.Treeview(open_f, columns=cols, show="headings", height=6)
        for col, w in zip(cols, [70, 50, 80, 80, 80, 50, 80, 70]):
            self.open_tree.heading(col, text=col)
            self.open_tree.column(col, width=w, anchor="center")
        self.open_tree.tag_configure("BUY",  foreground=GREEN)
        self.open_tree.tag_configure("SELL", foreground=RED)
        self.open_tree.pack(fill="both", expand=True, padx=6, pady=6)

        # Instructions panel
        inst_f = tk.LabelFrame(left, text=" 📋 TRADE INSTRUCTIONS (What to do now) ",
                               font=("Consolas", 10, "bold"), bg=BG2, fg=GOLD, bd=1, relief="solid")
        inst_f.pack(fill="x", pady=(6,0))
        self.inst_text = tk.Text(inst_f, height=8, bg=BG3, fg=GOLD,
                                 font=("Consolas", 10), state="disabled", relief="flat", wrap="word")
        self.inst_text.pack(fill="x", padx=6, pady=6)
        self.inst_text.tag_config("buy",  foreground=GREEN)
        self.inst_text.tag_config("sell", foreground=RED)
        self.inst_text.tag_config("lock", foreground=ORANGE)
        self.inst_text.tag_config("info", foreground=GREY)

        # Closed trades
        right = tk.Frame(body, bg=BG)
        right.pack(side="right", fill="both", expand=True, padx=(4,0))

        closed_f = tk.LabelFrame(right, text=" ✅ CLOSED TRADES ",
                                 font=("Consolas", 10, "bold"), bg=BG2, fg=GOLD, bd=1, relief="solid")
        closed_f.pack(fill="both", expand=True)
        cols2 = ("Asset", "Dir", "Entry", "Close", "Lot", "Result", "P&L")
        self.closed_tree = ttk.Treeview(closed_f, columns=cols2, show="headings", height=14)
        for col, w in zip(cols2, [70, 50, 80, 80, 50, 60, 70]):
            self.closed_tree.heading(col, text=col)
            self.closed_tree.column(col, width=w, anchor="center")
        self.closed_tree.tag_configure("WIN",  foreground=GREEN)
        self.closed_tree.tag_configure("LOSS", foreground=RED)
        sb2 = ttk.Scrollbar(closed_f, orient="vertical", command=self.closed_tree.yview)
        self.closed_tree.configure(yscrollcommand=sb2.set)
        self.closed_tree.pack(side="left", fill="both", expand=True, padx=(6,0), pady=6)
        sb2.pack(side="right", fill="y", pady=6, padx=(0,6))

    def _reset_demo(self):
        try:
            requests.get(f"{BASE_URL}/demo/reset", timeout=5)
            self._main_log("💰 Demo account reset to $1000", "gold")
        except: pass

    def _build_overview_tab(self, parent):
        self.overview_widgets = {}

        top = tk.Frame(parent, bg=BG)
        top.pack(fill="x", padx=8, pady=6)

        for asset in ["XAUUSD", "XAGUSD", "BTCUSD", "ETHUSD"]:
            color = ASSET_COLORS[asset]
            icon  = ASSET_ICONS[asset]
            f = tk.Frame(top, bg=BG2, padx=14, pady=10, relief="solid", bd=1)
            f.pack(side="left", fill="both", expand=True, padx=5)

            tk.Label(f, text=f"{icon} {asset}", font=("Consolas", 12, "bold"),
                     bg=BG2, fg=color).pack()

            price_var = tk.StringVar(value="---")
            tk.Label(f, textvariable=price_var, font=("Consolas", 14, "bold"),
                     bg=BG2, fg=WHITE).pack(pady=2)

            dir_var = tk.StringVar(value="⏳ WAIT")
            dir_lbl = tk.Label(f, textvariable=dir_var, font=("Consolas", 13, "bold"),
                               bg=BG2, fg=ORANGE)
            dir_lbl.pack()

            conf_var = tk.StringVar(value="Conf: -")
            tk.Label(f, textvariable=conf_var, font=("Consolas", 9),
                     bg=BG2, fg=GREY).pack()

            self.overview_widgets[asset] = {
                "price_var": price_var,
                "dir_var":   dir_var,
                "dir_lbl":   dir_lbl,
                "conf_var":  conf_var,
            }

        # Combined log
        log_f = tk.LabelFrame(parent, text=" 🤖 ALL ASSETS - LIVE ACTIVITY ",
                              font=("Consolas", 10, "bold"), bg=BG2, fg=GOLD, bd=1, relief="solid")
        log_f.pack(fill="both", expand=True, padx=8, pady=6)
        self.main_log = tk.Text(log_f, bg=BG3, fg=GREEN, font=("Consolas", 10),
                                state="disabled", relief="flat", wrap="word")
        self.main_log.pack(fill="both", expand=True, padx=6, pady=6)
        self.main_log.tag_config("buy",   foreground=GREEN)
        self.main_log.tag_config("sell",  foreground=RED)
        self.main_log.tag_config("wait",  foreground=ORANGE)
        self.main_log.tag_config("info",  foreground=GREY)
        self.main_log.tag_config("gold",  foreground=GOLD)
        self.main_log.tag_config("price", foreground=WHITE)
        self.main_log.tag_config("xag",   foreground="#C0C0C0")
        self.main_log.tag_config("btc",   foreground=ORANGE)
        self.main_log.tag_config("eth",   foreground=PURPLE)

    # ─── LOGGING ─────────────────────────────────────────────────────────────

    def _log(self, widget, msg, tag="info"):
        ts = datetime.now().strftime("%H:%M:%S")
        widget.config(state="normal")
        widget.insert("end", f"[{ts}] {msg}\n", tag)
        widget.see("end")
        lines = int(widget.index("end-1c").split(".")[0])
        if lines > 150:
            widget.delete("1.0", "2.0")
        widget.config(state="disabled")

    def _main_log(self, msg, tag="info"):
        self._log(self.main_log, msg, tag)

    # ─── REFRESH ─────────────────────────────────────────────────────────────

    def _start_refresh(self):
        self._main_log("Dashboard started. Connecting to backend...", "info")
        def loop():
            while True:
                self._fetch_all()
                time.sleep(10)
        threading.Thread(target=loop, daemon=True).start()

    def _fetch_all(self):
        try:
            prices  = requests.get(f"{BASE_URL}/prices",  timeout=8).json()
            signals = requests.get(f"{BASE_URL}/signals", timeout=8).json()
            demo    = requests.get(f"{BASE_URL}/demo",    timeout=5).json()
            for asset in ["XAUUSD", "XAGUSD", "BTCUSD", "ETHUSD"]:
                stats   = requests.get(f"{BASE_URL}/stats/{asset}",   timeout=5).json()
                history = requests.get(f"{BASE_URL}/history/{asset}", timeout=5).json()
                inst    = requests.get(f"{BASE_URL}/instructions/{asset}", timeout=5).json()
                self.after(0, lambda a=asset, s=signals.get(asset,{}), st=stats, h=history:
                           self._update_asset(a, s, st, h))
            self.after(0, lambda p=prices, s=signals: self._update_prices(p, s))
            self.after(0, lambda d=demo, s=signals: self._update_demo(d, s))
        except Exception as e:
            self.after(0, lambda: (
                self.status_dot.config(text="⬤ OFFLINE", fg=RED),
                self._main_log(f"Cannot connect: {e}", "sell")
            ))

    def _update_prices(self, prices, signals):
        now = datetime.now().strftime("%H:%M:%S")
        self.status_dot.config(text="⬤ LIVE", fg=GREEN)

        for asset, price in prices.items():
            if price is None: continue
            prev  = self._prev_prices.get(asset)
            color = WHITE
            arrow = ""
            if prev:
                if price > prev:   color = GREEN;  arrow = " ▲"
                elif price < prev: color = RED;    arrow = " ▼"
            self.price_labels[asset].config(text=f"${price:,.2f}{arrow}", fg=color)

            # Overview
            ow = self.overview_widgets.get(asset)
            if ow:
                ow["price_var"].set(f"${price:,.2f}{arrow}")

            if prev != price:
                asset_tag = {"XAUUSD":"gold","XAGUSD":"xag","BTCUSD":"btc","ETHUSD":"eth"}.get(asset,"info")
                self._main_log(f"{ASSET_ICONS.get(asset,'')} {asset}: ${price:,.2f}{arrow}", asset_tag)

            self._prev_prices[asset] = price

        # Overview signals
        for asset, signal in signals.items():
            ow = self.overview_widgets.get(asset)
            if not ow: continue
            direction = signal.get("direction", "WAIT")
            conf      = signal.get("ml_confidence", 0)
            if direction == "BUY":
                ow["dir_var"].set("📈 BUY")
                ow["dir_lbl"].config(fg=GREEN)
            elif direction == "SELL":
                ow["dir_var"].set("📉 SELL")
                ow["dir_lbl"].config(fg=RED)
            else:
                ow["dir_var"].set("⏳ WAIT")
                ow["dir_lbl"].config(fg=ORANGE)
            ow["conf_var"].set(f"Conf: {conf}%")

        self.bottom_var.set(f"✅ Updated: {now}  |  Refreshing every 10s  |  {BASE_URL}")

    def _update_demo(self, demo, signals):
        dw = self.demo_widgets
        balance = demo.get("balance", 0)
        profit  = demo.get("profit", 0)
        dw["balance_var"].set(f"${balance:,.2f}")
        dw["equity_var"].set(f"${demo.get('equity',0):,.2f}")
        dw["profit_var"].set(f"{'+'if profit>=0 else ''}${profit:,.2f}")
        dw["winrate_var"].set(f"{demo.get('win_rate',0)}%")
        dw["wins_var"].set(str(demo.get("wins", 0)))
        dw["losses_var"].set(str(demo.get("losses", 0)))

        # Open trades
        for row in self.open_tree.get_children():
            self.open_tree.delete(row)
        for t in demo.get("open_trade_list", []):
            self.open_tree.insert("", "end", values=(
                t["asset"], t["direction"],
                f"${t['entry']}", f"${t['sl']}", f"${t['tp']}",
                t["lot"],
                "✅" if t.get("breakeven") else "❌",
                "✅" if t.get("trailing")  else "❌",
            ), tags=(t["direction"],))

        # Closed trades
        for row in self.closed_tree.get_children():
            self.closed_tree.delete(row)
        for t in reversed(demo.get("closed_trades", [])):
            pnl = t.get("pnl", 0)
            self.closed_tree.insert("", "end", values=(
                t["asset"], t["direction"],
                f"${t['entry']}", f"${t.get('close_price','-')}",
                t["lot"], t["status"],
                f"{'+'if pnl>=0 else ''}${pnl}"
            ), tags=(t["status"],))

        # Instructions
        self.inst_text.config(state="normal")
        self.inst_text.delete("1.0", "end")
        has_inst = False
        for asset, signal in signals.items():
            insts = signal.get("instructions", [])
            if insts:
                has_inst = True
                self.inst_text.insert("end", f"\n── {asset} ──\n", "lock")
                for inst in insts:
                    tag = "buy" if "BUY" in inst else "sell" if "SELL" in inst else "lock" if "SL" in inst or "MOVE" in inst or "TRAIL" in inst else "info"
                    self.inst_text.insert("end", f"{inst}\n", tag)
        if not has_inst:
            self.inst_text.insert("end", "No active instructions. Waiting for signals...", "info")
        self.inst_text.config(state="disabled")

    def _update_asset(self, asset, signal, stats, history):
        w = self.asset_tabs[asset]
        log = w["log"]

        direction = signal.get("direction", "WAIT")
        conf      = signal.get("ml_confidence", 0)
        buy_v     = signal.get("buy_votes", 0)
        sell_v    = signal.get("sell_votes", 0)
        total     = signal.get("total_indicators", 7)
        reasons   = signal.get("reason", [])

        if direction == "BUY":
            w["dir_var"].set("📈  BUY SIGNAL")
            w["dir_lbl"].config(fg=GREEN)
            self._log(log, f"🚨 BUY! Entry:{signal.get('entry')} TP:{signal.get('tp')} SL:{signal.get('sl')} Conf:{conf}%", "buy")
            self._main_log(f"🚨 {asset} BUY! Entry:{signal.get('entry')} TP:{signal.get('tp')} SL:{signal.get('sl')} Conf:{conf}%", "buy")
        elif direction == "SELL":
            w["dir_var"].set("📉  SELL SIGNAL")
            w["dir_lbl"].config(fg=RED)
            self._log(log, f"🚨 SELL! Entry:{signal.get('entry')} TP:{signal.get('tp')} SL:{signal.get('sl')} Conf:{conf}%", "sell")
            self._main_log(f"🚨 {asset} SELL! Entry:{signal.get('entry')} TP:{signal.get('tp')} SL:{signal.get('sl')} Conf:{conf}%", "sell")
        else:
            w["dir_var"].set("⏳  WAITING FOR SIGNAL")
            w["dir_lbl"].config(fg=ORANGE)
            self._log(log, f"Analysing... BUY:{buy_v} SELL:{sell_v} ML:{conf}% — No signal yet", "wait")

        w["entry_var"].set(f"$ {signal.get('entry', '-')}")
        w["tp_var"].set(f"$ {signal.get('tp') or '-'}")
        w["sl_var"].set(f"$ {signal.get('sl') or '-'}")
        w["rr_var"].set(signal.get("rr") or "-")
        w["conf_var"].set(f"{conf}%")
        w["reason_var"].set("  |  ".join(reasons))

        w["buy_bar"]["value"]  = buy_v
        w["sell_bar"]["value"] = sell_v
        w["votes_lbl"].config(text=f"BUY:{buy_v}  SELL:{sell_v}  NEUTRAL:{total-buy_v-sell_v}")

        ind_votes = signal.get("indicator_votes", {})
        for key, lbl in w["ind_labels"].items():
            vote = ind_votes.get(key, "NEUTRAL")
            if vote == "BUY":    lbl.config(text="✅ BUY",     fg=GREEN)
            elif vote == "SELL": lbl.config(text="❌ SELL",    fg=RED)
            else:                lbl.config(text="⬜ NEUTRAL", fg=GREY)

        pnl = stats.get("total_pnl", 0)
        w["stat_vars"]["Total Signals"].set(str(stats.get("total", 0)))
        w["stat_vars"]["Open Trades"].set(str(stats.get("open_trades", 0)))
        w["stat_vars"]["Wins"].set(str(stats.get("wins", 0)))
        w["stat_vars"]["Losses"].set(str(stats.get("losses", 0)))
        w["stat_vars"]["Win Rate"].set(f"{stats.get('win_rate', 0)}%")
        w["stat_vars"]["Total P&L"].set(f"{'+'if pnl>=0 else ''}${pnl}")

        tree = w["tree"]
        for row in tree.get_children():
            tree.delete(row)
        for s in reversed(history.get("signals", [])):
            result = s.get("result") or "OPEN"
            pnl_s  = f"+${s['pnl']}" if s.get("pnl") and s["pnl"] > 0 else (f"${s['pnl']}" if s.get("pnl") else "-")
            tree.insert("", "end", values=(
                (s.get("timestamp") or "")[:16],
                s.get("direction", "-"),
                f"${s.get('entry','-')}",
                f"${s.get('tp','-')}",
                f"${s.get('sl','-')}",
                f"{s.get('ml_confidence','-')}%",
                result, pnl_s
            ), tags=(result,))

if __name__ == "__main__":
    app = Dashboard()
    app.mainloop()
