"""Main application window."""
import math
import os
import queue
import re
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

from . import config as C
from . import data as D
from . import graphs as G
from . import models as M


class App:
    def __init__(self, root):
        self.root = root
        self.working = False
        self.raw = self.data = self.split = None
        self.filename = None
        self.results = {}
        self.analyzer = None
        self._rebuilding = False
        root.title(C.APP_TITLE)
        root.geometry("1360x820")
        root.minsize(1100, 680)
        root.configure(bg=C.BG)
        self._style()
        self._vars()
        self._layout()
        self.refresh()
        self.set_status("Ready - click Load Dataset, or Run Full Pipeline for a one-click demo")

    # ------------------------------------------------------------------ setup
    def _style(self):
        s = ttk.Style()
        s.theme_use("clam")
        s.configure("Treeview", rowheight=27, font=(C.FONT, 10), background=C.CARD,
                    fieldbackground=C.CARD, borderwidth=0)
        s.configure("Treeview.Heading", font=(C.FONT, 10, "bold"), background=C.BORDER,
                    foreground=C.TEXT, relief="flat", padding=6)
        s.map("Treeview", background=[("selected", C.ACCENT)], foreground=[("selected", "white")])
        s.configure("TNotebook", background=C.BG, borderwidth=0)
        s.configure("TNotebook.Tab", font=(C.FONT, 10, "bold"), padding=(16, 8))
        s.map("TNotebook.Tab", background=[("selected", C.CARD)], foreground=[("selected", C.ACCENT)])
        s.configure("Accent.Horizontal.TProgressbar", background=C.ACCENT, troughcolor=C.BORDER)
        s.configure("Green.Horizontal.TProgressbar", background=C.GREEN, troughcolor=C.BORDER)
        s.configure("Red.Horizontal.TProgressbar", background=C.RED, troughcolor=C.BORDER)
        s.configure("Grey.Horizontal.TProgressbar", background=C.MUTED, troughcolor=C.BORDER)

    def _vars(self):
        self.var_rows = tk.IntVar(value=C.DEFAULT_ROWS)
        self.var_adj = tk.BooleanVar(value=True)
        self.var_test = tk.IntVar(value=20)
        self.var_seed = tk.IntVar(value=42)
        self.var_kernel = tk.StringVar(value="rbf")
        self.var_c = tk.DoubleVar(value=1.0)
        self.var_rf = tk.IntVar(value=100)
        self.var_gb = tk.IntVar(value=100)
        self.model_vars = {n: tk.BooleanVar(value=True) for n in M.MODEL_NAMES}
        self.var_filter = tk.StringVar()
        self.var_filter.trace_add("write", lambda *a: self.refresh_dataset())

    # ----------------------------------------------------------------- layout
    def _layout(self):
        r = self.root
        head = tk.Frame(r, bg=C.NAVY)
        head.pack(fill="x")
        tk.Label(head, text=C.APP_TITLE, bg=C.NAVY, fg="white",
                 font=(C.FONT, 18, "bold")).pack(anchor="w", padx=24, pady=(14, 0))
        tk.Label(head, text="Tweet sentiment analysis  \u2022  Regression models  \u2022  "
                            "Interactive graph gallery  \u2022  Live prediction",
                 bg=C.NAVY, fg=C.MUTED, font=(C.FONT, 10)).pack(anchor="w", padx=24, pady=(0, 14))

        self.status_var = tk.StringVar()
        bar = tk.Frame(r, bg=C.BORDER)
        bar.pack(fill="x", side="bottom")
        tk.Label(bar, textvariable=self.status_var, anchor="w", bg=C.BORDER, fg=C.TEXT,
                 font=(C.FONT, 9), padx=12, pady=5).pack(side="left", fill="x", expand=True)
        self.progress = ttk.Progressbar(bar, length=220, style="Accent.Horizontal.TProgressbar")
        self.progress.pack(side="right", padx=12, pady=5)

        body = tk.Frame(r, bg=C.BG)
        body.pack(fill="both", expand=True)
        self._sidebar(body)
        main = tk.Frame(body, bg=C.BG)
        main.pack(side="left", fill="both", expand=True, padx=14, pady=14)
        self.nb = ttk.Notebook(main)
        self.nb.pack(fill="both", expand=True)
        self.tabs = {}
        for key, label in (("overview", "Overview"), ("dataset", "Dataset"), ("pred", "Predictions"),
                           ("graphs", "Graphs"), ("live", "Live Predictor"), ("settings", "Settings"),
                           ("log", "Log")):
            f = tk.Frame(self.nb, bg=C.BG if key == "overview" else C.CARD)
            self.tabs[key] = f
            self.nb.add(f, text=label)
        self._tab_overview(self.tabs["overview"])
        self._tab_dataset(self.tabs["dataset"])
        self._tab_pred(self.tabs["pred"])
        self._tab_graphs(self.tabs["graphs"])
        self._tab_live(self.tabs["live"])
        self._tab_settings(self.tabs["settings"])
        self._tab_log(self.tabs["log"])

    def _sidebar(self, parent):
        sb = tk.Frame(parent, bg=C.SLATE, width=270)
        sb.pack(side="left", fill="y")
        sb.pack_propagate(False)
        self.btn = {}

        def section(t):
            tk.Label(sb, text=t, bg=C.SLATE, fg=C.MUTED, font=(C.FONT, 9, "bold")).pack(
                anchor="w", padx=20, pady=(16, 2))

        def button(key, text, cmd, accent=True):
            base, hover = (C.ACCENT, C.ACCENT_DARK) if accent else (C.SLATE_HOVER, "#475569")
            b = tk.Button(sb, text=text, command=cmd, bg=base, fg="white", disabledforeground="#64748b",
                          activebackground=hover, activeforeground="white", font=(C.FONT, 10, "bold"),
                          relief="flat", cursor="hand2", pady=8, anchor="w", padx=14, bd=0)
            b.pack(fill="x", padx=16, pady=3)
            b.bind("<Enter>", lambda e: b["state"] == "normal" and b.config(bg=hover))
            b.bind("<Leave>", lambda e: b.config(bg=base))
            self.btn[key] = (b, text)

        section("WORKFLOW")
        button("load", "1.  Load Dataset", self.upload)
        button("prep", "2.  Preprocess Tweets", self.preprocess)
        button("split", "3.  Prepare && Split".replace("&&", "&"), self.prepare)
        button("train", "4.  Train Models", self.train)
        button("graphs", "5.  Explore Graphs", self.goto_graphs)
        section("TOOLS")
        button("all", "\u25b6  Run Full Pipeline", self.run_all, False)
        button("exp_pred", "Export Predictions (CSV)", self.export_predictions, False)
        button("exp_met", "Export Metrics (CSV)", self.export_metrics, False)
        button("save_all", "Save All Graphs (PNG)", self.save_all_graphs, False)
        button("reset", "Reset", self.reset, False)

    def _tree(self, parent, columns, widths=None, height=None, sortable=True, anchor="center"):
        frame = tk.Frame(parent, bg=C.CARD)
        t = ttk.Treeview(frame, columns=columns, show="headings", **({"height": height} if height else {}))
        for i, c in enumerate(columns):
            t.heading(c, text=c, command=(lambda c=c, t=t: self.sort_tree(t, c)) if sortable else "")
            t.column(c, anchor=anchor, width=(widths[i] if widths else 120), minwidth=60)
        sy = ttk.Scrollbar(frame, command=t.yview)
        t.configure(yscrollcommand=sy.set)
        sy.pack(side="right", fill="y")
        t.pack(fill="both", expand=True)
        t.tag_configure("odd", background="#f8fafc")
        t.tag_configure("even", background=C.CARD)
        t.tag_configure("best", background="#dcfce7")
        t._rev = {}
        return frame, t

    @staticmethod
    def fill(tree, rows, tags=None):
        tree.delete(*tree.get_children())
        for i, row in enumerate(rows):
            tag = (tags[i] if tags and tags[i] else ("odd" if i % 2 else "even"),)
            tree.insert("", tk.END, iid=str(i), values=row, tags=tag)

    @staticmethod
    def sort_tree(tree, col):
        def key(v):
            try:
                return (0, float(str(v).replace(",", "").replace("%", "")))
            except ValueError:
                return (1, str(v).lower())
        rev = not tree._rev.get(col, False)
        tree._rev[col] = rev
        items = sorted(((tree.set(k, col), k) for k in tree.get_children("")),
                       key=lambda x: key(x[0]), reverse=rev)
        for i, (_, k) in enumerate(items):
            tree.move(k, "", i)
            tree.item(k, tags=("odd" if i % 2 else "even",))

    # ---------------------------------------------------------------- overview
    def _tab_overview(self, tab):
        row = tk.Frame(tab, bg=C.BG)
        row.pack(fill="x", padx=8, pady=(14, 8))
        self.cards = {}
        for key, cap in (("records", "Records"), ("features", "Features"), ("trained", "Models trained"),
                         ("best", "Best model"), ("rmse", "Best RMSE"), ("r2", "Best R\u00b2")):
            f = tk.Frame(row, bg=C.CARD, highlightbackground=C.BORDER, highlightthickness=1)
            f.pack(side="left", fill="x", expand=True, padx=5)
            v = tk.StringVar(value="-")
            self.cards[key] = v
            tk.Label(f, textvariable=v, bg=C.CARD, fg=C.ACCENT, font=(C.FONT, 17, "bold")).pack(pady=(12, 0))
            tk.Label(f, text=cap, bg=C.CARD, fg=C.MUTED, font=(C.FONT, 9)).pack(pady=(0, 12))
        tk.Label(tab, text="Model performance on the test set (click a heading to sort)", bg=C.BG,
                 font=(C.FONT, 12, "bold")).pack(anchor="w", padx=14, pady=(8, 4))
        cols = ("Model", "RMSE", "MAE", "R\u00b2", "MAPE %", "Train time (s)")
        fr, self.t_metrics = self._tree(tab, cols, [170, 110, 110, 110, 110, 120], height=5)
        fr.pack(fill="x", padx=14)
        tk.Label(tab, text="Insights", bg=C.BG, font=(C.FONT, 12, "bold")).pack(anchor="w", padx=14, pady=(14, 4))
        self.lbl_insights = tk.Label(tab, text="", bg=C.BG, fg=C.TEXT, justify="left", anchor="w",
                                     wraplength=900, font=(C.FONT, 10))
        self.lbl_insights.pack(fill="x", padx=14)
        tk.Label(tab, text="Dataset summary", bg=C.BG, font=(C.FONT, 12, "bold")).pack(anchor="w", padx=14, pady=(14, 4))
        self.lbl_summary = tk.Label(tab, text="", bg=C.BG, fg=C.TEXT, justify="left", anchor="w",
                                    font=(C.FONT, 10))
        self.lbl_summary.pack(fill="x", padx=14)

    def refresh_overview(self):
        res = self.results
        self.cards["records"].set(str(len(self.data)) if self.data is not None else "-")
        self.cards["features"].set(str(len(self.split["features"])) if self.split else "-")
        self.cards["trained"].set(str(len(res)) if res else "-")
        rows, tags, lines = [], [], []
        if res:
            best = min(res, key=lambda k: res[k]["rmse"])
            self.cards["best"].set(best)
            self.cards["rmse"].set(f"{res[best]['rmse']:.2f}")
            self.cards["r2"].set(f"{res[best]['r2']:.4f}")
            for n, m in res.items():
                rows.append((n, f"{m['rmse']:.4f}", f"{m['mae']:.4f}", f"{m['r2']:.4f}",
                             f"{m['mape']:.2f}", f"{m['seconds']:.3f}"))
                tags.append("best" if n == best else None)
            lines.append(f"\u2022 {best} has the lowest RMSE ({res[best]['rmse']:.2f}) with an R\u00b2 of "
                         f"{res[best]['r2']:.3f}.")
            if "adj_price" in self.split["features"] and (self.data["adj_price"] == self.data["close_price"]).all():
                lines.append("\u2022 Warning: adj_price is identical to close_price in this dataset, so it leaks the "
                             "target. Untick it in Settings to measure what tweet sentiment alone can predict.")
            elif res[best]["r2"] < 0.3:
                lines.append("\u2022 With sentiment features only, R\u00b2 is low (below zero means no better than "
                             "always predicting the average price): daily tweet sentiment explains little of the "
                             "price level.")
        else:
            for k in ("best", "rmse", "r2"):
                self.cards[k].set("-")
            lines.append("Train at least one model (step 4) to see results here.")
        self.fill(self.t_metrics, rows, tags)
        self.lbl_insights.config(text="\n".join(lines))
        if self.data is not None:
            d, raw = self.data, self.raw
            span = ""
            if raw["Date"].notna().all():
                span = f"{raw['Date'].min():%d %b %Y} to {raw['Date'].max():%d %b %Y}"
            self.lbl_summary.config(text=(
                f"Records: {len(d)}   Period: {span}\n"
                f"Close price: min {d['close_price'].min():,.0f}   max {d['close_price'].max():,.0f}   "
                f"mean {d['close_price'].mean():,.0f}\n"
                f"Average sentiment: positive {d['Positive'].mean():.3f}   negative {d['Negative'].mean():.3f}   "
                f"neutral {d['Neutral'].mean():.3f}"))
        elif self.raw is not None:
            self.lbl_summary.config(text=f"{len(self.raw)} records loaded. Run step 2 to extract sentiment.")
        else:
            self.lbl_summary.config(text="No dataset loaded.")

    # ----------------------------------------------------------------- dataset
    def _tab_dataset(self, tab):
        top = tk.Frame(tab, bg=C.CARD)
        top.pack(fill="x", padx=10, pady=8)
        tk.Label(top, text="Search tweets / dates:", bg=C.CARD, font=(C.FONT, 10, "bold")).pack(side="left")
        ttk.Entry(top, textvariable=self.var_filter, width=40).pack(side="left", padx=8)
        self.lbl_count = tk.Label(top, text="", bg=C.CARD, fg=C.MUTED, font=(C.FONT, 9))
        self.lbl_count.pack(side="left")
        cols = ("Date", "Close", "Positive", "Negative", "Neutral", "Tweets")
        fr, self.t_data = self._tree(tab, cols, [100, 90, 80, 80, 80, 640])
        self.t_data.column("Tweets", anchor="w")
        fr.pack(fill="both", expand=True, padx=10)
        self.txt_detail = tk.Text(tab, height=6, wrap="word", font=(C.FONT, 10), bg="#f8fafc", relief="flat",
                                  padx=10, pady=6, state="disabled")
        self.txt_detail.pack(fill="x", padx=10, pady=10)
        self.t_data.bind("<<TreeviewSelect>>", self.show_detail)
        self.view = None

    def refresh_dataset(self):
        if self.raw is None:
            self.fill(self.t_data, [])
            self.lbl_count.config(text="")
            self.view = None
            return
        raw = self.raw
        v = pd.DataFrame({"Date": raw["Date"].dt.strftime("%Y-%m-%d").fillna("-"),
                          "Close": raw["closing_price"].round(2)})
        for c in ("Positive", "Negative", "Neutral"):
            v[c] = self.data[c].round(3) if self.data is not None else "-"
        v["Tweets"] = raw["Tweets"].astype(str)
        q = self.var_filter.get().strip().lower()
        if q:
            v = v[v["Tweets"].str.lower().str.contains(q, regex=False) | v["Date"].str.contains(q, regex=False)]
        self.view = v.head(300)
        short = self.view.copy()
        short["Tweets"] = short["Tweets"].str.slice(0, 110) + "..."
        self.fill(self.t_data, short.values.tolist())
        self.lbl_count.config(text=f"showing {len(self.view)} of {len(v)} matching records")

    def show_detail(self, _=None):
        sel = self.t_data.selection()
        if not sel or self.view is None:
            return
        row = self.view.iloc[int(sel[0])]
        txt = (f"{row['Date']}   close {row['Close']}   +{row['Positive']}  -{row['Negative']}  "
               f"~{row['Neutral']}\n\n{row['Tweets']}")
        self.txt_detail.config(state="normal")
        self.txt_detail.delete("1.0", tk.END)
        self.txt_detail.insert(tk.END, txt)
        self.txt_detail.config(state="disabled")

    # ------------------------------------------------------------- predictions
    def _tab_pred(self, tab):
        top = tk.Frame(tab, bg=C.CARD)
        top.pack(fill="x", padx=10, pady=8)
        tk.Label(top, text="Model:", bg=C.CARD, font=(C.FONT, 10, "bold")).pack(side="left")
        self.cb_pred = ttk.Combobox(top, state="readonly", width=22)
        self.cb_pred.pack(side="left", padx=8)
        self.cb_pred.bind("<<ComboboxSelected>>", lambda e: self.show_predictions())
        self.lbl_pred = tk.Label(top, text="", bg=C.CARD, fg=C.MUTED, font=(C.FONT, 9))
        self.lbl_pred.pack(side="left", padx=10)
        cols = ("No.", "Date", "Original", "Predicted", "Abs. Error", "Error %")
        fr, self.t_pred = self._tree(tab, cols, [60, 110, 120, 120, 120, 100])
        fr.pack(fill="both", expand=True, padx=10, pady=(0, 10))

    def show_predictions(self):
        name = self.cb_pred.get()
        if name not in self.results:
            self.fill(self.t_pred, [])
            return
        r = self.results[name]
        o = np.argsort(r["idx_test"])
        dates = self.raw["Date"].iloc[r["idx_test"][o]].dt.strftime("%Y-%m-%d").fillna("-").values
        a, p = r["actual"][o], r["pred"][o]
        rows = [(i + 1, dates[i], f"{a[i]:.2f}", f"{p[i]:.2f}", f"{abs(a[i] - p[i]):.2f}",
                 f"{abs(a[i] - p[i]) / a[i] * 100:.2f}") for i in range(len(a))]
        self.fill(self.t_pred, rows)
        self.lbl_pred.config(text=f"{len(rows)} test samples  \u2022  RMSE {r['rmse']:.2f}  \u2022  R\u00b2 {r['r2']:.4f}")

    def refresh_pred_models(self):
        names = list(self.results)
        self.cb_pred["values"] = names
        if self.cb_pred.get() not in names:
            self.cb_pred.set(names[0] if names else "")
        self.show_predictions()

    # ------------------------------------------------------------------ graphs
    def _tab_graphs(self, tab):
        left = tk.Frame(tab, bg=C.CARD, width=310)
        left.pack(side="left", fill="y", padx=(10, 6), pady=10)
        left.pack_propagate(False)
        tk.Label(left, text="Graph gallery", bg=C.CARD, font=(C.FONT, 12, "bold")).pack(anchor="w", pady=(0, 2))
        tk.Label(left, text="Click one graph to view it alone.\nCtrl/Shift-click to compare several.\n"
                            "Double-click to open in its own window.",
                 bg=C.CARD, fg=C.MUTED, font=(C.FONT, 9), justify="left").pack(anchor="w", pady=(0, 6))
        wrap = tk.Frame(left, bg=C.CARD)
        wrap.pack(fill="both", expand=True)
        self.gtree = ttk.Treeview(wrap, show="tree", selectmode="extended")
        gs = ttk.Scrollbar(wrap, command=self.gtree.yview)
        self.gtree.configure(yscrollcommand=gs.set)
        gs.pack(side="right", fill="y")
        self.gtree.pack(fill="both", expand=True)
        self.gtree.tag_configure("off", foreground=C.MUTED)
        self.gtree.tag_configure("cat", font=(C.FONT, 10, "bold"))
        self.gtree.bind("<<TreeviewSelect>>", lambda e: None if self._rebuilding else self.render())
        self.gtree.bind("<Double-1>", lambda e: self.root.after(50, self.open_window))
        right = tk.Frame(tab, bg=C.CARD)
        right.pack(side="left", fill="both", expand=True, padx=(0, 10), pady=10)
        bar = tk.Frame(right, bg=C.CARD)
        bar.pack(fill="x", pady=(0, 6))
        for text, cmd in (("Open in new window", self.open_window), ("Save this view (PNG)", self.save_view),
                          ("Select all available", self.select_all_graphs), ("Clear", self.clear_graphs)):
            b = tk.Button(bar, text=text, command=cmd, bg=C.SLATE_HOVER, fg="white", relief="flat",
                          font=(C.FONT, 9, "bold"), padx=10, pady=4, cursor="hand2", bd=0)
            b.pack(side="left", padx=(0, 6))
        self.fig = Figure(figsize=(8, 5), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.fig, master=right)
        NavigationToolbar2Tk(self.canvas, right).update()
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

    def ctx(self):
        return {"data": self.data, "dates": self.raw["Date"] if self.raw is not None else None,
                "split": self.split, "results": self.results}

    def refresh_graph_tree(self):
        ctx = self.ctx()
        prev = set(self.gtree.selection())
        self._rebuilding = True
        self.gtree.delete(*self.gtree.get_children())
        cats = {}
        for g in G.GRAPHS:
            cats.setdefault(g.category, []).append(g)
        for cat, items in cats.items():
            ok = sum(1 for g in items if G.requirement(g, ctx) is None)
            cid = "cat:" + cat
            self.gtree.insert("", "end", iid=cid, text=f"{cat}  ({ok}/{len(items)})", open=ok > 0,
                              tags=("cat",))
            for g in items:
                hint = G.requirement(g, ctx)
                self.gtree.insert(cid, "end", iid=g.id,
                                  text=g.title if hint is None else f"{g.title}  \u2013 {hint}",
                                  tags=("off",) if hint else ())
        keep = [i for i in prev if self.gtree.exists(i)]
        if keep:
            self.gtree.selection_set(keep)
        self._rebuilding = False
        self.render()

    def selected_ids(self):
        ctx, ids = self.ctx(), []
        for iid in self.gtree.selection():
            for gid in (self.gtree.get_children(iid) if iid.startswith("cat:") else [iid]):
                if gid in G.BY_ID and G.requirement(G.BY_ID[gid], ctx) is None and gid not in ids:
                    ids.append(gid)
        return ids

    def draw_ids(self, fig, ids):
        fig.clear()
        if not ids:
            fig.text(0.5, 0.5, "Select a graph from the list on the left\n(graphs unlock as you complete the steps)",
                     ha="center", va="center", color=C.MUTED, fontsize=12)
            return
        n = len(ids)
        cols = 1 if n == 1 else 2 if n <= 4 else 3
        rows = math.ceil(n / cols)
        ctx = self.ctx()
        for i, gid in enumerate(ids):
            g = G.BY_ID[gid]
            ax = fig.add_subplot(rows, cols, i + 1)
            try:
                g.draw(ax, ctx)
            except Exception as e:  # keep the gallery alive if one graph fails
                ax.text(0.5, 0.5, f"Could not draw:\n{e}", ha="center", va="center", transform=ax.transAxes)
            ax.set_title(g.heading, fontsize=11 if n < 5 else 9, fontweight="bold")
        fig.tight_layout()

    def render(self):
        self.draw_ids(self.fig, self.selected_ids())
        self.canvas.draw()

    def select_graph(self, gid):
        if self.gtree.exists(gid) and G.requirement(G.BY_ID[gid], self.ctx()) is None:
            self.gtree.selection_set([gid])
            self.gtree.see(gid)

    def select_all_graphs(self):
        ctx = self.ctx()
        ok = [g.id for g in G.GRAPHS if G.requirement(g, ctx) is None]
        self.gtree.selection_set(ok)

    def clear_graphs(self):
        self.gtree.selection_set([])

    def open_window(self):
        ids = self.selected_ids()
        if not ids:
            messagebox.showinfo("Graphs", "Select an available graph first.")
            return
        win = tk.Toplevel(self.root)
        win.title(G.BY_ID[ids[0]].heading if len(ids) == 1 else f"{len(ids)} graphs")
        win.geometry("980x640")
        f = Figure(figsize=(9.8, 6.4), dpi=100)
        cv = FigureCanvasTkAgg(f, master=win)
        NavigationToolbar2Tk(cv, win).update()
        cv.get_tk_widget().pack(fill="both", expand=True)
        self.draw_ids(f, ids)
        cv.draw()

    def save_view(self):
        path = filedialog.asksaveasfilename(defaultextension=".png", filetypes=[("PNG image", "*.png")])
        if path:
            self.fig.savefig(path, dpi=200)
            self.set_status(f"Saved {path}")

    def save_all_graphs(self):
        folder = filedialog.askdirectory(title="Choose a folder for the graphs")
        if not folder:
            return
        ctx, n = self.ctx(), 0
        for g in G.GRAPHS:
            if G.requirement(g, ctx) is None:
                f = Figure(figsize=(8, 5), dpi=120)
                FigureCanvasAgg(f)
                self.draw_ids(f, [g.id])
                name = re.sub(r"[^A-Za-z0-9]+", "_", f"{g.category}_{g.title}").strip("_")
                f.savefig(os.path.join(folder, name + ".png"))
                n += 1
        self.set_status(f"Saved {n} graphs to {folder}")
        messagebox.showinfo("Save all graphs", f"Saved {n} graphs to:\n{folder}")

    def goto_graphs(self):
        self.nb.select(self.tabs["graphs"])

    # ------------------------------------------------------------ live predict
    def _tab_live(self, tab):
        pad = {"padx": 20}
        tk.Label(tab, text="Predict the closing price from a new tweet / headline", bg=C.CARD,
                 font=(C.FONT, 13, "bold")).pack(anchor="w", pady=(16, 2), **pad)
        tk.Label(tab, text="The text is scored with VADER, then passed to the trained model you choose. "
                           "For learning purposes only - not financial advice.", bg=C.CARD, fg=C.MUTED,
                 font=(C.FONT, 9)).pack(anchor="w", **pad)
        self.txt_live = tk.Text(tab, height=6, wrap="word", font=(C.FONT, 11), bg="#f8fafc", relief="solid",
                                bd=1, padx=8, pady=6)
        self.txt_live.pack(fill="x", pady=10, **pad)
        row = tk.Frame(tab, bg=C.CARD)
        row.pack(fill="x", **pad)
        tk.Label(row, text="Model:", bg=C.CARD, font=(C.FONT, 10, "bold")).pack(side="left")
        self.cb_live = ttk.Combobox(row, state="readonly", width=20)
        self.cb_live.pack(side="left", padx=(6, 18))
        self.lbl_adj = tk.Label(row, text="adj_price:", bg=C.CARD, font=(C.FONT, 10, "bold"))
        self.ent_adj = ttk.Entry(row, width=12)
        tk.Button(row, text="Predict price", command=self.live_predict, bg=C.ACCENT, fg="white", relief="flat",
                  font=(C.FONT, 10, "bold"), padx=14, pady=5, cursor="hand2", bd=0).pack(side="right")
        tk.Button(row, text="Use a sample tweet", command=self.live_sample, bg=C.SLATE_HOVER, fg="white",
                  relief="flat", font=(C.FONT, 10, "bold"), padx=14, pady=5, cursor="hand2",
                  bd=0).pack(side="right", padx=8)
        self.lbl_live = tk.Label(tab, text="Train models first (step 4).", bg=C.CARD, fg=C.ACCENT,
                                 font=(C.FONT, 22, "bold"))
        self.lbl_live.pack(pady=(24, 6), **pad)
        self.live_bars = {}
        for name, style in (("Positive", "Green"), ("Negative", "Red"), ("Neutral", "Grey")):
            r = tk.Frame(tab, bg=C.CARD)
            r.pack(fill="x", pady=3, **pad)
            tk.Label(r, text=name, width=10, anchor="w", bg=C.CARD, font=(C.FONT, 10)).pack(side="left")
            pb = ttk.Progressbar(r, length=420, maximum=100, style=f"{style}.Horizontal.TProgressbar")
            pb.pack(side="left")
            lbl = tk.Label(r, text="", bg=C.CARD, font=(C.FONT, 10))
            lbl.pack(side="left", padx=8)
            self.live_bars[name] = (pb, lbl)

    def refresh_live(self):
        names = list(self.results)
        self.cb_live["values"] = names
        if self.cb_live.get() not in names:
            self.cb_live.set(names[0] if names else "")
        needs_adj = bool(self.split) and "adj_price" in self.split["features"]
        for w in (self.lbl_adj, self.ent_adj):
            w.pack_forget()
        if needs_adj:
            self.lbl_adj.pack(side="left")
            self.ent_adj.pack(side="left", padx=6)
        if not names:
            self.lbl_live.config(text="Train models first (step 4).")

    def live_sample(self):
        if self.raw is None:
            messagebox.showinfo("Live Predictor", "Load a dataset first.")
            return
        i = np.random.randint(len(self.raw))
        self.txt_live.delete("1.0", tk.END)
        self.txt_live.insert(tk.END, str(self.raw["Tweets"].iloc[i])[:600])
        self.ent_adj.delete(0, tk.END)
        self.ent_adj.insert(0, f"{self.raw['adj_close_price'].iloc[i]:.2f}")

    def live_predict(self):
        name = self.cb_live.get()
        if name not in self.results:
            messagebox.showinfo("Live Predictor", "Train at least one model first.")
            return
        text = self.txt_live.get("1.0", tk.END).strip()
        if not text:
            messagebox.showinfo("Live Predictor", "Type or paste some text first.")
            return
        try:
            if self.analyzer is None:
                self.analyzer = D.get_analyzer()
            s = self.analyzer.polarity_scores(text)
            row = [s["pos"], s["neg"], s["neu"]]
            if "adj_price" in self.split["features"]:
                row.append(float(self.ent_adj.get()))
        except ValueError:
            messagebox.showerror("Live Predictor", "Enter a valid number for adj_price.")
            return
        except RuntimeError as e:
            messagebox.showerror("Live Predictor", str(e))
            return
        price = M.predict_price(self.results[name], self.split, row)
        self.lbl_live.config(text=f"Predicted close: {price:,.2f}")
        for key, val in (("Positive", s["pos"]), ("Negative", s["neg"]), ("Neutral", s["neu"])):
            pb, lbl = self.live_bars[key]
            pb["value"] = val * 100
            lbl.config(text=f"{val:.3f}")

    # ---------------------------------------------------------------- settings
    def _tab_settings(self, tab):
        def box(title):
            f = tk.LabelFrame(tab, text=title, bg=C.CARD, font=(C.FONT, 10, "bold"), padx=14, pady=8)
            f.pack(fill="x", padx=16, pady=8)
            return f

        def row(parent, label, widget_factory):
            r = tk.Frame(parent, bg=C.CARD)
            r.pack(fill="x", pady=3)
            tk.Label(r, text=label, width=26, anchor="w", bg=C.CARD, font=(C.FONT, 10)).pack(side="left")
            widget_factory(r).pack(side="left")

        b = box("Data")
        row(b, "Rows to load (50 - 3653)", lambda p: ttk.Spinbox(p, from_=50, to=3653, increment=50,
                                                                  textvariable=self.var_rows, width=10))
        tk.Label(b, text="Sentiment is cached for the first 600 rows. Loading more rows analyses the extra tweets "
                         "(slower).", bg=C.CARD, fg=C.MUTED, font=(C.FONT, 9)).pack(anchor="w")
        b = box("Features & split")
        tk.Checkbutton(b, text="Include adj_price as an input feature", variable=self.var_adj, bg=C.CARD,
                       font=(C.FONT, 10), anchor="w", activebackground=C.CARD).pack(fill="x")
        tk.Label(b, text="In this dataset adj_price equals close_price, so it leaks the answer. Untick it for an "
                         "honest sentiment-only evaluation.", bg=C.CARD, fg=C.AMBER, font=(C.FONT, 9)).pack(anchor="w")
        row(b, "Test set size (%)", lambda p: tk.Scale(p, from_=10, to=40, resolution=5, orient="horizontal",
                                                       variable=self.var_test, length=220, bg=C.CARD,
                                                       highlightthickness=0))
        row(b, "Random seed", lambda p: ttk.Spinbox(p, from_=0, to=9999, textvariable=self.var_seed, width=10))
        b = box("Models to train")
        r = tk.Frame(b, bg=C.CARD)
        r.pack(fill="x")
        for n in M.MODEL_NAMES:
            tk.Checkbutton(r, text=n, variable=self.model_vars[n], bg=C.CARD, font=(C.FONT, 10),
                           activebackground=C.CARD).pack(side="left", padx=(0, 18))
        row(b, "SVM kernel", lambda p: ttk.Combobox(p, textvariable=self.var_kernel, state="readonly", width=10,
                                                     values=["rbf", "linear", "poly", "sigmoid"]))
        row(b, "SVM C (regularisation)", lambda p: ttk.Spinbox(p, from_=0.1, to=1000, increment=0.5,
                                                                textvariable=self.var_c, width=10))
        row(b, "Random Forest trees", lambda p: ttk.Spinbox(p, from_=10, to=500, increment=10,
                                                             textvariable=self.var_rf, width=10))
        row(b, "Gradient Boosting stages", lambda p: ttk.Spinbox(p, from_=10, to=500, increment=10,
                                                                  textvariable=self.var_gb, width=10))
        tk.Label(tab, text="Changes apply the next time you run the matching step (rows: step 1, features/split: "
                           "step 3, model options: step 4).", bg=C.CARD, fg=C.MUTED,
                 font=(C.FONT, 9)).pack(anchor="w", padx=18, pady=4)

    def read_settings(self):
        try:
            s = {"rows": int(self.var_rows.get()), "test": int(self.var_test.get()) / 100,
                 "seed": int(self.var_seed.get()), "adj": self.var_adj.get(),
                 "params": {"svm_kernel": self.var_kernel.get(), "svm_c": float(self.var_c.get()),
                            "rf_trees": int(self.var_rf.get()), "gb_estimators": int(self.var_gb.get())},
                 "models": [n for n in M.MODEL_NAMES if self.model_vars[n].get()]}
        except (tk.TclError, ValueError):
            messagebox.showerror("Settings", "One of the settings contains an invalid number.")
            return None
        if not s["models"]:
            messagebox.showerror("Settings", "Select at least one model to train.")
            return None
        return s

    # --------------------------------------------------------------------- log
    def _tab_log(self, tab):
        self.logbox = tk.Text(tab, font=("Consolas", 11), wrap="none", relief="flat", padx=10, pady=10)
        sy = ttk.Scrollbar(tab, command=self.logbox.yview)
        self.logbox.configure(yscrollcommand=sy.set)
        sy.pack(side="right", fill="y")
        self.logbox.pack(fill="both", expand=True)

    def log(self, msg, clear=False):
        if clear:
            self.logbox.delete("1.0", tk.END)
        self.logbox.insert(tk.END, msg + "\n")
        self.logbox.see(tk.END)

    # ----------------------------------------------------------------- status
    def set_status(self, msg):
        self.status_var.set(msg)

    def refresh(self):
        has = {"load": True, "prep": self.raw is not None, "split": self.data is not None,
               "train": self.split is not None, "graphs": self.data is not None,
               "all": True, "exp_pred": bool(self.results), "exp_met": bool(self.results),
               "save_all": self.data is not None, "reset": True}
        done = {"load": self.raw is not None, "prep": self.data is not None,
                "split": self.split is not None, "train": bool(self.results)}
        for key, (b, text) in self.btn.items():
            b.config(state="normal" if has[key] and not self.working else "disabled",
                     text=("\u2713  " + text.split(".  ", 1)[-1]) if done.get(key) else text)
        self.refresh_overview()
        self.refresh_dataset()
        self.refresh_pred_models()
        self.refresh_live()
        self.refresh_graph_tree()

    # ----------------------------------------------------------- background run
    def run_bg(self, task, done):
        self.working = True
        self.refresh_buttons_only()
        q = queue.Queue()

        def worker():
            try:
                q.put(("ok", task(lambda i, n, msg="": q.put(("prog", (i, n, msg))))))
            except Exception as e:
                q.put(("err", e))
        threading.Thread(target=worker, daemon=True).start()
        self._poll(q, done)

    def refresh_buttons_only(self):
        for b, _ in self.btn.values():
            if self.working:
                b.config(state="disabled")

    def _poll(self, q, done):
        try:
            while True:
                kind, payload = q.get_nowait()
                if kind == "prog":
                    i, n, msg = payload
                    self.progress.config(maximum=max(n, 1), value=i)
                    self.set_status(msg)
                else:
                    self.working = False
                    self.progress.config(value=0)
                    if kind == "ok":
                        done(payload)
                    else:
                        self.refresh()
                        self.set_status("Failed")
                        messagebox.showerror("Error", str(payload))
                    return
        except queue.Empty:
            pass
        self.root.after(80, self._poll, q, done)

    # ------------------------------------------------------------------- steps
    def upload(self, then=None):
        if self.working:
            return
        cfg = self.read_settings()
        if not cfg:
            return
        path = filedialog.askopenfilename(initialdir=C.DATASET_DIR if os.path.isdir(C.DATASET_DIR) else C.BASE_DIR,
                                          filetypes=[("CSV files", "*.csv")])
        if not path:
            return
        try:
            raw = D.load_dataset(path, cfg["rows"])
        except Exception as e:
            messagebox.showerror("Could not load dataset", str(e))
            return
        self.filename, self.raw = path, raw
        self.data = self.split = None
        self.results = {}
        self.log(f"Loaded {path}\nRows: {len(raw)}   Columns: {', '.join(raw.columns)}", clear=True)
        self.refresh()
        self.set_status(f"Dataset loaded: {os.path.basename(path)} ({len(raw)} records)")
        self.nb.select(self.tabs["dataset"])
        if then:
            then()

    def preprocess(self, then=None):
        if self.working or self.raw is None:
            return
        self.set_status("Extracting tweet sentiment...")

        def done(res):
            self.data, source = res
            self.split, self.results = None, {}
            self.log(f"\nSentiment features ready ({'loaded from cache' if source == 'cache' else 'computed'}):\n"
                     + self.data.head().to_string())
            self.refresh()
            self.select_graph("price_trend")
            self.set_status("Preprocessing completed")
            self.nb.select(self.tabs["dataset"])
            if then:
                then()
        self.run_bg(lambda cb: D.build_sentiment(self.raw, cb), done)

    def prepare(self, then=None):
        if self.working or self.data is None:
            return
        cfg = self.read_settings()
        if not cfg:
            return
        self.split = M.prepare_split(self.data, cfg["adj"], cfg["test"], cfg["seed"])
        self.results = {}
        s = self.split
        self.log(f"\nFeatures : {', '.join(s['features'])}\nTraining : {len(s['idx_train'])} records\n"
                 f"Testing  : {len(s['idx_test'])} records")
        self.refresh()
        self.set_status("Train/test split ready")
        if then:
            then()

    def train(self, then=None):
        if self.working or self.split is None:
            return
        cfg = self.read_settings()
        if not cfg:
            return

        def task(cb):
            out = {}
            for k, name in enumerate(cfg["models"]):
                cb(k, len(cfg["models"]), f"Training {name}...")
                out[name] = M.train_model(name, cfg["params"], self.split)
            cb(len(cfg["models"]), len(cfg["models"]), "Training finished")
            return out

        def done(res):
            self.results = res
            for n, r in res.items():
                self.log(f"\n{n}\n  RMSE {r['rmse']:.4f}   MAE {r['mae']:.4f}   R2 {r['r2']:.4f}   "
                         f"MAPE {r['mape']:.2f}%   ({r['seconds']:.3f}s)")
            self.refresh()
            self.select_graph("cmp_overlay" if len(res) > 1 else f"time:{next(iter(res))}")
            self.set_status(f"Trained {len(res)} model(s)")
            self.nb.select(self.tabs["overview"])
            if then:
                then()
        self.run_bg(task, done)

    def run_all(self):
        if self.working:
            return
        self.upload(then=lambda: self.preprocess(then=lambda: self.prepare(
            then=lambda: self.train(then=self.goto_graphs))))

    # ------------------------------------------------------------------ export
    def export_predictions(self):
        if not self.results:
            return
        path = filedialog.asksaveasfilename(defaultextension=".csv", initialfile="predictions.csv",
                                            filetypes=[("CSV files", "*.csv")])
        if not path:
            return
        first = next(iter(self.results.values()))
        o = np.argsort(first["idx_test"])
        df = pd.DataFrame({"Date": self.raw["Date"].iloc[first["idx_test"][o]].dt.strftime("%Y-%m-%d").values,
                           "Original": first["actual"][o]})
        for n, r in self.results.items():
            df[n] = r["pred"][np.argsort(r["idx_test"])]
        df.to_csv(path, index=False)
        self.set_status(f"Predictions exported to {path}")

    def export_metrics(self):
        if not self.results:
            return
        path = filedialog.asksaveasfilename(defaultextension=".csv", initialfile="metrics.csv",
                                            filetypes=[("CSV files", "*.csv")])
        if path:
            pd.DataFrame([{"Model": n, "RMSE": r["rmse"], "MAE": r["mae"], "R2": r["r2"], "MAPE_%": r["mape"],
                           "TrainSeconds": r["seconds"]} for n, r in self.results.items()]).to_csv(path, index=False)
            self.set_status(f"Metrics exported to {path}")

    def reset(self):
        if self.working or not messagebox.askyesno("Reset", "Clear the loaded data and all results?"):
            return
        self.raw = self.data = self.split = None
        self.results = {}
        self.logbox.delete("1.0", tk.END)
        self.txt_live.delete("1.0", tk.END)
        self.var_filter.set("")
        self.refresh()
        self.set_status("Reset - start with step 1")
