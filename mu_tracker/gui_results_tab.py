"""Tab 4 — Results: load a tracked CSV, show a per-segment summary table,
and plot the various MU/rate/progress charts."""

import os, json
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import ttkbootstrap as ttkb
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

from .ocr_tracker import ZONE_LABELS, ZONE_COLORS, compute_progress_calc, compute_mu_rate_calc, detect_beam_zones


class ResultsTabMixin:
    def _build_tab4(self):
        f = self.tab4

        # CSV row
        cf = ttkb.Labelframe(f, text="  CSV Data  ", padding=(8, 6))
        cf.pack(fill=tk.X, padx=16, pady=8)
        ttkb.Entry(cf, textvariable=self.csv_path, width=66,
                   font=("Helvetica", 10)).pack(side=tk.LEFT, padx=4)
        ttkb.Button(cf, text="Browse…", bootstyle="secondary",
                    command=self._res_browse_csv).pack(side=tk.LEFT, padx=4)
        ttkb.Button(cf, text="โหลด", bootstyle="primary",
                    command=self._res_load).pack(side=tk.LEFT, padx=4)

        # Summary table
        sf = ttkb.Labelframe(f, text="  Summary per Segment  ", padding=(8, 6))
        sf.pack(fill=tk.X, padx=16, pady=(0, 4))
        cols = ("seg", "start_frame", "end_frame", "duration_min",
                "plan_mu", "total_mu", "avg_rate", "completion_pct", "start_time")
        hdrs = ("Seg", "Start Frame", "End Frame", "Duration (min)",
                "Plan (MU)", "Total MU", "Avg Rate (MU/min)", "Completion (%)", "Start Time")
        self._sum_tree = ttk.Treeview(sf, columns=cols, show="headings", height=7)
        widths = (40, 90, 90, 110, 90, 90, 130, 110, 120)
        for col, hdr, w in zip(cols, hdrs, widths):
            self._sum_tree.heading(col, text=hdr)
            self._sum_tree.column(col, width=w, anchor=tk.CENTER)
        vsb = ttk.Scrollbar(sf, orient="vertical", command=self._sum_tree.yview)
        self._sum_tree.configure(yscrollcommand=vsb.set)
        self._sum_tree.pack(side=tk.LEFT, fill=tk.X, expand=True)
        vsb.pack(side=tk.LEFT, fill=tk.Y)

        # Controls row
        ctrl = ttkb.Frame(f)
        ctrl.pack(fill=tk.X, padx=16, pady=4)

        ttkb.Label(ctrl, text="กราฟ:").pack(side=tk.LEFT)
        self._res_chart_var = tk.StringVar(value="MU Rate vs Frame")
        charts = [
            "MU Rate vs Frame",
            "MU1 & MU2 vs Frame",
            "MU1/MU2 Ratio",
            "MU Rate Histogram",
            "MU Frame Zones (Beam/Hold/Kill)",
            "Rate: OCR vs Calculated",
            "Progress: OCR vs Calculated",
            "Combined (2×3)",
        ]
        ttk.Combobox(ctrl, textvariable=self._res_chart_var, values=charts,
                     state="readonly", width=30).pack(side=tk.LEFT, padx=6)

        ttkb.Label(ctrl, text="  Zone frames — Start:").pack(side=tk.LEFT)
        self._res_start_var = tk.StringVar(value="")
        ttkb.Entry(ctrl, textvariable=self._res_start_var, width=8).pack(side=tk.LEFT, padx=2)
        ttkb.Label(ctrl, text="End:").pack(side=tk.LEFT)
        self._res_end_var = tk.StringVar(value="")
        ttkb.Entry(ctrl, textvariable=self._res_end_var, width=8).pack(side=tk.LEFT, padx=2)

        ttkb.Button(ctrl, text="แสดงกราฟ", bootstyle="primary",
                    command=self._res_plot).pack(side=tk.LEFT, padx=10)
        ttkb.Button(ctrl, text="บันทึก PNG", bootstyle="secondary",
                    command=self._res_save_png).pack(side=tk.LEFT, padx=4)

        # Matplotlib area
        self._res_frame = ttkb.Frame(f)
        self._res_frame.pack(fill=tk.BOTH, expand=True, padx=16, pady=6)

    def _res_browse_csv(self):
        path = filedialog.askopenfilename(
            title="เลือก CSV",
            filetypes=[("CSV files", "*.csv"), ("All", "*.*")])
        if path:
            self.csv_path.set(path)

    def _res_load(self):
        p = self.csv_path.get()
        if not p or not os.path.exists(p):
            messagebox.showwarning("ไม่พบไฟล์", "เลือก CSV ก่อน")
            return
        try:
            df = pd.read_csv(p)
            df['mu_ratio'] = df['mu1'] / df['mu2']
            df['mu_ratio'] = df['mu_ratio'].replace([np.inf, -np.inf], np.nan)
            grp_col = 'segment_id' if 'segment_id' in df.columns else None
            if 'progress_calc' not in df.columns and 'plan1' in df.columns:
                df['progress_calc'] = compute_progress_calc(df, group_col=grp_col)
            # recompute mu_rate_calc with frame-to-frame method (replaces old 30-sec window)
            fps = 29.97
            try:
                seg_data = json.loads(open(os.path.join(self._config_dir(), "segments.json")).read())
                fps = float(seg_data.get('fps', fps))
            except Exception:
                pass
            df['mu_rate_calc'] = compute_mu_rate_calc(df, fps, group_col=grp_col)
            self._res_df = df
            self._res_start_var.set(str(int(df['frame'].min())))
            self._res_end_var.set(str(int(df['frame'].max())))
            self._res_update_summary(df)
            self._set_status(
                f"โหลด CSV: {os.path.basename(p)} — {len(df)} แถว")
        except Exception as e:
            messagebox.showerror("Error โหลด CSV", str(e))

    def _res_update_summary(self, df):
        for row in self._sum_tree.get_children():
            self._sum_tree.delete(row)

        fps_fallback = 30.0
        has_seg = 'segment_id' in df.columns

        groups = df.groupby('segment_id') if has_seg else [("all", df)]
        for seg_id, g in groups:
            start_f = int(g['frame'].min())
            end_f   = int(g['frame'].max())

            # duration: use frame range + fps from segments.json if available
            fps = fps_fallback
            try:
                seg_data = json.loads(open(os.path.join(self._config_dir(), "segments.json")).read())
                fps = float(seg_data.get('fps', fps_fallback))
            except Exception:
                pass
            duration_min = round((end_f - start_f) / fps / 60, 2)

            plan_vals = g['plan1'].dropna() if 'plan1' in g.columns else pd.Series([], dtype=float)
            plan_mu = round(plan_vals.median(), 1) if len(plan_vals) > 0 else "—"

            mu1_vals = g['mu1'].dropna() if 'mu1' in g.columns else pd.Series([], dtype=float)
            total_mu = round(float(mu1_vals.max()), 1) if len(mu1_vals) > 0 else "—"

            rate_vals = g['mu_rate_calc'].dropna() if 'mu_rate_calc' in g.columns else pd.Series([], dtype=float)
            avg_rate = round(float(rate_vals.median()), 0) if len(rate_vals) > 0 else "—"

            if isinstance(plan_mu, float) and isinstance(total_mu, float) and plan_mu > 0:
                completion = f"{round(total_mu / plan_mu * 100, 1)}%"
            else:
                comp_vals = g['progress_calc'].dropna() if 'progress_calc' in g.columns else pd.Series([], dtype=float)
                completion = f"{round(float(comp_vals.max()), 1)}%" if len(comp_vals) > 0 else "—"

            start_time = g['time'].dropna().iloc[0] if 'time' in g.columns and g['time'].notna().any() else "—"

            tag = "alt" if int(seg_id) % 2 == 0 else ""
            self._sum_tree.insert("", tk.END, values=(
                seg_id, start_f, end_f, duration_min,
                plan_mu, total_mu, avg_rate, completion, start_time
            ), tags=(tag,))

        self._sum_tree.tag_configure("alt", background="#f0f4ff")

    def _res_plot(self):
        if self._res_df is None:
            messagebox.showwarning("ยังไม่มีข้อมูล", "กด 'โหลด' ก่อน")
            return

        chart = self._res_chart_var.get()
        df = self._res_df

        # Clear old figure
        for w in self._res_frame.winfo_children():
            w.destroy()
        plt.close('all')

        if chart == "MU Frame Zones (Beam/Hold/Kill)":
            self._res_plot_zones(df)
        elif chart == "Combined (2×3)":
            self._res_plot_combined(df)
        else:
            fig, ax = plt.subplots(figsize=(10, 5), tight_layout=True)
            if chart == "MU Rate vs Frame":
                self._ax_mu_rate(ax, df)
            elif chart == "MU1 & MU2 vs Frame":
                self._ax_mu12(ax, df)
            elif chart == "MU1/MU2 Ratio":
                self._ax_ratio(ax, df)
            elif chart == "MU Rate Histogram":
                self._ax_hist(ax, df)
            elif chart == "Rate: OCR vs Calculated":
                self._ax_rate_compare(ax, df)
            elif chart == "Progress: OCR vs Calculated":
                self._ax_progress_compare(ax, df)
            self._embed_fig(fig)

    def _embed_fig(self, fig):
        canvas = FigureCanvasTkAgg(fig, master=self._res_frame)
        canvas.draw()
        toolbar = NavigationToolbar2Tk(canvas, self._res_frame)
        toolbar.update()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self._res_fig = fig

    # ── chart helpers ──────────────────────────────────────────────────────────

    def _ax_mu_rate(self, ax, df):
        data = df['mu_rate'].dropna()
        if data.empty:
            return
        mean = data.mean()
        lo, hi = mean * 0.97, mean * 1.03
        ax.scatter(df['frame'], df['mu_rate'],
                   c='blue', s=8, alpha=0.7, edgecolors='none', label='MU Rate')
        ax.fill_between(df['frame'], lo, hi,
                        alpha=0.25, color='red', label='Clinical ±3%')
        ax.axhline(mean, color='green', linestyle='--', lw=1.5,
                   label=f'Mean: {mean:.0f}')
        ax.set_xlabel('Frame')
        ax.set_ylabel('MU Rate')
        ax.set_title('MU Rate vs Frame with Clinical Tolerance (±3%)')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    def _ax_mu12(self, ax, df):
        ax.plot(df['frame'], df['mu1'], color='blue', lw=1.5, label='MU1')
        ax.plot(df['frame'], df['mu2'], color='red',  lw=1.5, label='MU2')
        ax.set_xlabel('Frame')
        ax.set_ylabel('Monitor Unit')
        ax.set_title('MU1 & MU2 vs Frame')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    def _ax_ratio(self, ax, df):
        ax.plot(df['frame'], df['mu_ratio'], 'g-', lw=1.5, label='MU1/MU2')
        ax.axhline(1.0, color='black', lw=2, label='Perfect Uniformity (1.0)')
        mn = df['mu_ratio'].dropna().mean()
        ax.axhline(mn, color='red', linestyle='--', lw=1.5,
                   label=f'Mean: {mn:.3f}')
        ax.set_xlabel('Frame')
        ax.set_ylabel('MU1/MU2 Ratio')
        ax.set_title('MU1/MU2 Ratio (Beam Uniformity)')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    def _ax_hist(self, ax, df):
        data = df['mu_rate'].dropna()
        if data.empty:
            return
        ax.hist(data, bins=50, alpha=0.7, color='skyblue', edgecolor='black')
        mean, std = data.mean(), data.std()
        ax.text(0.02, 0.98,
                f"Mean: {mean:.0f}\nStd:  {std:.0f}\nCount: {len(data)}",
                transform=ax.transAxes, fontsize=9, va='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        ax.set_xlabel('MU Rate/Min')
        ax.set_ylabel('Frequency')
        ax.set_title('MU Rate Distribution')
        ax.grid(True, alpha=0.3)

    def _ax_rate_compare(self, ax, df):
        has_ocr  = 'mu_rate' in df.columns and df['mu_rate'].notna().any()
        has_calc = 'mu_rate_calc' in df.columns and df['mu_rate_calc'].notna().any()
        if not has_ocr and not has_calc:
            ax.text(0.5, 0.5, 'ไม่มีข้อมูล mu_rate',
                    ha='center', va='center', transform=ax.transAxes)
            return
        if has_ocr:
            ax.scatter(df['frame'], df['mu_rate'],
                       c='steelblue', s=8, alpha=0.6, label='OCR Rate', zorder=2)
        if has_calc:
            ax.scatter(df['frame'], df['mu_rate_calc'],
                       c='red', s=6, alpha=0.5, label='Calc Rate', zorder=2)
            ax.plot(df['frame'], df['mu_rate_calc'],
                    color='red', lw=0.8, alpha=0.4, zorder=1)
        ax.set_xlabel('Frame')
        ax.set_ylabel('MU Rate (MU/min)')
        ax.set_title('MU Rate — OCR vs Calculated (NaN = hold/off)')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    def _ax_progress_compare(self, ax, df):
        has_ocr  = 'progress' in df.columns and df['progress'].notna().any()
        has_calc = 'progress_calc' in df.columns and df['progress_calc'].notna().any()
        if not has_ocr and not has_calc:
            ax.text(0.5, 0.5, 'ไม่มีข้อมูล progress',
                    ha='center', va='center', transform=ax.transAxes)
            return
        if has_ocr:
            ax.plot(df['frame'], df['progress'],
                    color='steelblue', lw=1.5, label='OCR Progress')
        if has_calc:
            ax.plot(df['frame'], df['progress_calc'],
                    color='red', lw=1.5, linestyle='--', label='Calc (MU1/Plan)')
        ax.set_xlabel('Frame')
        ax.set_ylabel('Progress (%)')
        ax.set_title('Progress — OCR vs Calculated')
        ax.set_ylim(0, 110)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    def _res_plot_zones(self, df):
        try:
            s0 = int(self._res_start_var.get())
            s1 = int(self._res_end_var.get())
        except ValueError:
            messagebox.showwarning("กรอก frame range",
                                   "กรอก Start / End frame ก่อน")
            return

        mask = (df['frame'] >= s0) & (df['frame'] <= s1)
        fdf = df[mask].copy()
        if fdf.empty:
            messagebox.showwarning("ไม่มีข้อมูล",
                                   "ไม่พบข้อมูลในช่วง frame นี้")
            return
        orig = fdf['frame'].min()
        fdf['frame'] = fdf['frame'] - orig

        try:
            beam, hold, kill = detect_beam_zones(fdf)
        except Exception as e:
            messagebox.showerror("Zone detection error", str(e))
            return

        fig, ax = plt.subplots(figsize=(10, 5), tight_layout=True)
        ymin = min(fdf['mu1'].min(), fdf['mu2'].min()) * 0.95
        ymax = max(fdf['mu1'].max(), fdf['mu2'].max()) * 1.05

        for (z0, z1), color in [
            (beam, ZONE_COLORS['beam']),
            (hold, ZONE_COLORS['hold']),
            (kill, ZONE_COLORS['kill']),
        ]:
            ax.axvspan(z0, z1, alpha=0.3, color=color, zorder=0)

        ax.axvline(beam[1], color='gray', linestyle='--', alpha=0.7, lw=1)
        ax.axvline(hold[1], color='gray', linestyle='--', alpha=0.7, lw=1)

        ax.plot(fdf['frame'], fdf['mu1'], color='blue', lw=2,
                label='MU1', zorder=2)
        ax.plot(fdf['frame'], fdf['mu2'], color='red',  lw=2,
                label='MU2', zorder=2)

        ly = ymin + (ymax - ymin) * 0.05
        for xc, lbl, clr in [
            ((beam[0] + beam[1]) // 2, ZONE_LABELS['beam'], 'darkblue'),
            ((hold[0] + hold[1]) // 2, ZONE_LABELS['hold'], 'darkorange'),
            ((kill[0] + kill[1]) // 2, ZONE_LABELS['kill'], 'darkred'),
        ]:
            ax.text(xc, ly, lbl, ha='center', va='bottom',
                    fontsize=7, color=clr, fontweight='bold')

        ax.set_ylim(ymin, ymax * 1.1)
        ax.set_xlabel('Frame (renumbered)')
        ax.set_ylabel('Cumulative MU')
        ax.set_title(
            f'MU1 & MU2 with Zone Detection  (frames {s0}–{s1})')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        self._embed_fig(fig)

    def _res_plot_combined(self, df):
        fig, axes = plt.subplots(2, 3, figsize=(14, 8), tight_layout=True)

        self._ax_mu_rate(axes[0, 0], df)
        self._ax_ratio(axes[0, 1], df)
        self._ax_mu12(axes[0, 2], df)
        self._ax_hist(axes[1, 0], df)

        self._ax_rate_compare(axes[1, 1], df)
        self._ax_progress_compare(axes[1, 2], df)

        self._embed_fig(fig)

    def _res_save_png(self):
        if self._res_fig is None:
            messagebox.showwarning("ไม่มีกราฟ", "สร้างกราฟก่อน")
            return
        path = filedialog.asksaveasfilename(
            title="บันทึกกราฟ",
            defaultextension=".png",
            filetypes=[("PNG", "*.png"), ("All", "*.*")])
        if path:
            self._res_fig.savefig(path, dpi=300, bbox_inches='tight')
            self._set_status(f"บันทึกกราฟ: {os.path.basename(path)}")


