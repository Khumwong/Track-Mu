"""Tab 3 — Track: run the OCR tracker over the generated segments, with a
live preview and log panel."""

import os, json, threading
import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext
import ttkbootstrap as ttkb
import cv2
from PIL import Image, ImageTk

from .ocr_tracker import MultiROITracker, _EASYOCR


class TrackTabMixin:
    # ═══════════════════════════════════════════════════════════════════════════
    # Tab 3 — Track
    # ═══════════════════════════════════════════════════════════════════════════

    TW = 1040  # track canvas width
    TH = 630   # track canvas height

    def _build_tab3(self):
        f = self.tab3
        f.columnconfigure(0, weight=0)
        f.columnconfigure(1, weight=1)
        f.rowconfigure(0, weight=1)

        # ── Left: video preview ── (sticky="n" only — content is fixed-size,
        # don't stretch the dark background down to fill the whole row)
        left = tk.Frame(f, bg="#111")
        left.grid(row=0, column=0, sticky="n", padx=(6, 2), pady=6)

        self._track_canvas = tk.Canvas(
            left, width=self.TW, height=self.TH, bg="black")
        self._track_canvas.pack()
        self._track_canvas.create_text(
            self.TW // 2, self.TH // 2,
            text="Video preview\nจะแสดงขณะ tracking",
            fill="#555", font=("Helvetica", 13), justify=tk.CENTER,
            tags="placeholder")

        # ROI legend under canvas
        leg = tk.Frame(left, bg="#111")
        leg.pack(fill=tk.X, pady=2)
        legend_items = [
            ("plan", "#00cc00"), ("mu1_mu2", "#ff3333"),
            ("mu_rate", "#0000dd"), ("progress", "#cccc00"),
        ]
        for name, color in legend_items:
            tk.Label(leg, text=f"■ {name}", fg=color, bg="#111",
                     font=("Helvetica", 9)).pack(side=tk.LEFT, padx=6)

        # ── Right: controls ── (stacked vertically in a single column — the
        # video canvas already claims most of the window width, so two
        # side-by-side LabelFrames here don't reliably fit next to it)
        right = ttkb.Frame(f)
        right.grid(row=0, column=1, sticky="nsew", padx=(2, 6), pady=6)

        # Settings
        sf = ttkb.Labelframe(right, text="  ตั้งค่า  ", padding=(10, 6))
        sf.grid(row=0, column=0, sticky="ew", pady=(0, 6))
        ttkb.Label(sf, text="วิเคราะห์ทุก:").pack(side=tk.LEFT)
        self._track_interval = tk.IntVar(value=10)
        ttkb.Spinbox(sf, textvariable=self._track_interval,
                    from_=1, to=100, width=6).pack(side=tk.LEFT, padx=6)
        ttkb.Label(sf, text="frames", bootstyle="secondary").pack(side=tk.LEFT)

        ttkb.Label(sf, text="   เริ่มจาก segment:").pack(side=tk.LEFT)
        self._track_start_seg = tk.IntVar(value=1)
        ttkb.Spinbox(sf, textvariable=self._track_start_seg,
                    from_=1, to=99, width=4).pack(side=tk.LEFT, padx=6)

        rf = ttkb.Labelframe(right, text="  หมุนภาพพรีวิว (ไม่กระทบ OCR)  ", padding=(10, 4))
        rf.grid(row=1, column=0, sticky="ew", pady=(0, 6))
        self._track_rotation = tk.IntVar(value=0)
        self._track_rotation.trace_add("write", self._on_track_rotation_change)
        for a in [0, 90, 180, 270]:
            ttkb.Radiobutton(rf, text=f"{a}°", variable=self._track_rotation,
                             value=a).pack(side=tk.LEFT, padx=4)

        # Buttons
        bf = ttkb.Frame(right)
        bf.grid(row=2, column=0, sticky="ew", pady=4)
        self._track_run_btn = ttkb.Button(
            bf, text="▶  เริ่ม OCR Tracking", bootstyle="success", width=20,
            command=self._track_start)
        self._track_run_btn.pack(side=tk.LEFT, padx=(0, 6))
        ttkb.Button(bf, text="⏹  หยุด", bootstyle="danger", width=8,
                    command=self._track_stop).pack(side=tk.LEFT)

        # Progress
        pf = ttkb.Frame(right)
        pf.grid(row=3, column=0, sticky="ew", pady=4)
        self._track_prog_var = tk.DoubleVar(value=0)
        ttk.Progressbar(pf, variable=self._track_prog_var,
                        maximum=100).pack(side=tk.LEFT, fill=tk.X, expand=True)
        self._track_prog_lbl = ttkb.Label(pf, text="0 %", width=6)
        self._track_prog_lbl.pack(side=tk.LEFT, padx=4)

        # Log
        ttkb.Label(right, text="Log:", anchor=tk.W).grid(
            row=4, column=0, sticky="w")
        self._track_log = scrolledtext.ScrolledText(
            right, height=10, font=("Courier", 9), state=tk.DISABLED)
        self._track_log.grid(row=5, column=0, sticky="nsew")
        right.rowconfigure(5, weight=1)

    def _track_show_frame(self, frame_bgr):
        """Display an annotated BGR frame on the track canvas (main thread only)."""
        h, w = frame_bgr.shape[:2]
        scale = min(self.TW / w, self.TH / h)
        dw, dh = int(w * scale), int(h * scale)
        ox, oy = (self.TW - dw) // 2, (self.TH - dh) // 2
        small = cv2.resize(frame_bgr, (dw, dh))
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        self._track_photo = ImageTk.PhotoImage(Image.fromarray(rgb))
        self._track_canvas.delete("all")
        self._track_canvas.create_image(ox, oy, anchor=tk.NW,
                                        image=self._track_photo)

    def _track_log_msg(self, msg):
        self._track_log.config(state=tk.NORMAL)
        self._track_log.insert(tk.END, msg + "\n")
        self._track_log.see(tk.END)
        self._track_log.config(state=tk.DISABLED)

    def _track_set_progress(self, pct):
        self._track_prog_var.set(pct)
        self._track_prog_lbl.config(text=f"{pct:.0f} %")

    def _on_track_rotation_change(self, *_args):
        """Apply the preview-rotation choice immediately to a running
        tracker, so the user doesn't have to stop/restart tracking to see
        the effect of picking a different angle."""
        if self._tracker:
            self._tracker.display_rotation = self._track_rotation.get()

    def _track_start(self):
        if not _EASYOCR:
            messagebox.showerror("ไม่พบ easyocr",
                                 "กรุณาติดตั้ง:\n  pip install easyocr")
            return
        vp = self.video_path.get()
        if not vp or not os.path.exists(vp):
            messagebox.showwarning("ไม่มีวิดีโอ",
                                   "เลือกไฟล์วิดีโอใน Tab 1 ก่อน")
            return
        od = self.output_dir.get()
        seg_path = os.path.join(self._config_dir(), "segments.json")
        if not os.path.exists(seg_path):
            messagebox.showwarning("ไม่มี segments",
                                   "สร้าง segments ใน Tab 1: Setup ก่อน")
            return

        with open(seg_path) as fp:
            seg_data = json.load(fp)
        segments = seg_data["segments"]
        start_from = max(1, self._track_start_seg.get())
        segments = [s for s in segments if s["index"] >= start_from]
        if not segments:
            messagebox.showwarning("ไม่มี segment", f"ไม่มี segment ที่ index ≥ {start_from}")
            return

        self._track_log.config(state=tk.NORMAL)
        self._track_log.delete("1.0", tk.END)
        self._track_log.config(state=tk.DISABLED)
        self._track_set_progress(0)
        self._track_run_btn.config(state=tk.DISABLED)

        display_rotation = self._track_rotation.get()
        self._tracker = MultiROITracker(
            vp, od,
            log_fn=lambda m: None if self._closing else self.root.after(0, self._track_log_msg, m),
            progress_fn=lambda p: None if self._closing else self.root.after(0, self._track_set_progress, p),
            frame_fn=lambda f: None if self._closing else self.root.after(0, self._track_show_frame, f),
            display_rotation=display_rotation,
        )

        def worker():
            csv = self._tracker.run(
                segments, frame_interval=self._track_interval.get())

            def done():
                self._track_run_btn.config(state=tk.NORMAL)
                if csv:
                    self.csv_path.set(csv)
                    self._check_status()
                    self._set_status(f"Tracking เสร็จ → {os.path.basename(csv)}")
                    messagebox.showinfo(
                        "เสร็จแล้ว",
                        f"บันทึก CSV:\n{csv}\n\nไปที่ Tab 4 เพื่อดูกราฟ")
                else:
                    self._track_run_btn.config(state=tk.NORMAL)
                    self._set_status("Tracking เสร็จ (ไม่มีข้อมูล)")

            self.root.after(0, done)

        self._track_thread = threading.Thread(target=worker, daemon=True)
        self._track_thread.start()

    def _track_stop(self):
        if self._tracker:
            self._tracker.stop()
            self._track_log_msg("\n[หยุดโดยผู้ใช้]")
        self._track_run_btn.config(state=tk.NORMAL)

    # ═══════════════════════════════════════════════════════════════════════════
    # Tab 4 — Results
    # ═══════════════════════════════════════════════════════════════════════════

