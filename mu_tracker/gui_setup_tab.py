"""Tab 1 — Setup: video/output pickers, run-log-driven Segments generator,
and the status checklist."""

import os, json
import tkinter as tk
import ttkbootstrap as ttkb
from tkinter import messagebox, filedialog
import cv2

from .ocr_tracker import ROI_NAMES
from .run_log import load_run_log, get_video_start_time, build_segments_from_runlog


class SetupTabMixin:
    def _build_tab1(self):
        f = self.tab1
        ttkb.Label(f, text="MU Tracker — ตั้งค่าเริ่มต้น",
                   font=("Helvetica", 18, "bold")).pack(pady=24)

        # Video file
        vf = ttkb.Labelframe(f, text="  ไฟล์วิดีโอ  ", padding=(12, 8))
        vf.pack(fill=tk.X, padx=50, pady=6)
        ttkb.Entry(vf, textvariable=self.video_path, width=68,
                   font=("Helvetica", 11)).pack(side=tk.LEFT, padx=4)
        ttkb.Button(vf, text="Browse…", bootstyle="secondary",
                    command=self._browse_video).pack(side=tk.LEFT, padx=4)

        # Output dir
        od = ttkb.Labelframe(f, text="  โฟลเดอร์สำหรับ ROI / CSV  ", padding=(12, 8))
        od.pack(fill=tk.X, padx=50, pady=6)
        ttkb.Entry(od, textvariable=self.output_dir, width=68,
                   font=("Helvetica", 11)).pack(side=tk.LEFT, padx=4)
        ttkb.Button(od, text="Browse…", bootstyle="secondary",
                    command=self._browse_outdir).pack(side=tk.LEFT, padx=4)

        # Segments — auto-generated from DAQ run-log
        sf = ttkb.Labelframe(f, text="  Segments — สร้างอัตโนมัติจาก run-log  ", padding=(12, 8))
        sf.pack(fill=tk.X, padx=50, pady=6)
        ttkb.Label(sf,
                   text="โฟลเดอร์ session ที่มีโฟลเดอร์ย่อย log/ (run*.log) — local path หรือ\n"
                        "user@host:/path สำหรับ session บน server (อ่านผ่าน ssh — ใส่ SSH password "
                        "ด้านล่าง หรือเว้นว่างไว้ถ้าตั้ง SSH key แบบไม่ถาม password ไว้แล้ว)\n"
                        "Start/End ของแต่ละ run มาจากเนื้อไฟล์ .log (หัวข้อ \"=== Run Log ===\") ไม่ใช่ "
                        "จากชื่อไฟล์ .raw/.root (เลขตัวที่ 2 ในชื่อไฟล์นั้นเป็นแค่ marker +6 วิคงที่ตอน DAQ "
                        "handshake ไม่ใช่เวลาจบจริง) — แต่ละ segment กันชน ±padding วินาทีรอบ Start/End จริง — "
                        "run-log อาจมีของทั้งวัน ระบบจะคัดเฉพาะ run ที่อยู่ในช่วงเวลาของวิดีโอนี้ — "
                        "date/time ในผลลัพธ์มาจาก run-log โดยตรง ไม่ผ่าน OCR",
                   bootstyle="secondary", font=("Helvetica", 9),
                   justify=tk.LEFT).pack(anchor=tk.W, pady=(0, 8))

        rf = ttkb.Frame(sf)
        rf.pack(fill=tk.X, pady=2)
        ttkb.Entry(rf, textvariable=self.root_folder, width=52,
                   font=("Helvetica", 11)).pack(side=tk.LEFT, padx=4)
        ttkb.Button(rf, text="Browse…", bootstyle="secondary",
                    command=self._seg_browse_root).pack(side=tk.LEFT, padx=4)

        pwf = ttkb.Frame(sf)
        pwf.pack(fill=tk.X, pady=2)
        ttkb.Label(pwf, text="SSH password (ถ้าไม่ตั้ง key ไว้):").pack(side=tk.LEFT)
        ttkb.Entry(pwf, textvariable=self.root_password, show="*", width=24,
                   font=("Helvetica", 11)).pack(side=tk.LEFT, padx=6)
        ttkb.Label(pwf, text="เว้นว่างไว้ = ใช้ SSH key แบบเดิม", bootstyle="secondary",
                   font=("Helvetica", 9)).pack(side=tk.LEFT)

        pf = ttkb.Frame(sf)
        pf.pack(fill=tk.X, pady=6)
        ttkb.Label(pf, text="Padding ก่อนเริ่ม (วินาที):", font=("Helvetica", 11)).pack(side=tk.LEFT)
        ttkb.Entry(pf, textvariable=self._seg_pad_before_var, width=6,
                   font=("Helvetica", 11)).pack(side=tk.LEFT, padx=6)
        ttkb.Label(pf, text="  Padding หลังจบ (วินาที):", font=("Helvetica", 11)).pack(side=tk.LEFT)
        ttkb.Entry(pf, textvariable=self._seg_pad_after_var, width=6,
                   font=("Helvetica", 11)).pack(side=tk.LEFT, padx=6)
        ttkb.Button(pf, text="⚙  สร้าง Segments จาก run-log", bootstyle="primary",
                    command=self._seg_generate).pack(side=tk.LEFT, padx=12)

        self._seg_listbox = tk.Listbox(sf, font=("Helvetica", 10), height=5,
                                       relief=tk.FLAT, borderwidth=1,
                                       highlightthickness=1, highlightbackground="#ced4da")
        self._seg_listbox.pack(fill=tk.X, expand=True, pady=(6, 0))
        self._seg_refresh_list()

        # Status checklist
        cf = ttkb.Labelframe(f, text="  สถานะ  ", padding=(12, 8))
        cf.pack(fill=tk.X, padx=50, pady=10)
        self._step_labels = {}
        for key, text in [
            ("roi",      "ROI files  (*_roi.txt ครบ 4 ไฟล์)"),
            ("segments", "Segments   (segments.json)"),
            ("csv",      "CSV ข้อมูล  (outputs/…)"),
        ]:
            row = ttkb.Frame(cf)
            row.pack(anchor=tk.W, pady=3)
            lbl = ttkb.Label(row, text="○  " + text, font=("Helvetica", 12),
                             bootstyle="secondary")
            lbl.pack(side=tk.LEFT)
            self._step_labels[key] = lbl

        ttkb.Button(f, text="ตรวจสอบสถานะ", bootstyle="secondary-outline",
                    command=self._check_status).pack(pady=10)

        ttkb.Label(f, text="Workflow:  Setup (รวม Segments)  →  ROI  →  Track  →  Results",
                   font=("Helvetica", 10), bootstyle="secondary").pack(pady=6)

    def _browse_video(self):
        path = filedialog.askopenfilename(
            title="เลือกไฟล์วิดีโอ",
            filetypes=[("Video", "*.mp4 *.mov *.MOV *.avi *.mkv"), ("All", "*.*")])
        if path:
            self.video_path.set(path)
            self._check_status()

    def _browse_outdir(self):
        path = filedialog.askdirectory(title="เลือกโฟลเดอร์ output")
        if path:
            self.output_dir.set(path)
            self._check_status()

    def _check_status(self):
        od = self.output_dir.get()
        cd = self._config_dir()

        roi_ok = all(
            os.path.exists(os.path.join(cd, f"{n}_roi.txt")) for n in ROI_NAMES)
        seg_ok = os.path.exists(os.path.join(cd, "segments.json"))

        csv_found = None
        out_base = os.path.join(od, "outputs")
        if os.path.exists(out_base):
            for sub in os.listdir(out_base):
                subdir = os.path.join(out_base, sub)
                if os.path.isdir(subdir):
                    csvs = sorted(f for f in os.listdir(subdir) if f.endswith('.csv'))
                    if csvs:
                        csv_found = os.path.join(subdir, csvs[-1])
        csv_ok = csv_found is not None

        for key, ok, path in [
            ("roi",      roi_ok,  None),
            ("segments", seg_ok,  None),
            ("csv",      csv_ok,  csv_found),
        ]:
            lbl = self._step_labels[key]
            name = lbl.cget("text")[3:]
            lbl.config(text=("✓  " if ok else "○  ") + name,
                       bootstyle=("success" if ok else "secondary"))

        if csv_ok and csv_found:
            self.csv_path.set(csv_found)

        vname = os.path.basename(self.video_path.get()) or "—"
        self._set_status(f"วิดีโอ: {vname}  |  output: {od}")

    # ═══════════════════════════════════════════════════════════════════════════
    # Tab 2 — ROI
    # ═══════════════════════════════════════════════════════════════════════════


    def _seg_browse_root(self):
        path = filedialog.askdirectory(title="เลือกโฟลเดอร์ session (มี log/ อยู่ข้างใน)")
        if path:
            self.root_folder.set(path)

    def _seg_refresh_list(self):
        """Show whatever segments.json currently exists (read-only preview)."""
        self._seg_listbox.delete(0, tk.END)
        seg_path = os.path.join(self._config_dir(), "segments.json")
        if not os.path.exists(seg_path):
            return
        try:
            with open(seg_path) as fp:
                data = json.load(fp)
            for s in data.get("segments", []):
                self._seg_listbox.insert(
                    tk.END,
                    f"  {s['index']:>3}.  {s.get('start_time') or '?'} → {s.get('end_time') or '?'}"
                    f"   (frame {s['start_frame']}–{s['end_frame']}, {s.get('date') or 'manual'})")
        except Exception:
            pass

    def _seg_generate(self):
        vp = self.video_path.get()
        if not vp or not os.path.exists(vp):
            messagebox.showwarning("ไม่มีวิดีโอ", "เลือกไฟล์วิดีโอด้านบนก่อน")
            return
        root_folder = self.root_folder.get()
        if not root_folder:
            messagebox.showwarning(
                "ไม่พบโฟลเดอร์ log/",
                "ระบุโฟลเดอร์ session ที่มีโฟลเดอร์ย่อย log/ ก่อน "
                "(local path หรือ user@host:/path สำหรับ session บน server)")
            return
        run_dir = os.path.join(root_folder, "log")
        try:
            pad_before = float(self._seg_pad_before_var.get())
        except ValueError:
            pad_before = 10.0
        try:
            pad_after = float(self._seg_pad_after_var.get())
        except ValueError:
            pad_after = 10.0

        try:
            runs = load_run_log(run_dir, password=self.root_password.get() or None)
        except RuntimeError as e:
            messagebox.showerror("อ่านโฟลเดอร์ run-log ไม่สำเร็จ", str(e))
            return
        if not runs:
            messagebox.showwarning("ไม่มี run", f"ไม่พบไฟล์ run*.log ที่ parse ได้ใน {run_dir}")
            return

        try:
            video_start = get_video_start_time(vp)
        except Exception as e:
            messagebox.showerror("อ่าน creation_time ไม่ได้",
                                 f"ffprobe อ่าน metadata ของวิดีโอไม่สำเร็จ:\n{e}")
            return

        cap = cv2.VideoCapture(vp)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()

        segments = build_segments_from_runlog(
            runs, video_start, fps, total_frames, pad_before, pad_after)
        if not segments:
            messagebox.showwarning(
                "ไม่มี run ในช่วงวิดีโอนี้",
                f"พบ {len(runs)} run ใน run-log แต่ไม่มีอันไหนตรงกับช่วงเวลาของวิดีโอนี้เลย "
                "(run-log อาจมีของทั้งวัน ขณะที่วิดีโอนี้ครอบคลุมแค่บางช่วง) "
                "ลองตรวจสอบว่าเลือกวิดีโอ/โฟลเดอร์ session ถูกคู่กันหรือไม่")
            return

        path = os.path.join(self._config_dir(), "segments.json")
        data = {
            "video": vp,
            "fps": fps,
            "rotation": 180,
            "root_folder": root_folder,
            "segments": segments,
        }
        with open(path, "w") as fp:
            json.dump(data, fp, indent=2)

        self._seg_refresh_list()
        messagebox.showinfo(
            "สร้างสำเร็จ",
            f"พบ {len(runs)} run ใน run-log ทั้งหมด — {len(segments)} run "
            f"อยู่ในช่วงเวลาของวิดีโอนี้ → บันทึก {len(segments)} segments\n{path}")
        self._check_status()
        self._set_status(f"สร้าง {len(segments)} segments จาก run-log")
