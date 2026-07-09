"""Tab 2 — ROI: video frame viewer, 4 ROI-box drawing, jump-to-segment
navigation, and the manual "mini scrubber" fallback for marking segments by
hand when there's no run-log to generate them from."""

import os, re, json
import tkinter as tk
from tkinter import ttk, messagebox
import ttkbootstrap as ttkb
import cv2
import numpy as np
from PIL import Image, ImageTk

from .ocr_tracker import ROI_NAMES, ROI_BGR, ROI_TK


class RoiTabMixin:
    def _build_tab2(self):
        f = self.tab2

        # Navigation
        nav = ttkb.Frame(f, padding=(0, 3))
        nav.pack(fill=tk.X, padx=6)
        ttkb.Label(nav, text="Frame:").pack(side=tk.LEFT)
        self._roi_frame_var = tk.StringVar(value="0")
        e = ttkb.Entry(nav, textvariable=self._roi_frame_var, width=8)
        e.pack(side=tk.LEFT, padx=2)
        e.bind("<Return>", lambda _: self._roi_go_frame())
        ttkb.Button(nav, text="Go", bootstyle="secondary",
                    command=self._roi_go_frame).pack(side=tk.LEFT, padx=2)
        ttkb.Label(nav, text=" ").pack(side=tk.LEFT)
        for lbl, d in [("−1000",-1000),("−100",-100),("−10",-10),("−1",-1),
                        ("+1",1),("+10",10),("+100",100),("+1000",1000)]:
            ttkb.Button(nav, text=lbl, width=5, bootstyle="secondary-outline",
                        command=lambda dd=d: self._roi_step(dd)).pack(side=tk.LEFT, padx=1)
        self._roi_total_lbl = ttkb.Label(nav, text="/ ? frames")
        self._roi_total_lbl.pack(side=tk.LEFT, padx=6)

        # Jump to segment (from segments.json) — lets you eyeball any
        # segment's boundary frames without switching back to Tab 1 to read
        # the frame numbers off the list there.
        segnav = ttkb.Frame(f, padding=(0, 2))
        segnav.pack(fill=tk.X, padx=6)
        ttkb.Label(segnav, text="Segment:").pack(side=tk.LEFT)
        ttkb.Button(segnav, text="◀", width=2, bootstyle="secondary-outline",
                    command=lambda: self._roi_step_segment(-1)).pack(side=tk.LEFT, padx=(4, 0))
        self._roi_seg_var = tk.StringVar()
        self._roi_seg_combo = ttk.Combobox(
            segnav, textvariable=self._roi_seg_var, state="readonly", width=44)
        self._roi_seg_combo.pack(side=tk.LEFT, padx=2)
        self._roi_seg_combo.bind("<<ComboboxSelected>>",
                                 lambda _e: self._roi_jump_segment("start"))
        ttkb.Button(segnav, text="▶", width=2, bootstyle="secondary-outline",
                    command=lambda: self._roi_step_segment(1)).pack(side=tk.LEFT, padx=(0, 6))
        ttkb.Button(segnav, text="ไปต้น segment", bootstyle="secondary",
                    command=lambda: self._roi_jump_segment("start")).pack(side=tk.LEFT, padx=4)
        ttkb.Button(segnav, text="ไปท้าย segment", bootstyle="secondary",
                    command=lambda: self._roi_jump_segment("end")).pack(side=tk.LEFT, padx=4)
        self._roi_segments = []

        # Manual segment marking — fallback for when there's no run-log
        # (server unreachable, or a video with no matching log at all).
        # Just marks the two frame numbers you're already looking at here;
        # no video/date/time bookkeeping like the old scrubber had. Adds to
        # whatever's already in segments.json — running "สร้าง Segments จาก
        # run-log" in Tab 1 will overwrite these, so don't mix the two.
        manseg = ttkb.Labelframe(f, text="  Segment ด้วยมือ (เผื่อไม่มี log)  ", padding=(8, 4))
        manseg.pack(fill=tk.X, padx=6, pady=2)
        self._roi_mark_start_btn = ttkb.Button(
            manseg, text="▶ Mark Start", bootstyle="info", command=self._roi_mark_start)
        self._roi_mark_start_btn.pack(side=tk.LEFT, padx=4)
        self._roi_mark_end_btn = ttkb.Button(
            manseg, text="■ Mark End", bootstyle="info", state=tk.DISABLED, command=self._roi_mark_end)
        self._roi_mark_end_btn.pack(side=tk.LEFT, padx=4)
        ttkb.Button(manseg, text="ลบ segment ล่าสุด", bootstyle="danger-outline",
                    command=self._roi_remove_last_segment).pack(side=tk.LEFT, padx=4)
        self._roi_mark_status = tk.StringVar(value="")
        ttkb.Label(manseg, textvariable=self._roi_mark_status,
                   bootstyle="info").pack(side=tk.LEFT, padx=8)
        self._roi_pending_start = None

        # Rotation
        rot = ttkb.Frame(f, padding=(0, 2))
        rot.pack(fill=tk.X, padx=6)
        ttkb.Label(rot, text="หมุน:").pack(side=tk.LEFT)
        self._roi_rot_var = tk.IntVar(value=0)
        for a in [0, 90, 180, 270]:
            ttkb.Radiobutton(rot, text=f"{a}°", variable=self._roi_rot_var, value=a,
                             command=self._roi_apply_rot).pack(side=tk.LEFT, padx=5)

        # Canvas — plain tk.Canvas: no ttk equivalent, and the black
        # background is the video letterbox, not something themed.
        self._roi_canvas = tk.Canvas(
            f, width=self.CW, height=self.CH, bg="black", cursor="crosshair",
            highlightthickness=0)
        self._roi_canvas.pack(padx=6, pady=2)
        self._roi_canvas.bind("<Button-1>", self._roi_click)
        self._roi_canvas.bind("<Button-3>", self._roi_undo)

        # ROI selector — kept as plain tk.Button (not ttk): the selected
        # button is highlighted with the exact ROI overlay color (ROI_TK),
        # which needs direct bg/fg control that ttk styles don't give per-instance.
        rf = ttkb.Labelframe(f, text="ROI ที่กำลังวาด", padding=(0, 3))
        rf.pack(fill=tk.X, padx=6, pady=2)
        self._roi_btns = {}
        self._roi_btn_default_bg = None
        for name in ROI_NAMES:
            btn = tk.Button(rf, text=name, width=11,
                            command=lambda n=name: self._roi_select(n))
            btn.pack(side=tk.LEFT, padx=5)
            self._roi_btns[name] = btn
            if self._roi_btn_default_bg is None:
                self._roi_btn_default_bg = btn.cget('bg')

        # Actions
        act = ttkb.Frame(f, padding=(0, 3))
        act.pack(fill=tk.X, padx=6)
        ttkb.Button(act, text="ล้าง ROI นี้", bootstyle="secondary",
                    command=self._roi_clear).pack(side=tk.LEFT, padx=4)
        ttkb.Button(act, text="โหลด ROI ที่บันทึกไว้", bootstyle="secondary",
                    command=self._roi_load_files).pack(side=tk.LEFT, padx=4)
        ttkb.Button(act, text="บันทึก ROI ทั้งหมด", bootstyle="success",
                    command=self._roi_save).pack(side=tk.RIGHT, padx=8)

        # Status bar
        self._roi_status = tk.StringVar()
        tk.Label(f, textvariable=self._roi_status, anchor=tk.W,
                 relief=tk.SUNKEN, font=("Helvetica", 10),
                 padx=4).pack(fill=tk.X, side=tk.BOTTOM)

        self._roi_select("plan")

    # ── ROI: video ────────────────────────────────────────────────────────────

    def _roi_open_video(self):
        vp = self.video_path.get()
        if not vp or not os.path.exists(vp):
            return
        if self._roi_cap:
            self._roi_cap.release()
        self._roi_cap = cv2.VideoCapture(vp)
        self._roi_total = int(self._roi_cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self._roi_fps = self._roi_cap.get(cv2.CAP_PROP_FPS) or 30.0
        self._roi_total_lbl.config(text=f"/ {self._roi_total - 1} frames")
        self._roi_load_files()
        self._roi_load_segments()
        self._roi_load_frame(0)

    def _roi_load_segments(self):
        """Populate the Segment combobox from segments.json, if it exists."""
        self._roi_segments = []
        seg_path = os.path.join(self._config_dir(), "segments.json")
        if os.path.exists(seg_path):
            try:
                with open(seg_path) as fp:
                    self._roi_segments = json.load(fp).get("segments", [])
            except Exception:
                self._roi_segments = []
        self._roi_seg_combo["values"] = [
            f"{s['index']}: {s.get('start_time') or '?'} → {s.get('end_time') or '?'}"
            f"  (frame {s['start_frame']}–{s['end_frame']}, {s.get('date') or 'manual'})"
            for s in self._roi_segments
        ]
        if self._roi_segments:
            self._roi_seg_combo.current(0)

    def _roi_jump_segment(self, which):
        idx = self._roi_seg_combo.current()
        if idx < 0 or idx >= len(self._roi_segments):
            return
        seg = self._roi_segments[idx]
        self._roi_load_frame(seg['start_frame'] if which == "start" else seg['end_frame'])

    def _roi_step_segment(self, d):
        if not self._roi_segments:
            return
        idx = self._roi_seg_combo.current()
        idx = max(0, min(len(self._roi_segments) - 1, (idx if idx >= 0 else 0) + d))
        self._roi_seg_combo.current(idx)
        self._roi_jump_segment("start")

    def _roi_segments_file_path(self):
        return os.path.join(self._config_dir(), "segments.json")

    def _roi_read_segments_file(self):
        """Return the full segments.json dict, or a fresh skeleton if none exists yet."""
        path = self._roi_segments_file_path()
        if os.path.exists(path):
            try:
                with open(path) as fp:
                    return json.load(fp)
            except Exception:
                pass
        return {"video": self.video_path.get(), "fps": self._roi_fps,
                "rotation": 180, "segments": []}

    def _roi_mark_start(self):
        self._roi_pending_start = self._roi_frame_num
        self._roi_mark_status.set(f"Start: frame {self._roi_frame_num} — เลื่อนไปจุดจบแล้วกด Mark End")
        self._roi_mark_end_btn.config(state=tk.NORMAL)

    def _roi_mark_end(self):
        if self._roi_pending_start is None:
            return
        end_frame = self._roi_frame_num
        if end_frame <= self._roi_pending_start:
            messagebox.showwarning("ผิดพลาด", "End ต้องอยู่หลัง Start")
            return
        data = self._roi_read_segments_file()

        overlaps = [s for s in data["segments"]
                    if self._roi_pending_start <= s['end_frame'] and end_frame >= s['start_frame']]
        if overlaps:
            names = ", ".join(
                f"#{s['index']} (frame {s['start_frame']}–{s['end_frame']})" for s in overlaps)
            if not messagebox.askyesno(
                    "Segment ซ้อนทับ",
                    f"ช่วง frame {self._roi_pending_start}–{end_frame} ทับกับ segment ที่มีอยู่แล้ว:\n"
                    f"{names}\n\nยืนยันจะเพิ่มซ้อนทับไหม? (กด No แล้วปรับจุด Start/End ใหม่ได้)"):
                return

        idx = len(data["segments"]) + 1
        data["segments"].append({
            "index": idx,
            "start_frame": self._roi_pending_start, "end_frame": end_frame,
            "true_start_frame": self._roi_pending_start, "true_end_frame": end_frame,
            "start_time": None, "end_time": None, "date": None,
            "run_file": None, "manual": True,
        })
        with open(self._roi_segments_file_path(), "w") as fp:
            json.dump(data, fp, indent=2)

        self._roi_mark_status.set(
            f"เพิ่ม segment {idx} แล้ว (frame {self._roi_pending_start}–{end_frame})")
        self._roi_pending_start = None
        self._roi_mark_end_btn.config(state=tk.DISABLED)
        self._roi_load_segments()
        self._check_status()

    def _roi_remove_last_segment(self):
        data = self._roi_read_segments_file()
        if not data["segments"]:
            return
        data["segments"].pop()
        with open(self._roi_segments_file_path(), "w") as fp:
            json.dump(data, fp, indent=2)
        self._roi_mark_status.set("ลบ segment ล่าสุดแล้ว")
        self._roi_load_segments()
        self._check_status()

    def _roi_load_frame(self, n):
        if not self._roi_cap:
            return
        n = max(0, min(n, self._roi_total - 1))
        self._roi_frame_num = n
        self._roi_cap.set(cv2.CAP_PROP_POS_FRAMES, n)
        ret, frame = self._roi_cap.read()
        if ret:
            self._roi_frame_bgr = frame
            self._roi_frame_var.set(str(n))
            self._roi_points = []
            self._roi_render()

    def _roi_go_frame(self):
        try:
            self._roi_load_frame(int(self._roi_frame_var.get()))
        except ValueError:
            pass

    def _roi_step(self, d):
        self._roi_load_frame(self._roi_frame_num + d)

    def _roi_apply_rot(self):
        self._roi_rotation = self._roi_rot_var.get()
        self._roi_points = []
        self._roi_render()

    def _roi_get_rotated(self):
        if self._roi_frame_bgr is None:
            return None
        f = self._roi_frame_bgr.copy()
        r = self._roi_rotation
        if r == 90:
            return cv2.rotate(f, cv2.ROTATE_90_CLOCKWISE)
        if r == 180:
            return cv2.rotate(f, cv2.ROTATE_180)
        if r == 270:
            return cv2.rotate(f, cv2.ROTATE_90_COUNTERCLOCKWISE)
        return f

    def _roi_render(self):
        frame = self._roi_get_rotated()
        if frame is None:
            return
        h, w = frame.shape[:2]
        self._roi_scale = min(self.CW / w, self.CH / h)
        dw = int(w * self._roi_scale)
        dh = int(h * self._roi_scale)
        self._roi_ox = (self.CW - dw) // 2
        self._roi_oy = (self.CH - dh) // 2

        for name, pts in self.rois.items():
            if len(pts) == 4:
                color = ROI_BGR[name]
                arr = np.array(pts, np.int32)
                cv2.polylines(frame, [arr.reshape(-1, 1, 2)], True, color, 2)
                cx, cy = int(arr[:, 0].mean()), int(arr[:, 1].mean())
                cv2.putText(frame, name, (cx - 30, cy),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        cc = ROI_BGR[self._roi_current]
        for pt in self._roi_points:
            cv2.circle(frame, pt, 6, cc, -1)
        for i in range(1, len(self._roi_points)):
            cv2.line(frame, self._roi_points[i-1], self._roi_points[i], cc, 2)
        if len(self._roi_points) == 4:
            cv2.line(frame, self._roi_points[-1], self._roi_points[0], cc, 2)

        small = cv2.resize(frame, (dw, dh))
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        self._roi_photo = ImageTk.PhotoImage(Image.fromarray(rgb))
        self._roi_canvas.delete("all")
        self._roi_canvas.create_image(
            self._roi_ox, self._roi_oy, anchor=tk.NW, image=self._roi_photo)
        self._roi_update_status()

    def _roi_c2i(self, cx, cy):
        return (int((cx - self._roi_ox) / self._roi_scale),
                int((cy - self._roi_oy) / self._roi_scale))

    def _roi_click(self, event):
        ix, iy = self._roi_c2i(event.x, event.y)
        frame = self._roi_get_rotated()
        if frame is None:
            return
        h, w = frame.shape[:2]
        if not (0 <= ix < w and 0 <= iy < h):
            return
        self._roi_points.append((ix, iy))
        if len(self._roi_points) == 4:
            self.rois[self._roi_current] = self._roi_points.copy()
            self._roi_points = []
        self._roi_render()

    def _roi_undo(self, _event=None):
        if self._roi_points:
            self._roi_points.pop()
            self._roi_render()

    def _roi_select(self, name):
        self._roi_current = name
        self._roi_points = []
        for n, btn in self._roi_btns.items():
            if n == name:
                btn.config(bg=ROI_TK[n], fg="white", relief=tk.SUNKEN)
            else:
                btn.config(bg=self._roi_btn_default_bg, fg="black", relief=tk.RAISED)
        self._roi_update_status()

    def _roi_clear(self):
        self._roi_points = []
        self.rois[self._roi_current] = []
        self._roi_render()

    def _roi_update_status(self):
        saved = [n for n, p in self.rois.items() if len(p) == 4]
        self._roi_status.set(
            f"  ROI: {self._roi_current}  |  จุด: {len(self._roi_points)}/4  |  "
            f"วาดแล้ว: {', '.join(saved) if saved else '—'}  |  "
            f"Frame {self._roi_frame_num}")

    def _roi_load_files(self):
        cd = self._config_dir()
        loaded = []
        for name in ROI_NAMES:
            path = os.path.join(cd, f"{name}_roi.txt")
            if not os.path.exists(path):
                continue
            coords = []
            with open(path) as fp:
                for line in fp:
                    if "Point" in line:
                        nums = re.findall(r'\d+', line)
                        if len(nums) >= 2:
                            coords.append((int(nums[-2]), int(nums[-1])))
            if len(coords) == 4:
                self.rois[name] = coords
                loaded.append(name)
        if loaded:
            self._roi_render()

    def _roi_save(self):
        saved = [n for n, p in self.rois.items() if len(p) == 4]
        if not saved:
            messagebox.showwarning("ยังไม่มี ROI", "วาด ROI อย่างน้อย 1 อันก่อน")
            return
        cd = self._config_dir()
        for name in saved:
            path = os.path.join(cd, f"{name}_roi.txt")
            with open(path, "w") as fp:
                fp.write("ROI Points:\n")
                for i, (x, y) in enumerate(self.rois[name]):
                    fp.write(f"Point {i+1}: {x}, {y}\n")
                fp.write("\nTotal points: 4\n")
        messagebox.showinfo("บันทึกสำเร็จ",
                            f"บันทึก {len(saved)} ROI:\n" + "\n".join(saved))
        self._check_status()
        self._set_status(f"บันทึก ROI: {', '.join(saved)}")

    # ── Segments — auto-generated from DAQ run-log (widgets live in Tab 1) ──────

