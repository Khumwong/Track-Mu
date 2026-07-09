"""Main application window: shared state, notebook/tab wiring, and the
top-level lifecycle (open/close). The 4 tabs themselves are mixed in from
gui_setup_tab / gui_roi_tab / gui_track_tab / gui_results_tab — each mixin
owns its tab's _build_tabN() plus all of that tab's handler methods, and
they all operate on the shared state this class sets up in __init__."""

import os
import tkinter as tk
from tkinter import ttk
import ttkbootstrap as ttkb

from .ocr_tracker import ROI_NAMES
from .env_config import load_env_defaults
from .gui_setup_tab import SetupTabMixin
from .gui_roi_tab import RoiTabMixin
from .gui_track_tab import TrackTabMixin
from .gui_results_tab import ResultsTabMixin


class MUTrackerApp(SetupTabMixin, RoiTabMixin, TrackTabMixin, ResultsTabMixin):
    CW = 920   # ROI canvas width
    CH = 550   # ROI canvas height

    def __init__(self, root):
        self.root = root
        self.root.title("MU Tracker — Unified GUI")
        self.root.minsize(1500, 820)

        # ── Shared state ──
        self.video_path = tk.StringVar()
        self.output_dir = tk.StringVar(value=os.getcwd())
        self.rois = {n: [] for n in ROI_NAMES}
        self.csv_path = tk.StringVar()

        # ── ROI tab state ──
        self._roi_cap = None
        self._roi_total = 1
        self._roi_fps = 30.0
        self._roi_frame_num = 0
        self._roi_frame_bgr = None
        self._roi_rotation = 0
        self._roi_current = "plan"
        self._roi_points = []
        self._roi_scale = 1.0
        self._roi_ox = self._roi_oy = 0
        self._roi_photo = None

        # ── Segments tab state ──
        # Default SSH host/path (if any) comes from a gitignored .env file
        # (see .env.example) — keeps site-specific server details out of
        # source control.
        _env = load_env_defaults()
        _ssh_host = _env.get("MU_TRACKER_SSH_HOST", "")
        _ssh_path = _env.get("MU_TRACKER_SSH_PATH", "")
        _default_root = f"{_ssh_host}:{_ssh_path}" if _ssh_host and _ssh_path else ""
        self.root_folder = tk.StringVar(value=_default_root)
        self.root_password = tk.StringVar()  # kept in memory only, never saved to disk
        self._seg_pad_before_var = tk.StringVar(value="10")
        self._seg_pad_after_var = tk.StringVar(value="10")

        # ── Track tab state ──
        self._tracker = None
        self._track_thread = None
        self._track_photo = None

        # ── Results tab state ──
        self._res_df = None
        self._res_fig = None

        self._closing = False
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self._build_ui()

    def _on_close(self):
        self._closing = True
        if self._tracker:
            self._tracker.stop()
        if self._track_thread and self._track_thread.is_alive():
            self._track_thread.join(timeout=3.0)
        self.root.destroy()

    # ── Top-level layout ──────────────────────────────────────────────────────

    def _build_ui(self):
        self.nb = ttk.Notebook(self.root)
        self.nb.pack(fill=tk.BOTH, expand=True)

        self.tab1 = ttkb.Frame(self.nb)
        self.tab2 = ttkb.Frame(self.nb)
        self.tab3 = ttkb.Frame(self.nb)
        self.tab4 = ttkb.Frame(self.nb)

        self.nb.add(self.tab1, text="  1. Setup  ")
        self.nb.add(self.tab2, text="  2. ROI  ")
        self.nb.add(self.tab3, text="  3. Track  ")
        self.nb.add(self.tab4, text="  4. Results  ")

        self._build_tab1()
        self._build_tab2()
        self._build_tab3()
        self._build_tab4()

        self.nb.bind("<<NotebookTabChanged>>", self._on_tab_change)

        self._status = tk.StringVar(value="พร้อม — เริ่มที่ Tab 1: Setup")
        tk.Label(self.root, textvariable=self._status, anchor=tk.W,
                 relief=tk.SUNKEN, font=("Helvetica", 10),
                 padx=6).pack(fill=tk.X, side=tk.BOTTOM)

    def _set_status(self, msg):
        self._status.set(msg)

    def _config_dir(self):
        """Folder for ROI coordinate files + segments.json, kept separate
        from output_dir/outputs/ (tracked CSVs) so output_dir itself doesn't
        fill up with loose config files."""
        path = os.path.join(self.output_dir.get(), "config")
        os.makedirs(path, exist_ok=True)
        return path

    def _on_tab_change(self, _event):
        idx = self.nb.index(self.nb.select())
        if idx == 1:
            self._roi_open_video()
        else:
            if self._roi_cap:
                self._roi_cap.release()
                self._roi_cap = None
            if idx == 0:
                self._seg_refresh_list()
