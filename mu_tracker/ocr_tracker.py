"""OCR tracker (MultiROITracker) and shared post-processing math.

Reads plan/MU1/MU2/rate/progress values per frame via EasyOCR, and the zone
(beam/hold/kill) detection used by the Results tab's zone chart.
"""

import os, re
from datetime import datetime, timedelta
import cv2
import numpy as np
import pandas as pd

try:
    import easyocr
    _EASYOCR = True
except ImportError:
    _EASYOCR = False

# ── Constants ──────────────────────────────────────────────────────────────────

# ── Constants ──────────────────────────────────────────────────────────────────

ROI_NAMES = ["plan", "mu1_mu2", "mu_rate", "progress"]
ROI_BGR = {
    "plan": (0, 255, 0), "mu1_mu2": (0, 0, 255),
    "mu_rate": (255, 128, 0), "progress": (255, 0, 255),
}
ROI_TK = {
    "plan": "#00cc00", "mu1_mu2": "#ff3333",
    "mu_rate": "#ff8800", "progress": "#cc00cc",
}
ZONE_LABELS = {
    'beam': 'Data Taking Phase',
    'hold': 'Hold Beam Phase',
    'kill': 'Beam Termination Phase',
}
ZONE_COLORS = {'beam': 'lightblue', 'hold': 'lightyellow', 'kill': 'lightcoral'}

# ── Shared post-processing math (used by both live tracking and CSV reload) ────

def compute_progress_calc(df, group_col=None):
    """progress_calc = mu1 / plan1 * 100, with plan1 gaps filled (forward then
    backward — plan1 is constant within a run, so this recovers rows OCR'd
    before/after the frame that actually read it). If group_col is given,
    filling happens independently per group so it can't leak across segments
    in a combined multi-segment dataframe."""
    if 'plan1' not in df.columns:
        return pd.Series(np.nan, index=df.index)
    progress = pd.Series(np.nan, index=df.index)
    groups = df.groupby(group_col) if group_col and group_col in df.columns else [(None, df)]
    for _, g in groups:
        if not g['plan1'].notna().any():
            continue
        plan_filled = g['plan1'].ffill().bfill()
        mask = plan_filled.notna() & (plan_filled > 0) & g['mu1'].notna()
        progress.loc[g.index] = np.where(mask, (g['mu1'] / plan_filled * 100).round(3), np.nan)
    return progress


def compute_mu_rate_calc(df, fps, group_col=None):
    """Frame-to-frame MU rate (MU/min) from mu1, NaN during holds (delta_mu<=0),
    smoothed with a 3-point rolling mean. Computed independently per group if
    group_col is given, so segment boundaries in a combined dataframe don't
    produce a bogus rate spike between two unrelated runs."""
    rate = pd.Series(np.nan, index=df.index)
    groups = df.groupby(group_col) if group_col and group_col in df.columns else [(None, df)]
    for _, g in groups:
        idx = g.index[g['mu1'].notna()].tolist()
        if len(idx) < 2:
            continue
        mu1s = df.loc[idx, 'mu1'].values
        frames = df.loc[idx, 'frame'].values
        rates = [np.nan] * len(idx)
        for i in range(1, len(idx)):
            d_mu = float(mu1s[i] - mu1s[i - 1])
            d_min = float(frames[i] - frames[i - 1]) / fps / 60
            if d_min > 0 and d_mu > 0:
                rates[i] = d_mu / d_min
        smoothed = pd.Series(rates, index=idx).rolling(3, min_periods=1).mean().round(1)
        rate.loc[idx] = smoothed
    return rate



# ── OCR Tracker ────────────────────────────────────────────────────────────────

# ── OCR Tracker ────────────────────────────────────────────────────────────────

class MultiROITracker:
    """OCR tracker — designed to run in a background thread."""

    def __init__(self, video_path, output_dir, log_fn=None, progress_fn=None,
                 frame_fn=None, display_rotation=180):
        self.video_path = video_path
        self.output_dir = output_dir
        self.log = log_fn or print
        self.set_progress = progress_fn or (lambda p: None)
        self.show_frame = frame_fn  # callback(frame_bgr) — optional
        self.display_rotation = display_rotation  # rotation for GUI preview only
        self.reader = None
        self.last_progress = None
        self.last_mu1 = self.last_mu2 = None
        self._stop = False

        vname = os.path.splitext(os.path.basename(video_path))[0]
        self.csv_folder = os.path.join(output_dir, "outputs", vname)
        os.makedirs(self.csv_folder, exist_ok=True)

        self.plan_roi     = self._load_roi("plan_roi.txt")
        self.mu1_mu2_roi  = self._load_roi("mu1_mu2_roi.txt")
        self.mu_rate_roi  = self._load_roi("mu_rate_roi.txt")
        self.progress_roi = self._load_roi("progress_roi.txt")

    def stop(self):
        self._stop = True

    def _load_roi(self, fname):
        coords = []
        try:
            with open(os.path.join(self.output_dir, "config", fname)) as f:
                for line in f:
                    if "Point" in line:
                        nums = re.findall(r'\d+', line)
                        if len(nums) >= 2:
                            coords.append((int(nums[-2]), int(nums[-1])))
        except FileNotFoundError:
            pass
        return coords

    def _bbox(self, coords):
        if len(coords) < 2:
            return None
        xs, ys = [p[0] for p in coords], [p[1] for p in coords]
        return min(xs), min(ys), max(xs), max(ys)

    def _ocr(self, frame, coords, two=False):
        bbox = self._bbox(coords)
        if not bbox:
            return (None, None) if two else None
        x1, y1, x2, y2 = bbox
        roi = cv2.rotate(frame, cv2.ROTATE_180)[y1:y2, x1:x2]
        try:
            res = self.reader.readtext(roi)
            if two:
                return (res[0][1] if len(res) >= 1 else None,
                        res[1][1] if len(res) >= 2 else None)
            return res[0][1] if res else None
        except Exception as e:
            self.log(f"  OCR error: {e}")
            return (None, None) if two else None

    def _clean_plan(self, raw):
        if not raw:
            return None
        try:
            d = re.sub(r'[^\d.]', '', raw)
            n = float(d)
            if 1000 <= n <= 99999:
                return n
            if n > 1000000:
                s = str(int(n))
                if len(s) >= 7:
                    c = float(s[:2] + s[2:5] + '.' + s[5:7])
                    if 1000 <= c <= 99999:
                        return c
            m = re.search(r'(\d{2})[\.,]?(\d{3})[\.,]?(\d{2})', raw.replace(' ', ''))
            if m:
                c = float(f"{m.group(1)}{m.group(2)}.{m.group(3)}")
                if 1000 <= c <= 99999:
                    return c
        except Exception:
            pass
        return None

    def _clean_mu(self, raw):
        if not raw:
            return None
        try:
            d = re.sub(r'[^\d.]', '', raw)
            n = float(d)
            if 0 <= n <= 40000:
                return n
            if n > 1000000:
                s = str(int(n))
                if len(s) >= 7:
                    c = float(s[:2] + s[2:5] + '.' + s[5:7])
                    if 0 <= c <= 40000:
                        return c
            m = re.search(r'(\d{2})[\.,]?(\d{3})[\.,]?(\d{2})', raw.replace(' ', ''))
            if m:
                c = float(f"{m.group(1)}{m.group(2)}.{m.group(3)}")
                if 0 <= c <= 40000:
                    return c
        except Exception:
            pass
        return None

    def _validate_mu_pair(self, mu1, mu2):
        if mu1 is not None and self.last_mu1 is not None and self.last_mu1 > 0:
            if abs(mu1 - self.last_mu1) >= 5000 or mu1 < self.last_mu1:
                mu1 = self.last_mu1
        if mu2 is not None and self.last_mu2 is not None and self.last_mu2 > 0:
            if abs(mu2 - self.last_mu2) >= 5000 or mu2 < self.last_mu2:
                mu2 = self.last_mu2
        if mu1 is not None and mu2 is not None and abs(mu1 - mu2) > 500:
            return self.last_mu1, self.last_mu2
        if mu1 is not None:
            self.last_mu1 = mu1
        if mu2 is not None:
            self.last_mu2 = mu2
        return mu1, mu2

    def _clean_mu_rate(self, raw):
        if not raw:
            return None
        try:
            n = float(re.sub(r'[^\d.]', '', raw))
            if 1000 <= n <= 999999:
                return n
        except Exception:
            pass
        return None

    def _clean_progress(self, raw, plan1, plan2):
        if (plan1 is None and plan2 is None
                and self.last_progress is not None
                and self.last_progress >= 99):
            self.last_progress = None
            self.last_mu1 = self.last_mu2 = None
            return "RESET"
        if not raw:
            return self.last_progress
        try:
            c = re.sub(r'[^\d.]', '', raw)
            if not c:
                return self.last_progress
            n = float(c)
            if n > 10000:
                s = str(int(n))
                if len(s) >= 4:
                    n = float(s[:2] + '.' + s[2:4])
            if not 0 <= n <= 100:
                return self.last_progress
            if n >= 99 and plan1 is None and plan2 is None:
                self.last_progress = None
                self.last_mu1 = self.last_mu2 = None
                return "RESET"
            if self.last_progress is not None and (
                    n < self.last_progress or abs(n - self.last_progress) > 5):
                return self.last_progress
            self.last_progress = n
            return n
        except Exception:
            return self.last_progress

    def _make_display_frame(self, raw_frame, fn, p1, p2, m1, m2, mr, prog):
        """Return annotated BGR frame for GUI preview (copy — thread-safe).
        raw_frame: original unrotated frame from cap.read()
        """
        r = self.display_rotation
        if r == 90:
            display = cv2.rotate(raw_frame, cv2.ROTATE_90_CLOCKWISE)
        elif r == 180:
            display = cv2.rotate(raw_frame, cv2.ROTATE_180)
        elif r == 270:
            display = cv2.rotate(raw_frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
        else:
            display = raw_frame.copy()
        roi_map = {
            'plan': (self.plan_roi,     (0, 200, 0)),
            'mu1_mu2': (self.mu1_mu2_roi, (200, 0, 0)),
            'mu_rate': (self.mu_rate_roi, (0, 0, 220)),
            'progress': (self.progress_roi, (200, 200, 0)),
        }
        for roi_name, (coords, color) in roi_map.items():
            if not coords:
                continue
            bbox = self._bbox(coords)
            if not bbox:
                continue
            x1, y1, x2, y2 = bbox
            cv2.rectangle(display, (x1, y1), (x2, y2), color, 2)
            (tw, th), _ = cv2.getTextSize(
                roi_name, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(display, (x1, y1 - th - 6), (x1 + tw + 6, y1), color, -1)
            cv2.putText(display, roi_name, (x1 + 3, y1 - 3),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        lines = [
            f"Frame : {fn}",
            f"MU1   : {m1:.1f}" if m1 is not None else "MU1   : N/A",
            f"MU2   : {m2:.1f}" if m2 is not None else "MU2   : N/A",
            f"Rate  : {mr:.0f}" if mr is not None else "Rate  : N/A",
            f"Plan1 : {p1:.0f}" if p1 is not None else "Plan1 : N/A",
            f"Prog  : {prog:.1f}%" if isinstance(prog, float) else f"Prog  : {prog}",
        ]
        ph = len(lines) * 24 + 14
        cv2.rectangle(display, (10, 10), (240, 10 + ph), (0, 0, 0), -1)
        cv2.rectangle(display, (10, 10), (240, 10 + ph), (200, 200, 200), 1)
        for i, line in enumerate(lines):
            cv2.putText(display, line, (18, 30 + i * 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1)
        return display

    def _postprocess_segment(self, rows, fps, frame_interval):
        """Compute mu_rate_calc and progress_calc after all frames are collected."""
        df = pd.DataFrame(rows)

        # plan1 is constant per segment — fill gaps forward then backward
        if df['plan1'].notna().any():
            df['plan1'] = df['plan1'].ffill().bfill()

        df['progress_calc'] = compute_progress_calc(df)
        df['mu_rate_calc'] = compute_mu_rate_calc(df, fps)

        col_order = ['segment_id', 'frame', 'plan1', 'plan2', 'mu1', 'mu2',
                     'mu_rate', 'mu_rate_calc', 'progress', 'progress_calc',
                     'date', 'time']
        return df[[c for c in col_order if c in df.columns]]

    def run(self, segments, frame_interval=10):
        if not _EASYOCR:
            self.log("ERROR: ไม่พบ easyocr — กรุณา: pip install easyocr")
            return None

        self.log("กำลังโหลด EasyOCR (ครั้งแรกอาจใช้เวลาสักครู่)...")
        try:
            self.reader = easyocr.Reader(['en'], gpu=True)
            self.log("EasyOCR พร้อมแล้ว (ใช้ GPU)\n")
        except Exception as e:
            self.log(f"เปิดใช้ GPU ไม่สำเร็จ ({e}) — ใช้ CPU แทน")
            self.reader = easyocr.Reader(['en'], gpu=False)
            self.log("EasyOCR พร้อมแล้ว (ใช้ CPU)\n")

        _cap_tmp = cv2.VideoCapture(self.video_path)
        fps = _cap_tmp.get(cv2.CAP_PROP_FPS) or 30.0
        _cap_tmp.release()

        total_frames = sum(s['end_frame'] - s['start_frame'] for s in segments)
        done_frames = 0
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        all_dfs = []

        for seg in segments:
            if self._stop:
                break
            self.last_mu1 = self.last_mu2 = None
            self.last_progress = None

            s0, s1 = seg['start_frame'], seg['end_frame']
            self.log(f"=== Segment {seg['index']}: frame {s0} → {s1} ===")

            # start_dt/stop_dt anchor a per-frame time interpolation below —
            # true_start_frame is the unpadded frame (start_frame has padding
            # subtracted, so it doesn't line up with start_time — see the
            # conversation in the chat log for why).
            start_dt = stop_dt = true_start_frame = None
            if seg.get('date') and seg.get('start_time') and seg.get('true_start_frame') is not None:
                try:
                    start_dt = datetime.strptime(
                        f"{seg['date']} {seg['start_time']}", "%d/%m/%Y %H:%M:%S")
                    if seg.get('end_time'):
                        stop_dt = datetime.strptime(
                            f"{seg['date']} {seg['end_time']}", "%d/%m/%Y %H:%M:%S")
                        if stop_dt < start_dt:
                            stop_dt += timedelta(days=1)
                    true_start_frame = seg['true_start_frame']
                except ValueError:
                    start_dt = stop_dt = true_start_frame = None

            cap = cv2.VideoCapture(self.video_path)
            cap.set(cv2.CAP_PROP_POS_FRAMES, s0)
            fn = s0
            seg_rows = []

            while fn <= s1 and not self._stop:
                ret, raw_frame = cap.read()
                if not ret:
                    break
                frame = cv2.rotate(raw_frame, cv2.ROTATE_180)

                if (fn - s0) % frame_interval == 0:
                    p1 = p2 = m1 = m2 = mr = prog = None
                    if start_dt is not None:
                        frame_dt = start_dt + timedelta(seconds=(fn - true_start_frame) / fps)
                        if frame_dt < start_dt:
                            frame_dt = start_dt
                        elif stop_dt is not None and frame_dt > stop_dt:
                            frame_dt = stop_dt
                        dt, tt = frame_dt.strftime("%d/%m/%Y"), frame_dt.strftime("%H:%M:%S")
                    else:
                        dt, tt = seg.get('date'), seg.get('start_time')

                    if self.plan_roi:
                        r1, r2 = self._ocr(frame, self.plan_roi, two=True)
                        p1, p2 = self._clean_plan(r1), self._clean_plan(r2)
                    if self.mu1_mu2_roi:
                        r1, r2 = self._ocr(frame, self.mu1_mu2_roi, two=True)
                        m1, m2 = self._clean_mu(r1), self._clean_mu(r2)
                        m1, m2 = self._validate_mu_pair(m1, m2)
                    if self.mu_rate_roi:
                        mr = self._clean_mu_rate(self._ocr(frame, self.mu_rate_roi))
                    if self.progress_roi:
                        prog = self._clean_progress(self._ocr(frame, self.progress_roi), p1, p2)
                        if prog == "RESET":
                            p1 = p2 = None
                            m1 = m2 = mr = None
                            prog = 0

                    seg_rows.append({
                        'segment_id': seg['index'],
                        'frame': fn, 'plan1': p1, 'plan2': p2,
                        'mu1': m1, 'mu2': m2,
                        'mu_rate': mr, 'progress': prog,
                        'date': dt, 'time': tt,
                    })

                    done_frames += frame_interval
                    self.set_progress(min(100, done_frames / total_frames * 100))
                    self.log(f"  Frame {fn}: MU1={m1}, MU2={m2}, Rate={mr}, Prog={prog}")
                    if self.show_frame:
                        disp = self._make_display_frame(raw_frame, fn, p1, p2, m1, m2, mr, prog)
                        self.show_frame(disp)

                fn += 1

            cap.release()

            if seg_rows:
                seg_df = self._postprocess_segment(seg_rows, fps, frame_interval)
                seg_dt = ""
                if 'date' in seg_df.columns and seg_df['date'].notna().any():
                    seg_dt += str(seg_df['date'].dropna().iloc[0]).replace("/", "").replace("-", "")
                if 'time' in seg_df.columns and seg_df['time'].notna().any():
                    seg_dt += "_" + str(seg_df['time'].dropna().iloc[0]).replace(":", "-")
                seg_fname = (f"segment_{seg['index']:02d}_{seg_dt}.csv"
                             if seg_dt else f"segment_{seg['index']:02d}_f{s0}_{ts}.csv")
                seg_path = os.path.join(self.csv_folder, seg_fname)
                seg_df.to_csv(seg_path, index=False)
                self.log(f"  → บันทึก: {seg_fname}  ({len(seg_df)} แถว)")
                all_dfs.append(seg_df)

        if not all_dfs:
            self.log("ไม่มีข้อมูลที่ extract ได้")
            return None

        combined_df = pd.concat(all_dfs, ignore_index=True)
        combined_path = os.path.join(self.csv_folder, f"combined_{ts}.csv")
        combined_df.to_csv(combined_path, index=False)
        self.log(f"\nบันทึก combined CSV: {combined_path}")
        self.log(f"จำนวนแถว: {len(combined_df)}  ({len(all_dfs)} segments)")
        return combined_path


# ── Zone detection ──────────────────────────────────────────────────────────

def detect_beam_zones(df, trend_window_frac=0.12, trend_min_window=51,
                      slope_frac=0.05, flat_min_len=500):
    if 'mu1' in df.columns and 'mu2' in df.columns:
        mu = df[['mu1', 'mu2']].mean(axis=1).to_numpy(dtype=float)
    else:
        mu = df['mu1'].to_numpy(dtype=float)
    mu1 = df['mu1'].to_numpy(dtype=float) if 'mu1' in df.columns else mu
    mu2 = df['mu2'].to_numpy(dtype=float) if 'mu2' in df.columns else mu
    frames = df['frame'].to_numpy()
    n = len(df)

    valid = np.where((~np.isnan(mu)) & (mu > 0))[0]
    if not len(valid):
        raise ValueError("ไม่พบค่า MU ที่ไม่ใช่ศูนย์ในข้อมูล")
    beam_start = valid[0]

    win = max(int(n * trend_window_frac), trend_min_window)
    trend = (pd.Series(mu).rolling(window=win, center=True, min_periods=1)
             .median().to_numpy())
    slope = np.gradient(trend, frames)
    slope = np.nan_to_num(slope)
    max_slope = np.nanmax(np.abs(slope)) or 1e-12
    flat = np.abs(slope) <= max_slope * slope_frac

    segs = []
    i = 0
    while i < n:
        if flat[i]:
            s = i
            while i + 1 < n and flat[i + 1]:
                i += 1
            segs.append((s, i))
            i += 1
        else:
            i += 1

    hold_s = hold_e = None
    for s, e in segs:
        if s >= beam_start and frames[e] - frames[s] >= flat_min_len:
            hold_s, hold_e = s, e
            break
    if hold_s is None:
        cands = [(s, e) for s, e in segs if s >= beam_start]
        if cands:
            hold_s, hold_e = max(cands, key=lambda x: frames[x[1]] - frames[x[0]])
        else:
            hold_s = hold_e = min(beam_start + 1, n - 1)

    for i in range(hold_s + 1, n):
        j1 = (mu1[i] - mu1[i-1]
               if not np.isnan(mu1[i]) and not np.isnan(mu1[i-1]) else 0)
        j2 = (mu2[i] - mu2[i-1]
               if not np.isnan(mu2[i]) and not np.isnan(mu2[i-1]) else 0)
        if j1 > 1000 or j2 > 1000:
            hold_e = i - 1
            break

    kill_s = min(hold_e + 1, n - 1)
    vp = np.where((~np.isnan(mu)) & (mu > 0))[0]
    last = vp[-1] if len(vp) else n - 1

    return (
        (int(frames[beam_start]), int(frames[max(beam_start, hold_s - 1)])),
        (int(frames[hold_s]),     int(frames[hold_e])),
        (int(frames[kill_s]),     int(frames[last])),
    )


