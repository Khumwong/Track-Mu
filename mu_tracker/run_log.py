"""DAQ run-log parsing (local or SSH) and video-time/frame-position math.

Only run['start'] from the .log files is used as a timestamp anchor — see the
comment on RUN_LOG_BLOCK_RE below for why the .raw/.root filename's own second
timestamp is not trustworthy.
"""

import os, re, shlex, shutil, subprocess
from datetime import datetime, timedelta

TZ_OFFSET_HOURS = 7  # Bangkok
REMOTE_RE = re.compile(r'^([\w.@-]+):(/.+)$')  # user@host:/abs/path
# The .raw/.root filename also encodes two timestamps (run<id><HHMMSS>_<YYMMDD><HHMMSS>)
# but the second one turned out to be a fixed +6s DAQ init/handshake marker, not the
# real end of the run — the true Start/End only live inside the per-run .log file's
# "=== Run Log ===" header block, e.g.:
#   === Run Log ===
#     File      : run186165437_260502165443.raw
#     Start     : 2026-05-02 16:54:37
#     End       : 2026-05-02 16:56:32
# (there's a second, unrelated Start/End pair further down for the raw->root
# conversion job — the non-greedy regex below stops at the first pair, which is this one)
RUN_LOG_BLOCK_RE = re.compile(
    r'===\s*Run Log\s*===.*?'
    r'Start\s*:\s*(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}).*?'
    r'End\s*:\s*(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})',
    re.DOTALL)


# ── Run-log (DAQ ground truth) ─────────────────────────────────────────────────

def _ssh_run(host, remote_args, password=None, timeout=20):
    """Run `remote_args` on `host` over ssh. With no password, uses key-based
    auth (BatchMode — fails fast instead of hanging on a password prompt
    with no tty to answer it). With a password, shells out through sshpass
    (passed via the SSHPASS env var, not -p, so it doesn't show up in `ps`)."""
    if password:
        if not shutil.which("sshpass"):
            raise RuntimeError(
                "ไม่พบโปรแกรม sshpass — ติดตั้งก่อน: sudo apt install sshpass")
        env = {**os.environ, "SSHPASS": password}
        cmd = ["sshpass", "-e", "ssh", "-o", "StrictHostKeyChecking=accept-new",
               "-o", "ConnectTimeout=10", host] + remote_args
        return subprocess.run(cmd, capture_output=True, text=True,
                              timeout=timeout, env=env)
    cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", host] + remote_args
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def _list_dir(run_dir, ext, password=None):
    """Return sorted basenames ending in `ext` inside run_dir. run_dir is
    either a local path, or a 'user@host:/abs/path' remote spec — in the
    remote case we only `ssh ... ls` the directory (list filenames)."""
    m = REMOTE_RE.match(run_dir)
    if m:
        host, path = m.groups()
        try:
            out = _ssh_run(host, ["ls", "-1", path], password)
        except subprocess.TimeoutExpired:
            raise RuntimeError(
                f"SSH ไปที่ {host} หมดเวลา — ตรวจสอบ password หรือว่าตั้งค่า SSH "
                f"key แบบไม่ถาม password ไว้แล้ว")
        if out.returncode != 0:
            raise RuntimeError(f"ssh ls {host}:{path} ล้มเหลว:\n{out.stderr.strip()}")
        return sorted(n for n in out.stdout.split() if n.endswith(ext))
    if not os.path.isdir(run_dir):
        raise RuntimeError(f"ไม่พบโฟลเดอร์ {run_dir}")
    return sorted(n for n in os.listdir(run_dir) if n.endswith(ext))


def _read_files_text(run_dir, names, password=None):
    """Return {name: content} for files in run_dir. Local files are read
    directly; remote files are fetched with a single ssh+cat call (one round
    trip for all of them, not one per file)."""
    m = REMOTE_RE.match(run_dir)
    if m:
        host, path = m.groups()
        if not names:
            return {}
        script = "; ".join(
            f'printf "\\n===FILE:{n}===\\n"; cat {shlex.quote(path + "/" + n)}'
            for n in names)
        try:
            out = _ssh_run(host, [script], password, timeout=60)
        except subprocess.TimeoutExpired:
            raise RuntimeError(f"SSH ไปที่ {host} หมดเวลาระหว่างอ่านไฟล์ log")
        if out.returncode != 0:
            raise RuntimeError(f"อ่านไฟล์ log ทาง ssh ล้มเหลว:\n{out.stderr.strip()}")
        result = {}
        for part in out.stdout.split("===FILE:")[1:]:
            name, _, content = part.partition("===\n")
            result[name] = content
        return result
    result = {}
    for n in names:
        with open(os.path.join(run_dir, n)) as fp:
            result[n] = fp.read()
    return result


def load_run_log(log_dir, password=None):
    """Read every run's .log file (local dir, or 'user@host:/path' remote
    spec) and parse the real Start/End timestamps out of its
    '=== Run Log ===' header block, into a time-sorted list of
    {'start': datetime, 'stop': datetime, 'path': str}."""
    names = _list_dir(log_dir, ".log", password)
    contents = _read_files_text(log_dir, names, password)
    runs = []
    for name, text in contents.items():
        m = RUN_LOG_BLOCK_RE.search(text)
        if not m:
            continue
        start_dt = datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S")
        stop_dt = datetime.strptime(m.group(2), "%Y-%m-%d %H:%M:%S")
        runs.append({"start": start_dt, "stop": stop_dt, "path": f"{log_dir}/{name}"})
    runs.sort(key=lambda r: r["start"])
    return runs


def get_video_start_time(video_path):
    """ffprobe creation_time (UTC) -> local (Bangkok) datetime, assumed to be
    the moment recording started."""
    out = subprocess.run(
        ["ffprobe", "-v", "quiet", "-show_entries", "format_tags=creation_time",
         "-of", "default=noprint_wrappers=1:nokey=1", video_path],
        capture_output=True, text=True, timeout=15).stdout.strip()
    utc_dt = datetime.strptime(out, "%Y-%m-%dT%H:%M:%S.%fZ")
    return utc_dt + timedelta(hours=TZ_OFFSET_HOURS)


def build_segments_from_runlog(runs, video_start, fps, total_frames,
                                pad_before_seconds=10, pad_after_seconds=10):
    """One segment per DAQ run that falls inside this video. start/stop come
    from each run's .log file (the real acquisition Start/End), padded by
    pad_before_seconds/pad_after_seconds to absorb the uncertainty in
    video_start (from video file metadata, not from the run log itself,
    which is exact). The two sides are independent — e.g. give more slack on
    whichever side you find is actually getting clipped.

    The run log covers the whole day while a given video only covers part of
    it, so a run whose padded window doesn't overlap [0, total_frames) at all
    is skipped."""
    pad_before = int(round(pad_before_seconds * fps))
    pad_after = int(round(pad_after_seconds * fps))
    segments = []
    for r in runs:
        true_s0 = int((r["start"] - video_start).total_seconds() * fps)
        true_s1 = int((r["stop"] - video_start).total_seconds() * fps)
        s0, s1 = true_s0 - pad_before, true_s1 + pad_after
        if s1 < 0 or s0 >= total_frames:
            continue  # run's whole window is outside this video
        s0, s1 = max(0, s0), min(total_frames - 1, s1)
        if s0 >= s1:
            continue
        segments.append({
            "index": len(segments) + 1,
            "start_frame": s0, "end_frame": s1,
            # unpadded frame positions of the real Start/End — used to
            # interpolate a per-frame time (see MultiROITracker.run())
            "true_start_frame": true_s0, "true_end_frame": true_s1,
            "start_time": r["start"].strftime("%H:%M:%S"),
            "end_time": r["stop"].strftime("%H:%M:%S"),
            "date": r["start"].strftime("%d/%m/%Y"),
            "run_file": r["path"],
        })
    return segments

