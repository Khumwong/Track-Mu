# MU Tracker

Tkinter desktop app that OCR-tracks Monitor Unit (MU) values and beam
progress from radiotherapy linac console screen recordings.

## Workflow

The app is organized into 4 tabs, used in order:

1. **Setup** — pick the video file and an output folder. Segments (the
   time ranges to actually OCR, one per beam delivery) can be generated
   automatically from a DAQ run-log folder (local path or `user@host:/path`
   over SSH) — start/end times are parsed from each run's `.log` file, not
   guessed from the video.
2. **ROI** — draw the 4 regions of interest (plan name, MU1/MU2, MU rate,
   progress) on a video frame. If there's no run-log available, segments can
   also be marked manually here (mark start/end while scrubbing).
3. **Track** — runs OCR (EasyOCR, GPU if available) over each segment and
   writes per-segment + combined CSVs.
4. **Results** — load a CSV, see a summary table, and plot MU rate /
   progress over time.

## Setup

```bash
pip install -r requirements.txt
python app.py
```

Reading a run-log folder over SSH with password auth (instead of a key)
requires the `sshpass` system package (e.g. `apt install sshpass`).

### Optional: default SSH source

Copy `.env.example` to `.env` and fill in your DAQ server's host/path to
have it pre-filled in the Setup tab. `.env` is gitignored — without it the
field is just left blank.

```bash
cp .env.example .env
```

## Notes

- `config/` (ROI coordinates + generated segments for a given video) and
  `outputs/` (tracked CSVs) are gitignored — they're per-session data, not
  source.
