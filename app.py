#!/usr/bin/env python3
"""
MU Tracker — Unified GUI
Workflow: Setup → ROI → Segments → Track → Results
"""

from mu_tracker import MUTrackerApp, register_varian_theme


def main():
    style = register_varian_theme()
    style.theme_use("varian")
    root = style.master
    MUTrackerApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
