"""
app.py
------
Entry point for BJD Touch Studio (100% offline local Python desktop app).

Usage:
    python app.py          # Start with local webcam #0
    python app.py --demo   # Start with offline synthetic demo scene (no camera)
"""

from __future__ import annotations

import sys

from PyQt5.QtWidgets import QApplication

from main_window import MainWindow


def main() -> int:
    demo_mode = "--demo" in sys.argv
    app = QApplication(sys.argv)
    app.setApplicationName("BJD Touch Studio")
    win = MainWindow(demo_mode=demo_mode)
    win.show()
    return app.exec_()


if __name__ == "__main__":
    raise SystemExit(main())
