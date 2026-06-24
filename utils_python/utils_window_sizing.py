# -*- coding: utf-8 -*-
#
# BODIESReg: 3D human scan registration using SMPL-family body models.
#
# Author: Vikash Chaurasia
#
# If you use this code in research, please cite the associated manuscript.

"""
Adaptive window and figure sizing helpers for GUI tools.
"""

import subprocess


WINDOW_WIDTH_FRACTION = 0.58
WINDOW_HEIGHT_FRACTION = 0.68
WINDOW_MIN_SIZE = (900, 640)
WINDOW_MAX_SIZE = (1400, 980)
WINDOW_FALLBACK_SIZE = (1100, 780)


def detect_screen_size():
    """Return visible screen size when platform APIs are available."""
    try:
        from AppKit import NSScreen

        frame = NSScreen.mainScreen().visibleFrame()
        return int(frame.size.width), int(frame.size.height)
    except Exception:
        pass

    try:
        script = 'tell application "Finder" to get bounds of window of desktop'
        result = subprocess.run(
            ["osascript", "-e", script],
            check=True,
            capture_output=True,
            text=True,
            timeout=2,
        )
        left, top, right, bottom = [int(value.strip()) for value in result.stdout.split(",")]
        return right - left, bottom - top
    except Exception:
        return None


def get_adaptive_window_size():
    """Return bounded window size scaled from current display."""
    screen_size = detect_screen_size()
    if screen_size is None:
        return WINDOW_FALLBACK_SIZE

    screen_width, screen_height = screen_size
    width = int(screen_width * WINDOW_WIDTH_FRACTION)
    height = int(screen_height * WINDOW_HEIGHT_FRACTION)
    return (
        min(max(width, WINDOW_MIN_SIZE[0]), WINDOW_MAX_SIZE[0]),
        min(max(height, WINDOW_MIN_SIZE[1]), WINDOW_MAX_SIZE[1]),
    )


def get_adaptive_figure_size(dpi=100.0):
    """Convert adaptive pixel window size to matplotlib inches."""
    width, height = get_adaptive_window_size()
    return width / dpi, height / dpi
