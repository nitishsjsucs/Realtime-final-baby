"""
ADB tap helpers for bottom command bar actions.

Usage:
- Set ACTIVE_PHONE at the top to "phone1" or "phone2"
- Optionally set ADB_SERIAL_* if you use multiple devices.
"""
from __future__ import annotations
import re
import time
import threading
import subprocess
from typing import Optional, Tuple
# from __future__ import annotations
# import subprocess
# from typing import Dict, Tuple, Optional

# =========================
# SETTINGS (switch here)
# =========================
ACTIVE_PHONE = "phone1"  # <-- change to "phone2" to switch mappings

# If you have multiple devices connected, set these.
# Leave as None to use the default connected device.
ADB_SERIAL_PHONE1: Optional[str] = None
ADB_SERIAL_PHONE2: Optional[str] = None



# =========================
# COORDINATE MAPS
# =========================
# Phone 1 (your provided coordinates)
PHONE1_TAPS: Dict[str, Tuple[int, int]] = {
    "open_menu": (599, 977),

    "shake_hand": (757, 953),   # toolbar 1
    "crouch_down": (888, 976),  # toolbar 2
    "show_heart": (1012, 965),  # toolbar 3
    "pose": (1155, 955),        # toolbar 4
    "sit_down": (1298, 973),    # toolbar 5
    "pounce": (1435, 974),      # toolbar 6
}

# Phone 2 (placeholder coordinates — replace with your phone 2 values)
PHONE2_TAPS: Dict[str, Tuple[int, int]] = {
    "open_menu": (0, 0),

    "shake_hand": (0, 0),   # toolbar 1
    "crouch_down": (0, 0),  # toolbar 2
    "show_heart": (0, 0),   # toolbar 3
    "pose": (0, 0),         # toolbar 4
    "sit_down": (0, 0),     # toolbar 5
    "pounce": (0, 0),       # toolbar 6
}


def _active_serial() -> Optional[str]:
    """Returns the ADB serial for the currently active phone (if set)."""
    if ACTIVE_PHONE == "phone1":
        return ADB_SERIAL_PHONE1
    if ACTIVE_PHONE == "phone2":
        return ADB_SERIAL_PHONE2
    raise ValueError(f"Unknown ACTIVE_PHONE={ACTIVE_PHONE!r}. Use 'phone1' or 'phone2'.")


def _active_map() -> Dict[str, Tuple[int, int]]:
    """Returns the coordinate map for the currently active phone."""
    if ACTIVE_PHONE == "phone1":
        return PHONE1_TAPS
    if ACTIVE_PHONE == "phone2":
        return PHONE2_TAPS
    raise ValueError(f"Unknown ACTIVE_PHONE={ACTIVE_PHONE!r}. Use 'phone1' or 'phone2'.")


def _adb_tap(x: int, y: int) -> None:
    """Low-level ADB tap at (x, y) for the currently selected phone."""
    serial = _active_serial()
    cmd = ["adb"]
    if serial:
        cmd += ["-s", serial]
    cmd += ["shell", "input", "tap", str(x), str(y)]
    subprocess.run(cmd, check=True)


def _tap(action_key: str) -> None:
    """Tap using the active phone's coordinate map by action key."""
    coords = _active_map().get(action_key)
    if not coords:
        raise KeyError(f"No coordinates found for action {action_key!r} on {ACTIVE_PHONE}.")
    x, y = coords
    if (x, y) == (0, 0):
        raise ValueError(
            f"Coordinates for {action_key!r} on {ACTIVE_PHONE} are still (0, 0). "
            "Replace them with real values for phone2."
        )
    _adb_tap(x, y)


# =========================
# ACTION FUNCTIONS
# =========================
def open_menu() -> None:
    """Open Menu button on the bottom command bar (not a toolbar slot)."""
    _tap("open_menu")


def shake_hand() -> None:
    """Shake Hand action (toolbar 1)."""
    _tap("shake_hand")


def crouch_down() -> None:
    """Crouch Down action (toolbar 2)."""
    _tap("crouch_down")


def show_heart() -> None:
    """Show Heart action (toolbar 3)."""
    _tap("show_heart")


def pose() -> None:
    """Pose action (toolbar 4)."""
    _tap("pose")


def sit_down() -> None:
    """Sit Down action (toolbar 5)."""
    _tap("sit_down")


def pounce() -> None:
    """Pounce action (toolbar 6)."""
    _tap("pounce")


# Optional: a convenience dispatcher if you want to call by name.
def run_action(name: str) -> None:
    """
    Run an action by string name.
    Valid names: open_menu, shake_hand, crouch_down, show_heart, pose, sit_down, pounce
    """
    name = name.strip().lower()
    fn_map = {
        "open_menu": open_menu,
        "shake_hand": shake_hand,
        "crouch_down": crouch_down,
        "show_heart": show_heart,
        "pose": pose,
        "sit_down": sit_down,
        "pounce": pounce,
    }
    if name not in fn_map:
        raise ValueError(f"Unknown action {name!r}. Valid: {', '.join(fn_map)}")
    fn_map[name]()

def enablePointers():
    """
    Enable pointers on the currently active phone.
    """
    if ACTIVE_PHONE == "phone1":
        subprocess.run(["adb", "shell", "settings", "put", "system", "pointer_location", "1"], check=True)
    if ACTIVE_PHONE == "phone2":
        subprocess.run(["adb", "-s", ADB_SERIAL_PHONE2, "shell", "settings", "put", "system", "pointer_location", "1"], check=True)

def disablePointers():
    if ACTIVE_PHONE == "phone1":
        subprocess.run(["adb", "shell", "settings", "put", "system", "pointer_location", "0"], check=True)
    if ACTIVE_PHONE == "phone2":
        subprocess.run(["adb", "-s", ADB_SERIAL_PHONE2, "shell", "settings", "put", "system", "pointer_location", "0"], check=True)