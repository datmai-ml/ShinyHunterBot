import atexit
import ctypes
import os
import sys
import threading
import time

import cv2
import mss
import numpy as np
import pydirectinput as pdi

# Repo root, so data/, hunt_logs/ and the model resolve the same wherever the script is run from.
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Emulator window position on screen and the crop around the wild Pokemon.
# Adjust these if the emulator window moves or is resized.
EMULATOR_WINDOW = {'top': 43, 'left': 630, 'width': 659, 'height': 494}
ROI_SPARKLE = (299, 65, 357, 225)  # x, y, width, height inside the window

# When an encounter starts the screen flashes to a solid color: white in grass and
# on water, fully black in caves. The value is the mean grayscale brightness of that flash.
LOCATION_FLASH = {'grass': 255, 'water': 255, 'cave': 0}
LOCATION_TYPES = list(LOCATION_FLASH)
# Encounter timing, measured with flash_timeline.py:
#   grass:  instant white for 0.78 s, then fades into the battle
#   desert: a few-ms white blink in the overworld, a slow fade up to white, white until ~2.7 s
# So: ignore flashes shorter than MIN_FLASH_DURATION, and time the capture from the moment
# the flash ENDS. In grass, 0.78 + 1.62 = 2.4 s after the flash starts, the same timing the
# original dataset was collected with.
MIN_FLASH_DURATION = 0.3       # seconds; anything shorter is a blink, not an encounter
CAPTURE_DELAY = 1.62           # seconds from the end of the flash to the first captured frame
FLASH_END_TIMEOUT = 5          # max seconds to wait for the flash to end
FRAMES_PER_BATCH = 60
CAPTURE_FPS = 60

BATTLE_INTRO_WAIT = 11         # seconds of intro text before the battle menu appears
                               # (weather text, e.g. Desert Resort's sandstorm, adds ~0.5-1 s)
RUN_FADE_WINDOW = 4            # seconds after pressing Run to wait for the fade before retrying
RUN_ATTEMPTS = 3
FLEE_FADE_TIMEOUT = 6          # max seconds to wait for the post-Run black to clear
OVERWORLD_SETTLE = 0.5         # extra pause once the overworld starts fading back in

KEYS_TO_RELEASE = ['up', 'down', 'left', 'right', 'space', 'z', 'x',
                   'enter', 'shiftright', 'shift', 'shiftleft']

_sct = mss.mss()


def capture_screen():
    """Grab the emulator window as a BGR image."""
    img = np.array(_sct.grab(EMULATOR_WINDOW))
    return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)


def crop_roi(frame):
    x, y, w, h = ROI_SPARKLE
    return frame[y:y + h, x:x + w]


def is_flash(frame, location_type='grass'):
    """True if the frame is the solid encounter flash for this location type."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return np.mean(gray) == LOCATION_FLASH[location_type]


def encounter_started(location_type='grass'):
    """If an encounter flash is on screen and holds for MIN_FLASH_DURATION, return the time
    (time.monotonic) it was first seen. Otherwise return None. Brief blinks are ignored."""
    if not is_flash(capture_screen(), location_type):
        return None
    start = time.monotonic()
    while time.monotonic() - start < MIN_FLASH_DURATION:
        if not is_flash(capture_screen(), location_type):
            return None
        time.sleep(0.005)
    return start


def wait_for_flash_end(location_type='grass', timeout=FLASH_END_TIMEOUT):
    """Block until the encounter flash is over. Returns its end time (time.monotonic)."""
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if not is_flash(capture_screen(), location_type):
            return time.monotonic()
        time.sleep(0.005)
    print("Warning: the encounter flash didn't end within "
          f"{timeout} s. Capturing anyway.")
    return time.monotonic()


def capture_encounter_frames(location_type='grass', should_continue=lambda: True,
                             verbose=True, capture_delay=None):
    """Call right after encounter_started(). Waits for the flash to end, then
    capture_delay seconds (default CAPTURE_DELAY) for the battle to appear, then
    captures FRAMES_PER_BATCH full frames.

    Returns the list of frames, or fewer frames if should_continue() turned False.
    """
    wait_for_flash_end(location_type)
    time.sleep(CAPTURE_DELAY if capture_delay is None else capture_delay)
    frames = []
    frame_delay = 1.0 / CAPTURE_FPS
    for i in range(FRAMES_PER_BATCH):
        if not should_continue():
            break
        frames.append(capture_screen())
        time.sleep(frame_delay)
        if verbose and (i + 1) % 10 == 0:
            print(f"Captured {i + 1}/{FRAMES_PER_BATCH} frames...")
    return frames


def release_all_keys(verbose=True):
    """Send key-up for every key the bot uses.

    pydirectinput runs its mouse-corner failsafe check before EVERY call, keyUp included.
    So right after the failsafe fires (mouse still in the corner), each keyUp would raise
    too and the keys would stay held. Turn the check off just for this cleanup.
    """
    if verbose:
        print("\n Releasing all keys (3 attempts)...")
    failsafe = pdi.FAILSAFE
    pdi.FAILSAFE = False
    try:
        for _ in range(3):
            for key in KEYS_TO_RELEASE:
                try:
                    pdi.keyUp(key, _pause=False)
                except Exception:
                    pass
            time.sleep(0.1)
    finally:
        pdi.FAILSAFE = failsafe
    if verbose:
        print("All keys released")


# Release keys whenever a script using this module exits (normal end, Ctrl+C, failsafe, crash).
atexit.register(release_all_keys, False)

VK_ESCAPE = 0x1B


def install_panic_key(on_panic=None, vk=VK_ESCAPE):
    """Esc = emergency stop, even while the emulator has focus.

    A background thread watches the key. When it's pressed, it releases every key,
    runs on_panic (e.g. print a summary), releases again in case the main thread
    pressed something meanwhile, and hard-exits the process. Works mid-sleep too,
    unlike Ctrl+C, which needs the terminal focused.
    """
    user32 = ctypes.windll.user32

    def watch():
        user32.GetAsyncKeyState(vk)  # clear any press from before the script started
        while True:
            if user32.GetAsyncKeyState(vk) & 0x8000:
                print("\n[Esc] Emergency stop: releasing keys and exiting.")
                release_all_keys(verbose=False)
                if on_panic:
                    try:
                        on_panic()
                    except Exception:
                        pass
                release_all_keys(verbose=False)
                sys.stdout.flush()  # os._exit skips the normal flush; keep the summary
                os._exit(0)
            time.sleep(0.05)

    threading.Thread(target=watch, daemon=True).start()


def focus_emulator():
    pdi.click(x=EMULATOR_WINDOW['left'] + 50, y=EMULATOR_WINDOW['top'] + 50)
    time.sleep(0.5)


def walk_step(should_continue=lambda: True):
    """Run left or right in the grass for about half a second (z held = running)."""
    direction = np.random.choice(['left', 'right'])
    pdi.keyDown(direction)
    pdi.keyDown('z')
    end_time = time.time() + 0.5 + np.random.uniform(-0.2, 0.2)
    while time.time() < end_time and should_continue():
        time.sleep(0.05)
    pdi.keyUp(direction)


def is_black(frame):
    return np.mean(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)) == 0


def wait_for_screen(condition, timeout, poll=0.02):
    """Poll the emulator until condition(frame) is True. Returns False on timeout."""
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if condition(capture_screen()):
            return True
        time.sleep(poll)
    return False


def press_run():
    pdi.press('down')
    pdi.press('down')
    pdi.press('right')
    pdi.press('x')


def flee_battle(intro_wait=None):
    """Wait out the battle intro text, pick Run, and return once the overworld is back.

    If the intro ran long (e.g. a weather message), the Run presses land on a text box:
    the arrows do nothing and the final A just closes the text, leaving the cursor on the
    main menu. So if no fade follows, press the Run sequence again (up to RUN_ATTEMPTS).

    Leaving a battle fades the screen to solid black and back. In caves that black looks
    exactly like an encounter flash, so the bot must not start walking (and watching for
    encounters) until the fade is over. Wait for the black to appear, then to clear.
    Returns False if no fade was seen, e.g. the escape failed.
    """
    time.sleep(BATTLE_INTRO_WAIT if intro_wait is None else intro_wait)
    for attempt in range(1, RUN_ATTEMPTS + 1):
        press_run()
        if wait_for_screen(is_black, RUN_FADE_WINDOW):
            break
        if attempt < RUN_ATTEMPTS:
            print(f"No fade after Run (attempt {attempt}); a text box was probably still up. Retrying.")
    else:
        print(f"Warning: still no fade after {RUN_ATTEMPTS} Run attempts (escape blocked?). Continuing anyway.")
        return False
    if not wait_for_screen(lambda f: not is_black(f), FLEE_FADE_TIMEOUT):
        print("Warning: screen stayed black after Run. Continuing anyway.")
        return False
    time.sleep(OVERWORLD_SETTLE)
    return True
