"""Collect labeled encounter clips from the emulator.

Each encounter is saved as a folder of FRAMES_PER_BATCH cropped frames:
    data/<split>/<sparkle|normal>/<location>_<session>_<shiny|normal>_<n>/frame_000.png ...

Run one session per location so the dataset covers many species and backgrounds:
    python scripts/data_collection.py --location route19
    python scripts/data_collection.py --location wellspring_cave --location-type cave --shiny 10 --normal 10
    python scripts/data_collection.py --location route6 --split test     # held-out location

--location-type (grass, water, cave; default grass) sets how an encounter is detected:
the screen flashes white in grass and on water, but goes fully black in caves.

--split auto (default) sends each encounter to train (80%) or val (20%) at random.
--split test sends the whole session to data/test. Keep at least one location
(and ideally species) out of training entirely so the test set measures whether
the model generalizes to Pokemon it has never seen.

Every saved clip is also appended to data/manifest.csv with its label, split,
location, location type and time, so results can be broken down per location later.

Shiny mode holds Right Shift while walking (your emulator's forced-shiny cheat key);
normal mode walks without it.
Stop any time with Esc (works while the emulator has focus), Ctrl+C in the terminal,
or the mouse-corner failsafe. Keys are released on every kind of exit.
"""
import argparse
import csv
import os
import signal
import sys
import time
from datetime import datetime

import cv2
import numpy as np
import pydirectinput as pdi
from PIL import Image

import common

DATA_DIR = os.path.join(common.REPO_ROOT, 'data')
MANIFEST_PATH = os.path.join(DATA_DIR, 'manifest.csv')
VAL_FRACTION = 0.2


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--location', required=True,
                   help='short tag for where you are collecting, e.g. route19 (no spaces)')
    p.add_argument('--location-type', choices=common.LOCATION_TYPES, default='grass',
                   help='grass/water: encounter flash is white; cave: the screen goes fully black')
    p.add_argument('--intro-wait', type=float, default=common.BATTLE_INTRO_WAIT,
                   help=f'seconds of battle intro text before pressing Run (default {common.BATTLE_INTRO_WAIT}); '
                        'add ~1 s where weather text appears, e.g. Desert Resort')
    p.add_argument('--capture-delay', type=float, default=common.CAPTURE_DELAY,
                   help=f'seconds from the END of the encounter flash to the first captured frame '
                        f'(default {common.CAPTURE_DELAY}); use flash_timeline.py to check it')
    p.add_argument('--split', choices=['auto', 'train', 'val', 'test'], default='auto')
    p.add_argument('--shiny', type=int, default=25, help='shiny encounters to collect (0 to skip)')
    p.add_argument('--normal', type=int, default=25, help='normal encounters to collect (0 to skip)')
    return p.parse_args()


args = parse_args()
location = args.location.strip().replace(' ', '_')
session = datetime.now().strftime('%Y%m%d-%H%M%S')

targets = {'shiny': args.shiny, 'normal': args.normal}
counts = {'shiny': 0, 'normal': 0}
modes = [m for m in ('shiny', 'normal') if targets[m] > 0]
if not modes:
    sys.exit("Nothing to collect: --shiny and --normal are both 0.")
current_mode = modes[0]
running = True
shift_is_held = False


def still_running():
    return running


def print_summary():
    print(f"\n Summary ({location}, session {session}):")
    print(f"Shiny batches: {counts['shiny']}/{targets['shiny']}")
    print(f"Normal batches: {counts['normal']}/{targets['normal']}")
    print(f"Total: {counts['shiny'] + counts['normal']}")


def cleanup_and_exit(signum=None, frame=None):
    global running, shift_is_held
    running = False
    print("\n\n=== STOPPING SCRIPT ===")
    common.release_all_keys()
    shift_is_held = False
    print_summary()
    sys.exit(0)


signal.signal(signal.SIGINT, cleanup_and_exit)
signal.signal(signal.SIGTERM, cleanup_and_exit)
common.install_panic_key(on_panic=print_summary)  # Esc = emergency stop


def pick_split():
    if args.split != 'auto':
        return args.split
    return 'val' if np.random.rand() < VAL_FRACTION else 'train'


def append_manifest(row):
    os.makedirs(DATA_DIR, exist_ok=True)
    fieldnames = list(row)
    if os.path.exists(MANIFEST_PATH):
        with open(MANIFEST_PATH, newline='') as f:
            reader = csv.DictReader(f)
            old_fields, old_rows = reader.fieldnames or [], list(reader)
        if old_fields != fieldnames:
            # Manifest from an older version of this script: rewrite it with the new columns
            # (blank where the old rows have no value) so every row lines up.
            fieldnames = old_fields + [c for c in fieldnames if c not in old_fields]
            with open(MANIFEST_PATH, 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames, restval='')
                writer.writeheader()
                writer.writerows(old_rows)
        with open(MANIFEST_PATH, 'a', newline='') as f:
            csv.DictWriter(f, fieldnames=fieldnames, restval='').writerow(row)
    else:
        with open(MANIFEST_PATH, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerow(row)


def save_batch(frames, is_shiny):
    label = 'sparkle' if is_shiny else 'normal'
    split = pick_split()
    mode = 'shiny' if is_shiny else 'normal'
    # Unique name per session, so collecting at a new location never overwrites old clips.
    batch_name = f'{location}_{session}_{mode}_{counts[mode]:03d}'
    batch_folder = os.path.join(DATA_DIR, split, label, batch_name)
    os.makedirs(batch_folder, exist_ok=True)

    for i, frame in enumerate(frames):
        crop = common.crop_roi(frame)
        img = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        img.save(os.path.join(batch_folder, f'frame_{i:03d}.png'))

    append_manifest({
        'batch': batch_name, 'label': label, 'split': split,
        'location': location, 'location_type': args.location_type, 'session': session,
        'capture_delay': args.capture_delay,
        'saved_at': datetime.now().isoformat(timespec='seconds'),
    })
    counts[mode] += 1
    return split


def set_shift(hold):
    global shift_is_held
    if hold and not shift_is_held:
        pdi.keyDown('shiftright')
        shift_is_held = True
        time.sleep(0.1)
    elif not hold and shift_is_held:
        pdi.keyUp('shiftright')
        shift_is_held = False
        time.sleep(0.1)


def switch_mode():
    global current_mode, shift_is_held
    print("SWITCHING MODE")
    common.release_all_keys()
    shift_is_held = False
    time.sleep(0.5)
    current_mode = 'normal'
    print("Switched to: NORMAL MODE")
    for i in range(5, 0, -1):
        print(f"Resuming in {i}...")
        time.sleep(1)
    print("\n Resuming now\n")


print(f"Collecting at '{location}' ({args.location_type}, split: {args.split}). Starting in 3 seconds...")
time.sleep(3)
common.focus_emulator()

try:
    while running:
        if counts[current_mode] >= targets[current_mode]:
            if current_mode == 'shiny' and targets['normal'] > 0:
                switch_mode()
                continue
            print("\n All batches collected")
            break

        set_shift(current_mode == 'shiny')
        common.walk_step(still_running)
        if not running:
            break

        if common.encounter_started(args.location_type):
            pdi.keyUp('z')
            is_shiny = current_mode == 'shiny'
            mode_str = current_mode.upper()
            print(f"\n[{mode_str} {counts[current_mode]}/{targets[current_mode]}] Encounter detected")
            print(f"Capturing {common.FRAMES_PER_BATCH} frames...")
            frames = common.capture_encounter_frames(args.location_type, still_running,
                                                     capture_delay=args.capture_delay)

            if running and len(frames) == common.FRAMES_PER_BATCH:
                split = save_batch(frames, is_shiny)
                print(f"Saved {mode_str} batch {counts[current_mode] - 1} to {split}")
                common.flee_battle(args.intro_wait)
            else:
                print("Incomplete batch, skipping...")

except Exception as e:
    print(f"\nError occurred: {e}")
    import traceback
    traceback.print_exc()
finally:
    cleanup_and_exit()
