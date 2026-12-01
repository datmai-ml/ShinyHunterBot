"""Record what the screen does during one encounter, to calibrate --capture-delay per location.

Walks until the first encounter flash, then records every frame for a few seconds
(timestamp + brightness), flees, and prints the flash pattern:

    python scripts/flash_timeline.py --label route5                         # grass reference
    python scripts/flash_timeline.py --label desert_resort                  # the problem area
    python scripts/flash_timeline.py --label chargestone --location-type cave

Output goes to calibration/<label>_<time>/:
    timeline.csv      t (seconds after the first flash), mean brightness, is_flash
    frames/*.jpg      every recorded frame (half size), named by time, e.g. t2.400.jpg
    roi_*.jpg         the sparkle crop where collection would start capturing (and 0.5 s either side)

How to use it: roi_now_*.jpg should show the wild Pokemon in battle. If it is still white/black
or the Pokemon is mid-entrance, adjust --capture-delay for that location. Stop any time with Esc.
"""
import argparse
import csv
import os
import time
from datetime import datetime

import cv2
import numpy as np

import common

OUT_DIR = os.path.join(common.REPO_ROOT, 'calibration')


def find_flash_segments(times, means, level):
    """Group consecutive flash frames into (start, end) time segments."""
    segments, start, prev = [], None, None
    for t, m in zip(times, means):
        if m == level:
            if start is None:
                start = t
            prev = t
        elif start is not None:
            segments.append((start, prev))
            start = None
    if start is not None:
        segments.append((start, prev))
    return segments


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--label', required=True, help='name for this recording, e.g. desert_resort')
    p.add_argument('--location-type', choices=common.LOCATION_TYPES, default='grass')
    p.add_argument('--seconds', type=float, default=8.0, help='how long to record after the first flash')
    p.add_argument('--intro-wait', type=float, default=common.BATTLE_INTRO_WAIT,
                   help='seconds of battle intro text before pressing Run')
    p.add_argument('--capture-delay', type=float, default=common.CAPTURE_DELAY,
                   help='seconds after the flash ends to visualize (default: the one collection uses)')
    return p.parse_args()


def main():
    args = parse_args()
    common.install_panic_key()
    level = common.LOCATION_FLASH[args.location_type]
    out = os.path.join(OUT_DIR, f"{args.label}_{datetime.now().strftime('%Y%m%d-%H%M%S')}")
    os.makedirs(os.path.join(out, 'frames'), exist_ok=True)

    print(f"Walking until an encounter ({args.location_type}: waiting for a "
          f"{'white' if level == 255 else 'black'} flash). Starting in 3 seconds...")
    time.sleep(3)
    common.focus_emulator()

    # Same trigger the collection loop uses (blinks shorter than MIN_FLASH_DURATION are ignored).
    # t = 0 is when that flash was first seen; recording starts once it has been confirmed.
    while (t0 := common.encounter_started(args.location_type)) is None:
        common.walk_step()
    common.pdi.keyUp('z')
    print(f"Flash detected. Recording {args.seconds:.0f} s...")

    times, means, frames = [], [], []
    while (t := time.monotonic() - t0) < args.seconds:
        frame = common.capture_screen()
        times.append(t)
        means.append(float(np.mean(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))))
        frames.append(frame)

    common.flee_battle(args.intro_wait)

    with open(os.path.join(out, 'timeline.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['t', 'mean_brightness', 'is_flash'])
        for t, m in zip(times, means):
            w.writerow([f'{t:.3f}', f'{m:.1f}', int(m == level)])
    for t, frame in zip(times, frames):
        small = cv2.resize(frame, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        cv2.imwrite(os.path.join(out, 'frames', f't{t:06.3f}.jpg'), small)

    segments = find_flash_segments(times, means, level)
    # Collection waits for the triggering flash to end, then capture_delay seconds.
    flash_end = segments[0][1] if segments else times[0]
    capture_at = flash_end + args.capture_delay

    # The sparkle crop where capture would start (and ~0.5 s either side).
    for name, target in [('early', capture_at - 0.5), ('now', capture_at), ('late', capture_at + 0.5)]:
        i = int(np.argmin([abs(t - target) for t in times]))
        cv2.imwrite(os.path.join(out, f'roi_{name}_t{times[i]:.2f}.jpg'), common.crop_roi(frames[i]))

    fps = len(times) / (times[-1] - times[0]) if len(times) > 1 else 0
    print(f"\nRecorded {len(times)} frames (~{fps:.0f} fps). Saved to {out}")
    print(f"Flash segments ({len(segments)}), seconds after the flash was first seen:")
    for s, e in segments:
        print(f"  {s:6.3f} - {e:6.3f}  ({(e - s) * 1000:.0f} ms)")
    print(f"Triggering flash ends at {flash_end:.3f} s; with --capture-delay {args.capture_delay} "
          f"capture starts at {capture_at:.3f} s (see roi_now_*.jpg).")
    if len(segments) > 1:
        print("Note: more than one flash. Capture is timed from the FIRST one ending; check roi_now_*.jpg.")


if __name__ == '__main__':
    main()
