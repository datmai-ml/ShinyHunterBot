"""Scan the dataset for bad clips before training.

    python scripts/check_data.py                 # scan, print flags, write data/quality_report.csv
    python scripts/check_data.py --sheets        # also save contact sheets of flagged clips to qa/

Per clip it measures:
  sparkle_score  how many bright-cyan "sparkle star" pixels appear at the peak, minus the
                 clip's typical (median) amount, so a static cyan background like water
                 doesn't count. Shiny clips should be high, normal clips near 0.
  flash_frames   frames that are almost solid white or black (captured mid-transition)
  frames         should be FRAMES_PER_BATCH (60)

Flags: shiny clip without sparkles, normal clip with sparkles, flash frames, wrong frame
count, exact duplicate clips, and clips whose brightness is far from their location's usual.
"""
import argparse
import csv
import glob
import hashlib
import os
import random

import cv2
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(REPO_ROOT, 'data')
QA_DIR = os.path.join(REPO_ROOT, 'qa')
FRAMES_PER_BATCH = 60


def cyan_pixels(img):
    b, g, r = (img[..., i].astype(np.int16) for i in range(3))
    return int(((b > 200) & (g > 200) & (r < 140)).sum())


def scan_clip(folder):
    files = sorted(glob.glob(os.path.join(folder, '*.png')))
    cyan, bright, flash = [], [], 0
    digest = hashlib.md5()
    for f in files:
        img = cv2.imread(f)
        if img is None:
            continue
        m = float(img.mean())
        bright.append(m)
        cyan.append(cyan_pixels(img))
        flash += m >= 250 or m <= 5
        digest.update(img[::8, ::8].tobytes())
    cyan = np.array(cyan) if cyan else np.zeros(1)
    return {
        'frames': len(files),
        'sparkle_score': int(cyan.max() - np.median(cyan)),
        'peak_frame': int(cyan.argmax()),
        'flash_frames': int(flash),
        'brightness': round(float(np.median(bright)) if bright else 0.0, 1),
        'hash': digest.hexdigest(),
    }


def load_manifest():
    path = os.path.join(DATA_DIR, 'manifest.csv')
    if not os.path.exists(path):
        return {}
    with open(path, newline='') as f:
        return {(r['label'], r['batch']): r for r in csv.DictReader(f)}


def contact_sheet(rows, path, per_sheet=10, picks=(0, 15, 30, 45, 59), scale=0.5):
    """One row per clip: 5 frames side by side, label text on the left."""
    sheets = []
    for start in range(0, len(rows), per_sheet):
        strips = []
        for r in rows[start:start + per_sheet]:
            files = sorted(glob.glob(os.path.join(r['folder'], '*.png')))
            idx = sorted(set([i for i in picks if i < len(files)] + [min(r['peak_frame'], len(files) - 1)]))
            imgs = [cv2.resize(cv2.imread(files[i]), None, fx=scale, fy=scale) for i in idx]
            strip = np.hstack(imgs)
            tag = np.full((strip.shape[0], 260, 3), 255, np.uint8)
            lines = [r['label'].upper(), r['batch'][:30], r['batch'][30:60],
                     f"sparkle {r['sparkle_score']}  flash {r['flash_frames']}", r.get('flags', '')[:34]]
            for i, line in enumerate(lines):
                cv2.putText(tag, line, (4, 16 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1)
            strips.append(np.hstack([tag, strip]))
        width = max(s.shape[1] for s in strips)
        strips = [np.pad(s, ((0, 0), (0, width - s.shape[1]), (0, 0)), constant_values=255) for s in strips]
        out = f"{path}_{start // per_sheet + 1:02d}.png"
        cv2.imwrite(out, np.vstack(strips))
        sheets.append(out)
    return sheets


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--threshold', type=int, default=300,
                   help='sparkle_score at or above this means "sparkles present" (default 300)')
    p.add_argument('--sheets', action='store_true', help='save contact sheets of flagged clips to qa/')
    p.add_argument('--sample', type=int, default=0, help='also save a sheet of N random clips')
    args = p.parse_args()

    manifest = load_manifest()
    rows = []
    folders = sorted(d for d in glob.glob(os.path.join(DATA_DIR, '*', '*', '*')) if os.path.isdir(d))
    for i, folder in enumerate(folders, 1):
        split, label, batch = folder.replace(os.sep, '/').split('/')[-3:]
        m = manifest.get((label, batch), {})
        rows.append({'split': split, 'label': label, 'batch': batch, 'folder': folder,
                     'location': m.get('location', batch.split('_2026')[0]),
                     'location_type': m.get('location_type', ''), **scan_clip(folder)})
        if i % 50 == 0:
            print(f"scanned {i}/{len(folders)} clips...")

    # Brightness outliers relative to each location's own median (robust z-score).
    by_loc = {}
    for r in rows:
        by_loc.setdefault(r['location'], []).append(r['brightness'])
    seen = {}
    for r in rows:
        flags = []
        has_sparkle = r['sparkle_score'] >= args.threshold
        if r['label'] == 'sparkle' and not has_sparkle:
            flags.append('shiny_without_sparkle')
        if r['label'] == 'normal' and has_sparkle:
            flags.append('normal_with_sparkle')
        if r['flash_frames']:
            flags.append(f"flash_frames={r['flash_frames']}")
        if r['frames'] != FRAMES_PER_BATCH:
            flags.append(f"frames={r['frames']}")
        b = np.array(by_loc[r['location']])
        mad = np.median(np.abs(b - np.median(b))) or 1.0
        # Needs to be unusual for the location AND a big absolute jump: a pale species in a
        # dark forest moves brightness by ~10 levels, a mid-transition capture by far more.
        diff = abs(r['brightness'] - np.median(b))
        if diff / mad > 6 and diff > 20:
            flags.append('brightness_outlier')
        if r['hash'] in seen:
            flags.append(f"duplicate_of={seen[r['hash']]}")
        seen.setdefault(r['hash'], r['batch'])
        if (r['label'], r['batch']) not in manifest:
            flags.append('not_in_manifest')
        r['flags'] = ' '.join(flags)

    report = os.path.join(DATA_DIR, 'quality_report.csv')
    cols = ['split', 'label', 'location', 'location_type', 'batch', 'frames', 'sparkle_score',
            'peak_frame', 'flash_frames', 'brightness', 'flags']
    with open(report, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)

    print(f"\nScanned {len(rows)} clips. Sparkle score by label and location (min / median / max):")
    for label in ('sparkle', 'normal'):
        for loc in sorted(by_loc):
            s = [r['sparkle_score'] for r in rows if r['label'] == label and r['location'] == loc]
            if s:
                print(f"  {label:7s} {loc:20s} n={len(s):3d}  {min(s):5d} / {int(np.median(s)):5d} / {max(s):5d}")
    flagged = [r for r in rows if r['flags']]
    print(f"\nFlagged {len(flagged)} clips (threshold {args.threshold}):")
    for r in flagged:
        print(f"  {r['split']}/{r['label']}/{r['batch']}: {r['flags']} (sparkle {r['sparkle_score']})")
    print(f"\nFull report: {report}")

    if args.sheets or args.sample:
        os.makedirs(QA_DIR, exist_ok=True)
        for f in glob.glob(os.path.join(QA_DIR, '*.png')):
            os.remove(f)
        sheets = []
        if args.sheets and flagged:
            sheets += contact_sheet(flagged, os.path.join(QA_DIR, 'flagged'))
        if args.sample:
            pool = [r for r in rows if not r['flags']]
            sample = random.Random(0).sample(pool, min(args.sample, len(pool)))
            sheets += contact_sheet(sample, os.path.join(QA_DIR, 'sample'))
        print("Contact sheets:\n  " + "\n  ".join(sheets))


if __name__ == '__main__':
    main()
