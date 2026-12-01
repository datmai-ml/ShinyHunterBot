"""Evaluate a trained detector on held-out clips.

    python scripts/evaluate.py                       # data/test (locations never trained on)
    python scripts/evaluate.py --split val
    python scripts/evaluate.py --model shiny_detector_v1.pth

Reports the confusion matrix, accuracy, precision, recall, F1 and ROC-AUC, the two errors
that matter for a hunting bot (missed shinies and false alarms), a per-location breakdown,
how confident the model is (lowest shiny score vs highest normal score), and inference time.
Every clip's prediction is written to runs/eval_<split>_<time>.csv.
"""
import argparse
import csv
import os
import time
from datetime import datetime

import torch

from dataset import ShinyDataset, build_transform
from model import ShinyDetector

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(REPO_ROOT, 'data')
RUNS_DIR = os.path.join(REPO_ROOT, 'runs')


def roc_auc(labels, probs):
    """Probability that a random shiny clip scores higher than a random normal one."""
    pos = [p for p, y in zip(probs, labels) if y == 1]
    neg = [p for p, y in zip(probs, labels) if y == 0]
    if not pos or not neg:
        return float('nan')
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def location_of(batch_path, manifest):
    label, batch = os.path.normpath(batch_path).split(os.sep)[-2:]
    row = manifest.get((label, batch))
    return row['location'] if row else batch.split('_2026')[0]


def load_manifest():
    path = os.path.join(DATA_DIR, 'manifest.csv')
    if not os.path.exists(path):
        return {}
    with open(path, newline='') as f:
        return {(r['label'], r['batch']): r for r in csv.DictReader(f)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--split', default='test', help='folder under data/ to evaluate (default test)')
    p.add_argument('--model', default=os.path.join(REPO_ROOT, 'shiny_detector.pth'))
    p.add_argument('--threshold', type=float, default=0.5)
    args = p.parse_args()

    dataset = ShinyDataset(os.path.join(DATA_DIR, args.split), transform=build_transform())
    if len(dataset) == 0:
        raise SystemExit(f"No clips in data/{args.split}. Collect held-out locations with "
                         "data_collection.py --split test.")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = ShinyDetector().to(device)
    model.load_state_dict(torch.load(args.model, map_location=device, weights_only=True))
    model.eval()
    manifest = load_manifest()

    results, times = [], []
    with torch.no_grad():
        model(torch.zeros(1, *dataset[0][0].shape, device=device))  # warm-up so timings are fair
        for i, (batch_path, label) in enumerate(dataset.samples):
            frames, _ = dataset[i]
            clip = frames.unsqueeze(0).to(device)
            if device.type == 'cuda':
                torch.cuda.synchronize()
            start = time.perf_counter()
            prob = model(clip).item()
            if device.type == 'cuda':
                torch.cuda.synchronize()
            times.append((time.perf_counter() - start) * 1000)
            results.append({'clip': os.path.basename(batch_path), 'location': location_of(batch_path, manifest),
                            'label': label, 'prob': prob, 'pred': int(prob >= args.threshold)})

    labels = [r['label'] for r in results]
    probs = [r['prob'] for r in results]
    tp = sum(r['pred'] == 1 and r['label'] == 1 for r in results)
    fn = sum(r['pred'] == 0 and r['label'] == 1 for r in results)
    fp = sum(r['pred'] == 1 and r['label'] == 0 for r in results)
    tn = sum(r['pred'] == 0 and r['label'] == 0 for r in results)
    n = len(results)
    precision = tp / (tp + fp) if tp + fp else float('nan')
    recall = tp / (tp + fn) if tp + fn else float('nan')
    f1 = 2 * precision * recall / (precision + recall) if tp else 0.0

    print(f"\n=== data/{args.split}: {n} clips ({tp + fn} shiny, {fp + tn} normal) | "
          f"model {os.path.basename(args.model)} | threshold {args.threshold} ===")
    print("Confusion matrix (rows = truth):")
    print(f"               pred normal  pred shiny")
    print(f"  normal       {tn:11d}  {fp:10d}")
    print(f"  shiny        {fn:11d}  {tp:10d}")
    print(f"Accuracy {(tp + tn) / n:.2%} | Precision {precision:.2%} | Recall {recall:.2%} | "
          f"F1 {f1:.3f} | ROC-AUC {roc_auc(labels, probs):.3f}")
    print(f"Missed shinies: {fn}/{tp + fn}   False alarms: {fp}/{fp + tn}")
    shiny_probs = [p for p, y in zip(probs, labels) if y == 1]
    normal_probs = [p for p, y in zip(probs, labels) if y == 0]
    if shiny_probs and normal_probs:
        print(f"Lowest shiny score {min(shiny_probs):.4f} vs highest normal score {max(normal_probs):.4f} "
              f"({'clean separation' if min(shiny_probs) > max(normal_probs) else 'overlap'})")
    print(f"Inference: {sum(times) / len(times):.1f} ms per 60-frame clip on {device}")

    print("\nPer location:")
    for loc in sorted({r['location'] for r in results}):
        rs = [r for r in results if r['location'] == loc]
        acc = sum(r['pred'] == r['label'] for r in rs) / len(rs)
        missed = sum(r['label'] == 1 and r['pred'] == 0 for r in rs)
        alarms = sum(r['label'] == 0 and r['pred'] == 1 for r in rs)
        print(f"  {loc:20s} n={len(rs):3d}  accuracy {acc:7.2%}  missed {missed}  false alarms {alarms}")

    errors = [r for r in results if r['pred'] != r['label']]
    if errors:
        print("\nMisclassified clips:")
        for r in sorted(errors, key=lambda r: r['prob']):
            print(f"  {'shiny ' if r['label'] else 'normal'} scored {r['prob']:.4f}  {r['clip']}")

    os.makedirs(RUNS_DIR, exist_ok=True)
    out = os.path.join(RUNS_DIR, f"eval_{args.split}_{datetime.now().strftime('%Y%m%d-%H%M%S')}.csv")
    with open(out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['clip', 'location', 'label', 'prob', 'pred'])
        w.writeheader()
        w.writerows(results)
    print(f"\nPer-clip predictions: {out}")


if __name__ == '__main__':
    main()
