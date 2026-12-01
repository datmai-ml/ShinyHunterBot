"""Train the shiny detector on data/train, validating on data/val after every epoch.

    python scripts/train.py
    python scripts/train.py --epochs 20 --lr 0.0005

The checkpoint with the LOWEST validation loss is saved (not just the last epoch) to
shiny_detector.pth, the file hunt.py and evaluate.py load by default. Training stops early
after --patience epochs without improvement. Every epoch is logged to
runs/train_<time>.csv for plotting training curves. Ctrl+C is safe: the best checkpoint
is already on disk.
"""
import argparse
import csv
import os
import random
import time
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from model import ShinyDetector
from dataset import ShinyDataset, build_transform

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS_DIR = os.path.join(REPO_ROOT, 'runs')


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--epochs', type=int, default=15)
    p.add_argument('--lr', type=float, default=0.001)
    p.add_argument('--batch-size', type=int, default=4)
    p.add_argument('--seed', type=int, default=0, help='for reproducible runs')
    p.add_argument('--workers', type=int, default=0,
                   help='data loading processes (default 0 = load in the main process). Each worker '
                        'loads its own copy of torch + the ROCm/CUDA DLLs, which can exhaust the '
                        'Windows paging file (WinError 1455)')
    p.add_argument('--patience', type=int, default=4,
                   help='stop after this many epochs without a better val loss (0 = never stop early)')
    p.add_argument('--out', default=os.path.join(REPO_ROOT, 'shiny_detector.pth'),
                   help='where to save the best checkpoint')
    return p.parse_args()


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train():
    args = parse_args()
    seed_everything(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == 'cuda' else ''))

    transform = build_transform()

    train_dataset = ShinyDataset(root_dir=os.path.join(REPO_ROOT, 'data', 'train'), transform=transform)
    val_dataset = ShinyDataset(root_dir=os.path.join(REPO_ROOT, 'data', 'val'), transform=transform)
    if len(train_dataset) == 0 or len(val_dataset) == 0:
        raise SystemExit("data/train and data/val both need clips. Collect some with data_collection.py first.")

    # On Windows each worker is a fresh Python process that re-imports torch and the large
    # ROCm/CUDA DLLs, so workers are off by default. If enabled, persistent_workers keeps
    # them alive across epochs instead of re-spawning them (and reloading DLLs) every epoch.
    loader_opts = dict(batch_size=args.batch_size, num_workers=args.workers,
                       persistent_workers=args.workers > 0)
    train_loader = DataLoader(train_dataset, shuffle=True, **loader_opts)
    val_loader = DataLoader(val_dataset, shuffle=False, **loader_opts)

    loss_func = nn.BCELoss()
    model = ShinyDetector().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    os.makedirs(RUNS_DIR, exist_ok=True)
    log_path = os.path.join(RUNS_DIR, f"train_{datetime.now().strftime('%Y%m%d-%H%M%S')}.csv")
    with open(log_path, 'w', newline='') as f:
        csv.writer(f).writerow(['epoch', 'train_loss', 'val_loss', 'val_accuracy', 'seconds', 'saved'])

    best_val_loss = float('inf')
    best_epoch = None
    for epoch in range(args.epochs):
        start = time.time()
        model.train()
        total_train_loss = 0.0
        for batch_idx, (frames, labels) in enumerate(train_loader):
            frames = frames.to(device)
            labels = labels.to(device)
            train_outputs = model(frames)
            loss = loss_func(train_outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_train_loss += loss.item()

        avg_train_loss = total_train_loss / len(train_loader)

        model.eval()
        total_val_loss = 0
        correct = 0
        total = 0
        with torch.no_grad():
            for frames, labels in val_loader:
                frames = frames.to(device)
                labels = labels.to(device)
                val_outputs = model(frames)
                loss = loss_func(val_outputs, labels)
                total_val_loss += loss.item()

                predictions = (val_outputs > 0.5).float() # probability of shiny. if model guesses > 0.5, then shiny.
                correct += (predictions == labels).sum().item()
                total += labels.size(0)
        avg_val_loss = total_val_loss / len(val_loader)
        accuracy = correct / total

        saved = avg_val_loss < best_val_loss
        if saved:
            best_val_loss, best_epoch = avg_val_loss, epoch + 1
            torch.save(model.state_dict(), args.out)
        seconds = time.time() - start

        print(f"Epoch {epoch+1}/{args.epochs}  ({seconds:.0f}s)")
        print(f"  Train Loss: {avg_train_loss:.4f}")
        print(f"  Val Loss: {avg_val_loss:.4f}{'  <- best so far, saved' if saved else ''}")
        print(f"  Val Accuracy: {accuracy:.2%}")
        with open(log_path, 'a', newline='') as f:
            csv.writer(f).writerow([epoch + 1, f'{avg_train_loss:.5f}', f'{avg_val_loss:.5f}',
                                    f'{accuracy:.4f}', f'{seconds:.1f}', int(saved)])
        if args.patience and epoch + 1 - best_epoch >= args.patience:
            print(f"\nNo improvement for {args.patience} epochs: stopping early.")
            break

    print(f"\nTraining complete! Best epoch {best_epoch} (val loss {best_val_loss:.4f}) saved to {args.out}")
    print(f"Training log: {log_path}")


if __name__ == '__main__':
    train()
