"""Train Model A: Wasel AI Online HTR (1D-CNN + BiLSTM + CTC) on stroke trajectories.

Supports reproducible sequence-length ablation: --target-len 128 | 192 | 256 | 384.
Uses strictly separated splits/train.csv and splits/validation.csv (test.csv stays locked!).
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from charset import WaselCharset
from models import OnlineHTRNet, OnlineModelConfig


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resample_sequence(feats: np.ndarray, target_len: int) -> np.ndarray:
    """Linearly resample (N, F) trajectory features to fixed length T."""
    n, f = feats.shape
    if n == 0:
        return np.zeros((target_len, f), dtype=np.float32)
    if n == target_len:
        return feats.astype(np.float32)
    old_idx = np.linspace(0.0, 1.0, n)
    new_idx = np.linspace(0.0, 1.0, target_len)
    out = np.empty((target_len, f), dtype=np.float32)
    for c in range(f):
        out[:, c] = np.interp(new_idx, old_idx, feats[:, c])
    return out


class TrajectoryDataset(Dataset):
    def __init__(self, csv_specs: List[Tuple[Path, Path]], charset: WaselCharset, target_len: int) -> None:
        self.samples: List[Tuple[Path, str]] = []
        self.charset = charset
        self.target_len = target_len
        for csv_path, root_dir in csv_specs:
            if not csv_path.exists():
                continue
            with csv_path.open("r", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    traj_rel = (row.get("trajectory_path") or "").strip()
                    gt = (row.get("ground_truth") or "").strip()
                    if traj_rel and gt:
                        p = root_dir / traj_rel
                        if p.exists() and len(charset.encode(gt)) > 0:
                            self.samples.append((p, gt))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, gt = self.samples[idx]
        feats = np.load(path)["features"].astype(np.float32)
        x = resample_sequence(feats, self.target_len)
        y = np.asarray(self.charset.encode(gt), dtype=np.int64)
        return torch.from_numpy(x), torch.from_numpy(y), gt


def collate_fn(batch):
    xs, ys, gts = zip(*batch)
    x_stack = torch.stack(xs, dim=0)
    target_lengths = torch.tensor([len(y) for y in ys], dtype=torch.long)
    targets = torch.cat(ys, dim=0)
    input_lengths = torch.full((len(xs),), x_stack.shape[1], dtype=torch.long)
    return x_stack, targets, input_lengths, target_lengths, list(gts)


def cer(pred: str, gt: str) -> float:
    dp = list(range(len(gt) + 1))
    for i, ca in enumerate(pred, 1):
        prev = dp[0]
        dp[0] = i
        for j, cb in enumerate(gt, 1):
            cur = dp[j]
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + (0 if ca == cb else 1))
            prev = cur
    return dp[-1] / max(1, len(gt))


def train(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    charset = WaselCharset()

    train_specs: List[Tuple[Path, Path]] = []
    if args.extra_dir:
        train_specs.append((args.extra_dir / "calliar_labels.csv", args.extra_dir))
    train_specs.append((args.dataset / "splits" / "train.csv", args.dataset))

    train_ds = TrajectoryDataset(train_specs, charset, args.target_len)
    val_ds = TrajectoryDataset([(args.dataset / "splits" / "validation.csv", args.dataset)], charset, args.target_len)
    if len(train_ds) == 0:
        raise SystemExit("No labeled trajectory samples found in splits/train.csv or --extra-dir")

    val_source = "real_validation_csv"
    if len(val_ds) == 0 and args.val_split_ratio > 0 and len(train_ds) >= 50:
        val_count = min(400, max(20, int(round(len(train_ds) * args.val_split_ratio))))
        idxs = list(range(len(train_ds)))
        random.Random(args.seed).shuffle(idxs)
        val_idxs, tr_idxs = idxs[:val_count], idxs[val_count:]
        val_ds = torch.utils.data.Subset(train_ds, val_idxs)
        train_ds = torch.utils.data.Subset(train_ds, tr_idxs)
        val_source = "auto_split_from_train"
        print(f"[TrainOnline] No real validation.csv; using auto val split: train={len(train_ds)}, val={len(val_ds)}", flush=True)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn) if len(val_ds) else None

    cfg = OnlineModelConfig(
        input_dim=11,
        num_classes=charset.num_classes,
        hidden=args.hidden,
        target_len=args.target_len,
    )
    model = OnlineHTRNet(cfg).to(device)
    criterion = nn.CTCLoss(blank=0, zero_infinity=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    args.out.mkdir(parents=True, exist_ok=True)
    best_score = float("inf")
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for x, targets, in_lens, tgt_lens, _ in train_loader:
            x, targets = x.to(device), targets.to(device)
            optimizer.zero_grad()
            logits = model(x)  # (B, T, C)
            log_probs = logits.log_softmax(dim=-1).transpose(0, 1)  # (T, B, C)
            loss = criterion(log_probs, targets, in_lens, tgt_lens)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total_loss += float(loss.item())

        avg_loss = total_loss / max(1, len(train_loader))
        val_cer = None
        if val_loader:
            model.eval()
            cers = []
            with torch.no_grad():
                for x, _, _, _, gts in val_loader:
                    preds = model(x.to(device)).argmax(dim=-1).cpu().numpy()
                    for p_ids, gt in zip(preds, gts):
                        cers.append(cer(charset.decode_greedy(p_ids), gt))
            val_cer = sum(cers) / max(1, len(cers))
            score = val_cer
        else:
            score = avg_loss

        history.append({"epoch": epoch, "train_loss": round(avg_loss, 4), "val_cer": round(val_cer, 4) if val_cer is not None else None})
        print(f"Epoch {epoch:03d}/{args.epochs} | loss={avg_loss:.4f} | val_cer={val_cer if val_cer is not None else 'N/A'}")

        if score <= best_score:
            best_score = score
            torch.save({
                "model_type": "online",
                "config": cfg.to_dict(),
                "charset": charset.chars,
                "state_dict": model.state_dict(),
                "best_score": best_score,
            }, args.out / "best_online.pt")

    (args.out / "train_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Wasel AI Model A (Online 1D-CNN+BiLSTM+CTC).")
    parser.add_argument("--dataset", type=Path, default=Path(__file__).resolve().parent.parent / "dataset")
    parser.add_argument("--extra-dir", type=Path, default=None, help="Optional extra online trajectory dir (e.g. dataset/calliar)")
    parser.add_argument("--val-split-ratio", type=float, default=0.08, help="Auto validation split ratio when validation.csv is empty")
    parser.add_argument("--out", type=Path, default=Path("runs/model_a_online"))
    parser.add_argument("--target-len", type=int, default=192, choices=[128, 192, 256, 384])
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
