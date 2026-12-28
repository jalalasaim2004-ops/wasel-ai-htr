"""Train Model B: Wasel AI Image HTR (Lite-CRNN + CTC) on grayscale line images.

Supports mixing synthetic pretraining data + real train.csv samples.
NEVER reads splits/test.csv during training.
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
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset

from charset import WaselCharset
from models import ImageModelConfig, LiteCRNN


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class ImageLineDataset(Dataset):
    def __init__(self, csv_specs: List[Tuple[Path, Path]], charset: WaselCharset, height: int = 64) -> None:
        self.samples: List[Tuple[Path, str]] = []
        self.charset = charset
        self.height = height
        for csv_path, root_dir in csv_specs:
            if not csv_path.exists():
                continue
            with csv_path.open("r", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    rel = (row.get("processed_image_path") or row.get("image_path") or "").strip()
                    gt = (row.get("ground_truth") or "").strip()
                    if rel and gt:
                        p = root_dir / rel
                        if p.exists() and len(charset.encode(gt)) > 0:
                            self.samples.append((p, gt))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, gt = self.samples[idx]
        img = Image.open(path).convert("L")
        w, h = img.size
        new_w = max(16, int(round(w * self.height / max(1, h))))
        new_w = min(new_w, 1024)
        img = img.resize((new_w, self.height), Image.Resampling.BILINEAR)
        arr = 1.0 - np.asarray(img, dtype=np.float32) / 255.0  # ink ~1, bg ~0
        y = np.asarray(self.charset.encode(gt), dtype=np.int64)
        return torch.from_numpy(arr), torch.from_numpy(y), gt


def collate_fn(batch):
    imgs, ys, gts = zip(*batch)
    max_w = max(im.shape[1] for im in imgs)
    max_w = -(-max_w // 4) * 4  # multiple of horizontal stride 4
    padded = torch.zeros((len(imgs), 1, imgs[0].shape[0], max_w), dtype=torch.float32)
    in_lens = []
    for i, im in enumerate(imgs):
        padded[i, 0, :, :im.shape[1]] = im
        in_lens.append(im.shape[1] // 4)
    target_lengths = torch.tensor([len(y) for y in ys], dtype=torch.long)
    targets = torch.cat(ys, dim=0)
    return padded, targets, torch.tensor(in_lens, dtype=torch.long), target_lengths, list(gts)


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
    if args.synthetic_dir:
        train_specs.append((args.synthetic_dir / "synthetic_labels.csv", args.synthetic_dir))
    train_specs.append((args.dataset / "splits" / "train.csv", args.dataset))

    train_ds = ImageLineDataset(train_specs, charset, height=64)
    val_ds = ImageLineDataset([(args.dataset / "splits" / "validation.csv", args.dataset)], charset, height=64)
    if len(train_ds) == 0:
        raise SystemExit("No training images found.")

    val_source = "real_validation_csv"
    if len(val_ds) == 0 and args.val_split_ratio > 0 and len(train_ds) >= 50:
        val_count = min(500, max(20, int(round(len(train_ds) * args.val_split_ratio))))
        idxs = list(range(len(train_ds)))
        random.Random(args.seed).shuffle(idxs)
        val_idxs, tr_idxs = idxs[:val_count], idxs[val_count:]
        val_ds = torch.utils.data.Subset(train_ds, val_idxs)
        train_ds = torch.utils.data.Subset(train_ds, tr_idxs)
        val_source = "auto_split_from_train"
        print(f"[TrainImage] No real validation.csv; using auto val split: train={len(train_ds)}, val={len(val_ds)}", flush=True)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn) if len(val_ds) else None

    cfg = ImageModelConfig(num_classes=charset.num_classes, height=64, hidden=args.hidden, seq=args.seq)
    model = LiteCRNN(cfg).to(device)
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

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(avg_loss, 4),
                "val_cer": round(val_cer, 4) if val_cer is not None else None,
                "val_source": val_source if val_cer is not None else None,
            }
        )
        val_str = f"{val_cer:.4f}" if val_cer is not None else "N/A"
        print(f"Epoch {epoch:03d}/{args.epochs} | loss={avg_loss:.4f} | val_cer={val_str} ({val_source if val_cer is not None else 'none'})")

        if score <= best_score:
            best_score = score
            torch.save({
                "model_type": "image",
                "config": cfg.to_dict(),
                "charset": charset.chars,
                "state_dict": model.state_dict(),
                "best_score": best_score,
            }, args.out / "best_image.pt")

    (args.out / "train_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Wasel AI Model B (Image Lite-CRNN + CTC).")
    parser.add_argument("--dataset", type=Path, default=Path(__file__).resolve().parent.parent / "dataset")
    parser.add_argument("--synthetic-dir", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=Path("runs/model_b_image"))
    parser.add_argument("--seq", type=str, default="conv", choices=["conv", "lstm"])
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-split-ratio", type=float, default=0.08, help="Auto validation split ratio when validation.csv is empty")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
