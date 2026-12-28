"""Export Wasel AI PyTorch checkpoints (Model A / Model B) to ONNX + INT8 dynamic quantization."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from models import ImageModelConfig, LiteCRNN, OnlineHTRNet, OnlineModelConfig


def export_checkpoint(ckpt_path: Path, out_dir: Path, quantize_int8: bool = True) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model_type = ckpt["model_type"]
    charset = ckpt["charset"]
    cfg_dict = ckpt["config"]

    if model_type == "online":
        cfg = OnlineModelConfig(**cfg_dict)
        model = OnlineHTRNet(cfg)
        dummy = torch.randn(1, cfg.target_len, cfg.input_dim)
        dynamic_axes = {"input": {0: "batch", 1: "seq_len"}, "logits": {0: "batch", 1: "seq_len"}}
        extra_meta = {"target_len": cfg.target_len, "input_dim": cfg.input_dim}
    elif model_type == "image":
        cfg = ImageModelConfig(**cfg_dict)
        model = LiteCRNN(cfg)
        dummy = torch.randn(1, 1, cfg.height, 256)
        dynamic_axes = {"input": {0: "batch", 3: "width"}, "logits": {0: "batch", 1: "time"}}
        extra_meta = {"height": cfg.height, "downsample": 4}
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    fp32_path = out_dir / f"{model_type}_fp32.onnx"
    export_kwargs = dict(
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes=dynamic_axes,
        opset_version=17,
    )
    try:
        torch.onnx.export(model, dummy, str(fp32_path), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(model, dummy, str(fp32_path), **export_kwargs)

    result = {
        "model_type": model_type,
        "fp32_onnx": str(fp32_path),
        "fp32_mb": round(fp32_path.stat().st_size / (1024 * 1024), 3),
    }

    if quantize_int8:
        from onnxruntime.quantization import QuantType, quantize_dynamic
        int8_path = out_dir / f"{model_type}_int8_dynamic.onnx"
        quantize_dynamic(str(fp32_path), str(int8_path), weight_type=QuantType.QInt8)
        result["int8_onnx"] = str(int8_path)
        result["int8_mb"] = round(int8_path.stat().st_size / (1024 * 1024), 3)

    sidecar = {
        "model_type": model_type,
        "charset": charset,
        "script": "mixed_ar_en",
        "rtl": False,
        "version": "1.0.0",
        **extra_meta,
    }
    sidecar_path = out_dir / f"{model_type}_meta.json"
    sidecar_path.write_text(json.dumps(sidecar, ensure_ascii=False, indent=2), encoding="utf-8")
    result["meta_json"] = str(sidecar_path)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Wasel AI HTR checkpoint to ONNX + INT8.")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--out", type=Path, default=Path("exported_models"))
    parser.add_argument("--no-int8", action="store_true")
    args = parser.parse_args()
    print(json.dumps(export_checkpoint(args.checkpoint, args.out, not args.no_int8), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
