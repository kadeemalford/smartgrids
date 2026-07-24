#!/usr/bin/env python3
"""Reconstruct DAS samples with a trained VQ-VAE checkpoint.

This script is intended for downstream experiments that need decoded samples,
not only aggregate reconstruction metrics. It preserves the NPZ sample layout
used by the detection pipeline: a reconstructed array is written as ``data`` and
metadata arrays are copied when present.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vqvae.evaluate_vqvae import (  # noqa: E402
    correlation_coefficient,
    denormalize_array,
    load_checkpoint_config,
    normalize_array,
)
from vqvae.train_vqvae import VQVAE, compute_metrics, estimate_compression_ratio  # noqa: E402


EPS = 1e-6


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Reconstruct samples with a trained VQ-VAE checkpoint.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--manifest-out", type=Path, required=True)
    parser.add_argument("--metrics-csv", type=Path, default=None)
    parser.add_argument("--summary-json", type=Path, default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--normalize", choices=["none", "per-sample", "per-channel"], default=None)
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as fp:
        return list(csv.DictReader(fp))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    fieldnames: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                fieldnames.append(key)
                seen.add(key)
    with path.open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def resolve_sample_path(sample_path_text: str, manifest_path: Path) -> Path:
    sample_path = Path(sample_path_text)
    candidates = [sample_path]
    if not sample_path.is_absolute():
        candidates.extend([Path.cwd() / sample_path, manifest_path.parent / sample_path, manifest_path.parent / sample_path.name])
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    raise FileNotFoundError(f"Sample listed in manifest was not found: {sample_path_text}")


def load_npz_payload(path: Path) -> tuple[np.ndarray, dict[str, Any]]:
    if path.suffix == ".npy":
        return np.asarray(np.load(path), dtype=np.float32), {}
    if path.suffix != ".npz":
        raise ValueError(f"Unsupported sample format: {path}")
    with np.load(path, allow_pickle=False) as payload:
        if "data" not in payload:
            raise ValueError(f"NPZ sample does not contain a 'data' array: {path}")
        data = np.asarray(payload["data"], dtype=np.float32)
        extras = {key: payload[key] for key in payload.files if key != "data"}
    return data, extras


def build_model(config: dict[str, object], checkpoint: dict[str, object], device: torch.device) -> VQVAE:
    model = VQVAE(
        in_channels=1,
        base_channels=int(config["base_channels"]),
        embedding_dim=int(config["embedding_dim"]),
        num_embeddings=int(config["num_embeddings"]),
        downsample_levels=int(config["downsample_levels"]),
        commitment_cost=float(config.get("commitment_cost", 0.25)),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def rms_value(array: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(array, dtype=np.float64))))


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    metrics_csv = args.metrics_csv or args.output_dir.parent / "reconstruction_metrics.csv"
    summary_json = args.summary_json or args.output_dir.parent / "reconstruction_summary.json"

    device = torch.device(args.device)
    checkpoint, config = load_checkpoint_config(args.checkpoint, device)
    normalize = args.normalize if args.normalize is not None else str(config.get("normalize", "per-sample"))
    input_bits = int(config.get("input_bits", 32))
    use_amp = bool(config.get("amp", False)) and device.type == "cuda"
    model = build_model(config, checkpoint, device)

    manifest_rows = read_csv_rows(args.manifest)
    if args.limit is not None:
        manifest_rows = manifest_rows[: args.limit]

    output_manifest_rows: list[dict[str, Any]] = []
    metric_rows: list[dict[str, Any]] = []
    unique_codes: set[int] = set()

    with torch.no_grad():
        for row in manifest_rows:
            sample_id = row.get("sample_id") or Path(row["sample_path"]).stem
            source_path = resolve_sample_path(row["sample_path"], args.manifest)
            raw_array, extras = load_npz_payload(source_path)
            norm_array, norm_stats = normalize_array(raw_array, normalize)
            tensor = torch.from_numpy(norm_array.copy()).unsqueeze(0).unsqueeze(0).to(device, non_blocking=True)

            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                recon, _, indices, _ = model(tensor)

            recon_norm = recon[0, 0].detach().cpu().numpy().astype(np.float32, copy=False)
            recon_array = denormalize_array(recon_norm, normalize, norm_stats)
            error = raw_array - recon_array
            mse = float(np.mean(np.square(error, dtype=np.float64)))
            rmse = float(math.sqrt(mse))
            mae = float(np.mean(np.abs(error, dtype=np.float64)))
            rms = rms_value(raw_array)
            corr = correlation_coefficient(raw_array, recon_array)
            metrics = compute_metrics(tensor, recon, indices, model.num_embeddings)
            compression_ratio = estimate_compression_ratio(tensor, indices, model.num_embeddings, input_bits)
            indices_cpu = indices.detach().cpu().numpy().astype(np.int64)
            unique_codes.update(np.unique(indices_cpu).tolist())

            output_path = args.output_dir / f"{sample_id}.npz"
            metadata_json = extras.get("metadata_json")
            metadata: dict[str, Any] = {}
            if metadata_json is not None:
                metadata_text = str(np.asarray(metadata_json).item())
                try:
                    metadata = json.loads(metadata_text)
                except json.JSONDecodeError:
                    metadata = {"source_metadata_json": metadata_text}
            metadata.update(
                {
                    "vqvae_reconstruction": True,
                    "vqvae_checkpoint": str(args.checkpoint),
                    "vqvae_normalize": normalize,
                    "source_sample_path": str(source_path),
                    "reconstruction_corr_coef": corr,
                    "reconstruction_rmse": rmse,
                }
            )
            save_payload = dict(extras)
            save_payload["metadata_json"] = json.dumps(metadata, sort_keys=True)
            np.savez_compressed(output_path, data=recon_array.astype(np.float32, copy=False), **save_payload)

            manifest_out = dict(row)
            manifest_out["sample_path"] = str(output_path.resolve())
            manifest_out["source_sample_path"] = str(source_path)
            manifest_out["vqvae_checkpoint"] = str(args.checkpoint)
            output_manifest_rows.append(manifest_out)

            metric_rows.append(
                {
                    "sample_id": sample_id,
                    "source_sample_path": str(source_path),
                    "reconstructed_sample_path": str(output_path.resolve()),
                    "num_channels": raw_array.shape[0],
                    "num_time_samples": raw_array.shape[1],
                    "mse_denorm": mse,
                    "rmse_denorm": rmse,
                    "mae_denorm": mae,
                    "rmse_rel": rmse / (rms + EPS),
                    "corr_coef": corr,
                    "snr_db": metrics["snr_db"],
                    "psnr_db": metrics["psnr_db"],
                    "code_usage": metrics["code_usage"],
                    "compression_ratio": compression_ratio,
                    "unique_codes": int(np.unique(indices_cpu).size),
                }
            )

    write_csv(args.manifest_out, output_manifest_rows)
    write_csv(metrics_csv, metric_rows)

    numeric_keys = [
        "mse_denorm",
        "rmse_denorm",
        "mae_denorm",
        "rmse_rel",
        "corr_coef",
        "snr_db",
        "psnr_db",
        "code_usage",
        "compression_ratio",
        "unique_codes",
    ]
    summary: dict[str, Any] = {
        "checkpoint": str(args.checkpoint),
        "manifest": str(args.manifest),
        "manifest_out": str(args.manifest_out),
        "output_dir": str(args.output_dir),
        "normalize": normalize,
        "num_samples": len(metric_rows),
        "global_unique_codes": len(unique_codes),
        "num_embeddings": model.num_embeddings,
        "global_code_usage": len(unique_codes) / model.num_embeddings if model.num_embeddings else 0.0,
    }
    for key in numeric_keys:
        values = np.asarray([float(row[key]) for row in metric_rows], dtype=np.float64)
        summary[f"{key}_mean"] = float(values.mean()) if values.size else None
        summary[f"{key}_median"] = float(np.median(values)) if values.size else None
    summary_json.parent.mkdir(parents=True, exist_ok=True)
    summary_json.write_text(json.dumps(summary, indent=2, sort_keys=True))
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
