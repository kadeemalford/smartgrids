#!/usr/bin/env python3
"""Evaluate a trained VQ-VAE checkpoint on DAS channel-time samples.

Loads a checkpoint from train_vqvae.py, reconstructs samples, writes summary
metrics, per-sample metrics, latent code stats, and visualization images for
raw/reconstruction/error without extra plotting dependencies.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from train_vqvae import DASSampleDataset, VQVAE, compute_metrics, estimate_compression_ratio


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained VQ-VAE checkpoint.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--samples-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--normalize", choices=["none", "per-sample", "per-channel"], default=None)
    parser.add_argument("--crop-time", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None, help="Evaluate at most this many samples.")
    parser.add_argument("--save-images", type=int, default=16, help="How many sample visualizations to save.")
    parser.add_argument("--image-percentile", type=float, default=99.0, help="Symmetric percentile for image clipping.")
    return parser.parse_args()


def write_pgm(path: Path, image: np.ndarray) -> None:
    image_uint8 = np.clip(np.rint(image), 0, 255).astype(np.uint8)
    height, width = image_uint8.shape
    header = f"P5\n{width} {height}\n255\n".encode("ascii")
    with path.open("wb") as fp:
        fp.write(header)
        fp.write(image_uint8.tobytes())


def to_grayscale_image(array: np.ndarray, percentile: float) -> np.ndarray:
    scale = np.percentile(np.abs(array), percentile)
    if not np.isfinite(scale) or scale <= 0:
        scale = 1.0
    normalized = np.clip(array / scale, -1.0, 1.0)
    return (normalized + 1.0) * 127.5


def load_checkpoint_config(checkpoint_path: Path, device: torch.device) -> tuple[dict[str, object], dict[str, object]]:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = checkpoint.get("config")
    if not isinstance(config, dict):
        raise ValueError(f"Checkpoint {checkpoint_path} does not contain a valid config dictionary")
    return checkpoint, config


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


def append_csv(path: Path, row: dict[str, object], write_header: bool) -> None:
    with path.open("a", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def main() -> int:
    args = parse_args()
    device = torch.device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results_dir = args.output_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    image_dir = results_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)

    checkpoint, config = load_checkpoint_config(args.checkpoint, device)
    normalize = args.normalize if args.normalize is not None else str(config.get("normalize", "per-sample"))
    crop_time = args.crop_time if args.crop_time is not None else config.get("crop_time")
    crop_time = int(crop_time) if crop_time is not None else None
    input_bits = int(config.get("input_bits", 32))
    use_amp = bool(config.get("amp", False)) and device.type == "cuda"

    dataset = DASSampleDataset(args.samples_dir, normalize=normalize, crop_time=crop_time)
    sample_records = list(enumerate(dataset.samples))
    if args.limit is not None:
        sample_records = sample_records[: args.limit]

    model = build_model(config, checkpoint, device)

    summary_totals = {
        "loss": 0.0,
        "recon_loss": 0.0,
        "vq_loss": 0.0,
        "mse": 0.0,
        "mae": 0.0,
        "snr_db": 0.0,
        "psnr_db": 0.0,
        "perplexity": 0.0,
        "code_usage": 0.0,
        "compression_ratio": 0.0,
    }
    unique_codes: set[int] = set()
    per_sample_path = results_dir / "per_sample_metrics.csv"
    write_header = True

    print(f"Checkpoint: {args.checkpoint}")
    print(f"Samples dir: {args.samples_dir}")
    print(f"Samples to evaluate: {len(sample_records)}")
    print(f"Device: {device}")
    print(f"AMP: {'enabled' if use_amp else 'disabled'}")

    with torch.no_grad():
        for sample_index, (dataset_index, sample_path) in enumerate(tqdm(sample_records, desc="eval"), start=1):
            tensor = dataset[dataset_index].unsqueeze(0).to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                recon, vq_loss, indices, perplexity = model(tensor)
                recon_loss = 0.5 * F.mse_loss(recon, tensor) + 0.5 * F.l1_loss(recon, tensor)
                loss = recon_loss + vq_loss

            metrics = compute_metrics(tensor, recon, indices, model.num_embeddings)
            compression_ratio = estimate_compression_ratio(tensor, indices, model.num_embeddings, input_bits)
            for key, value in metrics.items():
                summary_totals[key] += value
            summary_totals["loss"] += float(loss.item())
            summary_totals["recon_loss"] += float(recon_loss.item())
            summary_totals["vq_loss"] += float(vq_loss.item())
            summary_totals["perplexity"] += float(perplexity.item())
            summary_totals["compression_ratio"] += compression_ratio

            indices_cpu = indices.detach().cpu().numpy().astype(np.int64)
            unique_codes.update(np.unique(indices_cpu).tolist())
            row = {
                "sample_index": sample_index - 1,
                "sample_path": str(sample_path),
                "loss": float(loss.item()),
                "recon_loss": float(recon_loss.item()),
                "vq_loss": float(vq_loss.item()),
                "mse": metrics["mse"],
                "mae": metrics["mae"],
                "snr_db": metrics["snr_db"],
                "psnr_db": metrics["psnr_db"],
                "perplexity": float(perplexity.item()),
                "code_usage": metrics["code_usage"],
                "compression_ratio": compression_ratio,
                "unique_codes": int(np.unique(indices_cpu).size),
            }
            append_csv(per_sample_path, row, write_header)
            write_header = False

            if sample_index <= args.save_images:
                x_np = tensor[0, 0].detach().cpu().numpy()
                recon_np = recon[0, 0].detach().cpu().numpy()
                error_np = x_np - recon_np
                prefix = image_dir / f"sample_{sample_index - 1:04d}"
                write_pgm(prefix.with_name(prefix.name + "_raw.pgm"), to_grayscale_image(x_np, args.image_percentile))
                write_pgm(prefix.with_name(prefix.name + "_recon.pgm"), to_grayscale_image(recon_np, args.image_percentile))
                write_pgm(prefix.with_name(prefix.name + "_error.pgm"), to_grayscale_image(error_np, args.image_percentile))
                np.savez_compressed(
                    prefix.with_name(prefix.name + "_arrays.npz"),
                    raw=x_np,
                    recon=recon_np,
                    error=error_np,
                    indices=indices_cpu,
                )

    n_samples = max(len(sample_records), 1)
    summary = {key: value / n_samples for key, value in summary_totals.items()}
    summary["num_samples"] = len(sample_records)
    summary["num_saved_images"] = min(len(sample_records), args.save_images)
    summary["global_code_usage"] = len(unique_codes) / model.num_embeddings if model.num_embeddings > 0 else 0.0
    summary["global_unique_codes"] = len(unique_codes)
    summary["num_embeddings"] = model.num_embeddings
    summary["checkpoint"] = str(args.checkpoint)
    summary["samples_dir"] = str(args.samples_dir)
    summary["normalize"] = normalize
    summary["crop_time"] = crop_time

    with (results_dir / "summary.json").open("w") as fp:
        json.dump(summary, fp, indent=2)

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
