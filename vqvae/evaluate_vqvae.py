#!/usr/bin/env python3
"""Evaluate a trained VQ-VAE checkpoint on DAS channel-time samples.

Loads a checkpoint from vqvae/train_vqvae.py, reconstructs samples, writes summary
metrics, per-sample metrics, latent code stats, and visualization images for
raw/reconstruction/error without extra plotting dependencies.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from vqvae.train_vqvae import VQVAE, compute_metrics, estimate_compression_ratio


EPS = 1e-6
DEFAULT_BANDS_HZ = ((0.0, 1.0), (1.0, 5.0), (5.0, 10.0), (10.0, 25.0))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained VQ-VAE checkpoint.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--samples-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--normalize", choices=["none", "per-sample", "per-channel"], default=None)
    parser.add_argument(
        "--crop-time",
        type=int,
        default=None,
        help="Optional deterministic temporal crop length for evaluation. Default: use full sample.",
    )
    parser.add_argument("--limit", type=int, default=None, help="Evaluate at most this many samples.")
    parser.add_argument("--save-images", type=int, default=16, help="How many sample visualizations to save.")
    parser.add_argument("--image-percentile", type=float, default=99.0, help="Symmetric percentile for image clipping.")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Optional manifest CSV with dt metadata. Default: inferred from samples-dir name.",
    )
    parser.add_argument(
        "--bands-hz",
        default="0-1,1-5,5-10,10-25",
        help="Comma-separated frequency bands in Hz for spectral metrics. Default: 0-1,1-5,5-10,10-25",
    )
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


def load_array(path: Path) -> np.ndarray:
    if path.suffix == ".npy":
        array = np.load(path, mmap_mode="r")
    else:
        with np.load(path) as data:
            array = data["data"]
    return np.asarray(array, dtype=np.float32)


def crop_array(array: np.ndarray, crop_time: int | None) -> np.ndarray:
    if crop_time is None or array.shape[1] <= crop_time:
        return array
    start = (array.shape[1] - crop_time) // 2
    return array[:, start : start + crop_time]


def normalize_array(array: np.ndarray, mode: str) -> tuple[np.ndarray, dict[str, np.ndarray | float]]:
    if mode == "none":
        return array, {}
    if mode == "per-sample":
        mean = float(array.mean())
        std = float(array.std())
        normalized = (array - mean) / (std + EPS)
        return normalized.astype(np.float32, copy=False), {"mean": mean, "std": std}
    if mode == "per-channel":
        mean = array.mean(axis=1, keepdims=True)
        std = array.std(axis=1, keepdims=True)
        normalized = (array - mean) / (std + EPS)
        return normalized.astype(np.float32, copy=False), {"mean": mean, "std": std}
    raise ValueError(f"Unsupported normalization: {mode}")


def denormalize_array(array: np.ndarray, mode: str, stats: dict[str, np.ndarray | float]) -> np.ndarray:
    if mode == "none":
        return array
    mean = stats["mean"]
    std = stats["std"]
    return (array * (std + EPS) + mean).astype(np.float32, copy=False)


def correlation_coefficient(x: np.ndarray, y: np.ndarray) -> float:
    x_flat = x.reshape(-1).astype(np.float64, copy=False)
    y_flat = y.reshape(-1).astype(np.float64, copy=False)
    x_centered = x_flat - x_flat.mean()
    y_centered = y_flat - y_flat.mean()
    denom = math.sqrt(float(np.dot(x_centered, x_centered) * np.dot(y_centered, y_centered)))
    if denom <= 0:
        return 0.0
    return float(np.dot(x_centered, y_centered) / denom)


def rms_value(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))


def parse_bands_hz(spec: str) -> list[tuple[float, float]]:
    bands: list[tuple[float, float]] = []
    for chunk in spec.split(","):
        text = chunk.strip()
        if not text:
            continue
        try:
            low_text, high_text = text.split("-", maxsplit=1)
            low = float(low_text)
            high = float(high_text)
        except ValueError as exc:
            raise ValueError(f"Invalid band specification: {text!r}") from exc
        if low < 0 or high <= low:
            raise ValueError(f"Invalid band limits: {text!r}")
        bands.append((low, high))
    return bands or list(DEFAULT_BANDS_HZ)


def band_label(low: float, high: float) -> str:
    return f"{low:g}_{high:g}Hz"


def spectral_metrics(x: np.ndarray, recon: np.ndarray, dt: float | None, bands: list[tuple[float, float]]) -> dict[str, float]:
    metrics: dict[str, float] = {}
    if dt is None or dt <= 0:
        for low, high in bands:
            label = band_label(low, high)
            metrics[f"band_{label}_mse"] = float("nan")
            metrics[f"band_{label}_power_error_rel"] = float("nan")
        return metrics

    x_fft = np.fft.rfft(x, axis=1)
    recon_fft = np.fft.rfft(recon, axis=1)
    freqs = np.fft.rfftfreq(x.shape[1], d=dt)
    for low, high in bands:
        label = band_label(low, high)
        mask = (freqs >= low) & (freqs < high)
        if not np.any(mask):
            metrics[f"band_{label}_mse"] = float("nan")
            metrics[f"band_{label}_power_error_rel"] = float("nan")
            continue
        x_fft_band = np.zeros_like(x_fft)
        recon_fft_band = np.zeros_like(recon_fft)
        x_fft_band[:, mask] = x_fft[:, mask]
        recon_fft_band[:, mask] = recon_fft[:, mask]
        x_band = np.fft.irfft(x_fft_band, n=x.shape[1], axis=1)
        recon_band = np.fft.irfft(recon_fft_band, n=recon.shape[1], axis=1)
        band_error = x_band - recon_band
        band_mse = float(np.mean(np.square(band_error, dtype=np.float64)))
        x_power = float(np.mean(np.square(x_band, dtype=np.float64)))
        power_error_rel = band_mse / (x_power + EPS)
        metrics[f"band_{label}_mse"] = band_mse
        metrics[f"band_{label}_power_error_rel"] = power_error_rel
    return metrics


def infer_manifest_path(samples_dir: Path) -> Path | None:
    name = samples_dir.name
    parent = samples_dir.parent
    if name == "processed_samples":
        return parent / "processed_manifest.csv"
    if name == "processed_samples_test":
        return parent / "processed_manifest_test.csv"
    return None


def load_manifest_dt(manifest_path: Path | None) -> dict[str, float]:
    if manifest_path is None or not manifest_path.exists():
        return {}
    dt_by_sample_path: dict[str, float] = {}
    with manifest_path.open(newline="") as fp:
        reader = csv.DictReader(fp)
        for row in reader:
            sample_path = row.get("sample_path", "")
            dt_text = row.get("dt", "")
            if not sample_path or not dt_text:
                continue
            try:
                dt_by_sample_path[str(Path(sample_path).resolve())] = float(dt_text)
            except ValueError:
                continue
    return dt_by_sample_path


def summarize_metric(values: list[float]) -> dict[str, float | None]:
    finite = np.asarray([value for value in values if np.isfinite(value)], dtype=np.float64)
    if finite.size == 0:
        return {"mean": None, "median": None}
    return {"mean": float(finite.mean()), "median": float(np.median(finite))}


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
    crop_time = args.crop_time
    input_bits = int(config.get("input_bits", 32))
    use_amp = bool(config.get("amp", False)) and device.type == "cuda"
    bands = parse_bands_hz(args.bands_hz)

    sample_paths = sorted(args.samples_dir.glob("*.npy")) + sorted(args.samples_dir.glob("*.npz"))
    if not sample_paths:
        raise ValueError(f"No .npy or .npz samples found in {args.samples_dir}")
    if args.limit is not None:
        sample_paths = sample_paths[: args.limit]

    manifest_path = args.manifest if args.manifest is not None else infer_manifest_path(args.samples_dir)
    dt_by_sample_path = load_manifest_dt(manifest_path)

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
        "mse_denorm": 0.0,
        "rmse_denorm": 0.0,
        "mae_denorm": 0.0,
        "rmse_rel": 0.0,
        "mae_rel": 0.0,
        "corr_coef": 0.0,
        "rms_original": 0.0,
    }
    spectral_totals: dict[str, float] = {}
    spectral_counts: dict[str, int] = {}
    distribution_values = {
        "mse_denorm": [],
        "rmse_denorm": [],
        "mae_denorm": [],
        "snr_db": [],
        "corr_coef": [],
        "rms_original": [],
    }
    unique_codes: set[int] = set()
    per_sample_path = results_dir / "per_sample_metrics.csv"
    write_header = True

    print(f"Checkpoint: {args.checkpoint}")
    print(f"Samples dir: {args.samples_dir}")
    print(f"Samples to evaluate: {len(sample_paths)}")
    print(f"Device: {device}")
    print(f"AMP: {'enabled' if use_amp else 'disabled'}")
    print(f"Normalize: {normalize}")
    print(f"Crop time: {crop_time if crop_time is not None else 'full sample'}")

    with torch.no_grad():
        for sample_index, sample_path in enumerate(tqdm(sample_paths, desc="eval"), start=1):
            raw_array = crop_array(load_array(sample_path), crop_time)
            norm_array, norm_stats = normalize_array(raw_array, normalize)
            tensor = torch.from_numpy(norm_array.copy()).unsqueeze(0).unsqueeze(0).to(device, non_blocking=True)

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

            recon_norm_np = recon[0, 0].detach().cpu().numpy().astype(np.float32, copy=False)
            recon_denorm_np = denormalize_array(recon_norm_np, normalize, norm_stats)
            error_denorm_np = raw_array - recon_denorm_np
            mse_denorm = float(np.mean(np.square(error_denorm_np, dtype=np.float64)))
            rmse_denorm = float(math.sqrt(mse_denorm))
            mae_denorm = float(np.mean(np.abs(error_denorm_np, dtype=np.float64)))
            rms_original = rms_value(raw_array)
            rmse_rel = rmse_denorm / (rms_original + EPS)
            mae_rel = mae_denorm / (np.mean(np.abs(raw_array, dtype=np.float64)) + EPS)
            corr_coef = correlation_coefficient(raw_array, recon_denorm_np)
            dt = dt_by_sample_path.get(str(sample_path.resolve()))
            sample_spectral = spectral_metrics(raw_array, recon_denorm_np, dt, bands)

            summary_totals["mse_denorm"] += mse_denorm
            summary_totals["rmse_denorm"] += rmse_denorm
            summary_totals["mae_denorm"] += mae_denorm
            summary_totals["rmse_rel"] += rmse_rel
            summary_totals["mae_rel"] += mae_rel
            summary_totals["corr_coef"] += corr_coef
            summary_totals["rms_original"] += rms_original
            for key, value in sample_spectral.items():
                if np.isfinite(value):
                    spectral_totals[key] = spectral_totals.get(key, 0.0) + value
                    spectral_counts[key] = spectral_counts.get(key, 0) + 1

            distribution_values["mse_denorm"].append(mse_denorm)
            distribution_values["rmse_denorm"].append(rmse_denorm)
            distribution_values["mae_denorm"].append(mae_denorm)
            distribution_values["snr_db"].append(metrics["snr_db"])
            distribution_values["corr_coef"].append(corr_coef)
            distribution_values["rms_original"].append(rms_original)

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
                "mse_denorm": mse_denorm,
                "rmse_denorm": rmse_denorm,
                "mae_denorm": mae_denorm,
                "rmse_rel": rmse_rel,
                "mae_rel": mae_rel,
                "corr_coef": corr_coef,
                "rms_original": rms_original,
                "dt": dt if dt is not None else "",
            }
            row.update(sample_spectral)
            append_csv(per_sample_path, row, write_header)
            write_header = False

            if sample_index <= args.save_images:
                prefix = image_dir / f"sample_{sample_index - 1:04d}"
                write_pgm(prefix.with_name(prefix.name + "_raw.pgm"), to_grayscale_image(raw_array, args.image_percentile))
                write_pgm(
                    prefix.with_name(prefix.name + "_recon.pgm"),
                    to_grayscale_image(recon_denorm_np, args.image_percentile),
                )
                write_pgm(
                    prefix.with_name(prefix.name + "_error.pgm"),
                    to_grayscale_image(error_denorm_np, args.image_percentile),
                )
                np.savez_compressed(
                    prefix.with_name(prefix.name + "_arrays.npz"),
                    raw=raw_array,
                    recon=recon_denorm_np,
                    error=error_denorm_np,
                    indices=indices_cpu,
                )

    n_samples = max(len(sample_paths), 1)
    summary = {key: value / n_samples for key, value in summary_totals.items()}
    for key, total in spectral_totals.items():
        count = spectral_counts.get(key, 0)
        summary[key] = total / count if count else None
    for key, values in distribution_values.items():
        stats = summarize_metric(values)
        summary[f"{key}_median"] = stats["median"]
    summary["num_samples"] = len(sample_paths)
    summary["num_saved_images"] = min(len(sample_paths), args.save_images)
    summary["global_code_usage"] = len(unique_codes) / model.num_embeddings if model.num_embeddings > 0 else 0.0
    summary["global_unique_codes"] = len(unique_codes)
    summary["num_embeddings"] = model.num_embeddings
    summary["checkpoint"] = str(args.checkpoint)
    summary["samples_dir"] = str(args.samples_dir)
    summary["normalize"] = normalize
    summary["crop_time"] = crop_time
    summary["manifest"] = str(manifest_path) if manifest_path is not None else None
    summary["bands_hz"] = [{"low": low, "high": high} for low, high in bands]

    with (results_dir / "summary.json").open("w") as fp:
        json.dump(summary, fp, indent=2)

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
