from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from config import get_config, ExperimentConfig
from data.collate import collate_denoise_samples
from data.datasets import MayoPairedDataset
from models.factory import build_model
from training.metrics import ssim as torch_ssim
from utils.device import describe_device, get_device
from utils.seed import create_generator, seed_everything, seed_worker
from visualization.dicom_plotter import save_batch_comparison_figure


def build_eval_loader(
    csv_file: str | Path,
    config: ExperimentConfig,
    batch_size: int,
) -> DataLoader:
    dataset = MayoPairedDataset(
        csv_file=csv_file,
        clip_hu=config.data.clip_hu,
        check_files=config.data.check_files,
    )

    generator = create_generator(config.train.seed)

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=config.data.num_workers,
        pin_memory=config.data.pin_memory,
        worker_init_fn=seed_worker if config.data.num_workers > 0 else None,
        generator=generator,
        collate_fn=collate_denoise_samples,
    )

    return loader


def load_weights(
    model: torch.nn.Module,
    checkpoint_path: str | Path,
    device: torch.device,
) -> None:
    checkpoint_path = Path(checkpoint_path)

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=device)

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint

    cleaned_state_dict = {}

    for key, value in state_dict.items():
        if key.startswith("module."):
            key = key[len("module.") :]
        cleaned_state_dict[key] = value

    model.load_state_dict(cleaned_state_dict, strict=True)


def rmse_per_sample(
    pred: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    return torch.sqrt(torch.mean((pred - target) ** 2, dim=(1, 2, 3)))


def psnr_from_rmse(
    rmse: torch.Tensor,
    data_range: float = 1.0,
) -> torch.Tensor:
    rmse = torch.clamp(rmse, min=1e-12)
    return 20.0 * torch.log10(torch.tensor(data_range, device=rmse.device) / rmse)


def denormalize_clean(
    x: torch.Tensor,
    means: torch.Tensor,
    stds: torch.Tensor,
) -> torch.Tensor:
    means = means.view(-1, 1, 1, 1)
    stds = stds.view(-1, 1, 1, 1)
    return x * stds + means


def denormalize_noise(
    x: torch.Tensor,
    stds: torch.Tensor,
) -> torch.Tensor:
    stds = stds.view(-1, 1, 1, 1)
    return x * stds


@torch.no_grad()
def evaluate_model(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    data_range: float = 1.0,
    compute_in_hu: bool = False,
    clip_hu: tuple[float, float] = (-1024.0, 1024.0),
    save_figures: bool = False,
    figure_dir: str | Path | None = None,
    max_figures: int = 5,
) -> tuple[dict[str, float], pd.DataFrame]:
    model.eval()

    rows: list[dict[str, float | str | int]] = []

    saved_figures = 0

    for batch_idx, batch in enumerate(loader):
        noisy = batch.noisy.to(device, non_blocking=True)
        target_clean = batch.clean.to(device, non_blocking=True)
        target_noise = batch.noise.to(device, non_blocking=True)

        means = batch.means.to(device, non_blocking=True)
        stds = batch.stds.to(device, non_blocking=True)

        prediction = model(noisy)

        pred_clean = prediction.clean
        pred_noise = prediction.noise

        if compute_in_hu:
            pred_clean_eval = denormalize_clean(pred_clean, means, stds)
            target_clean_eval = denormalize_clean(target_clean, means, stds)

            pred_noise_eval = denormalize_noise(pred_noise, stds)
            target_noise_eval = denormalize_noise(target_noise, stds)

            eval_data_range = float(clip_hu[1] - clip_hu[0])
        else:
            pred_clean_eval = pred_clean
            target_clean_eval = target_clean

            pred_noise_eval = pred_noise
            target_noise_eval = target_noise

            eval_data_range = data_range

        clean_rmse_batch = rmse_per_sample(pred_clean_eval, target_clean_eval)
        noise_rmse_batch = rmse_per_sample(pred_noise_eval, target_noise_eval)
        clean_psnr_batch = psnr_from_rmse(clean_rmse_batch, data_range=eval_data_range)

        batch_size = noisy.shape[0]

        for sample_idx in range(batch_size):
            pred_clean_i = pred_clean_eval[sample_idx : sample_idx + 1]
            target_clean_i = target_clean_eval[sample_idx : sample_idx + 1]

            clean_ssim_i = torch_ssim(
                pred_clean_i,
                target_clean_i,
                data_range=eval_data_range,
            )

            meta = batch.meta[sample_idx]

            rows.append(
                {
                    "batch_index": batch_idx,
                    "sample_index": sample_idx,
                    "patient_id": meta.patient_id or "",
                    "instance_number": meta.instance_number or -1,
                    "clean_RMSE": float(clean_rmse_batch[sample_idx].cpu()),
                    "clean_PSNR": float(clean_psnr_batch[sample_idx].cpu()),
                    "clean_SSIM": float(clean_ssim_i.cpu()),
                    "noise_RMSE": float(noise_rmse_batch[sample_idx].cpu()),
                }
            )

            if save_figures and saved_figures < max_figures:
                if figure_dir is None:
                    raise ValueError("figure_dir must be provided when save_figures=True.")

                figure_dir = Path(figure_dir)
                figure_dir.mkdir(parents=True, exist_ok=True)

                patient_id = meta.patient_id or f"patient_{batch_idx:04d}"
                instance_number = meta.instance_number or sample_idx

                save_path = figure_dir / (
                    f"{saved_figures:04d}_"
                    f"{patient_id}_"
                    f"slice_{instance_number}_comparison.png"
                )

                save_batch_comparison_figure(
                    batch=batch,
                    pred=prediction,
                    save_path=save_path,
                    index=sample_idx,
                    window_index=0,
                    use_fd_window=True,
                    roi=None,
                    dpi=300,
                    show_noise=True,
                )

                saved_figures += 1

    metrics_df = pd.DataFrame(rows)

    metrics = {
        "num_samples": int(len(metrics_df)),

        "clean_RMSE_mean": float(metrics_df["clean_RMSE"].mean()),
        "clean_RMSE_std": float(metrics_df["clean_RMSE"].std(ddof=0)),

        "clean_PSNR_mean": float(metrics_df["clean_PSNR"].mean()),
        "clean_PSNR_std": float(metrics_df["clean_PSNR"].std(ddof=0)),

        "clean_SSIM_mean": float(metrics_df["clean_SSIM"].mean()),
        "clean_SSIM_std": float(metrics_df["clean_SSIM"].std(ddof=0)),

        "noise_RMSE_mean": float(metrics_df["noise_RMSE"].mean()),
        "noise_RMSE_std": float(metrics_df["noise_RMSE"].std(ddof=0)),
    }

    return metrics, metrics_df


def print_metrics(metrics: dict[str, float]) -> None:
    print("=" * 50)
    print("Evaluation Summary")
    print("=" * 50)
    print("Number of samples:", metrics["num_samples"])
    print(
        f"Clean RMSE : "
        f"{metrics['clean_RMSE_mean']:.6f} ± {metrics['clean_RMSE_std']:.6f}"
    )
    print(
        f"Clean PSNR : "
        f"{metrics['clean_PSNR_mean']:.4f} ± {metrics['clean_PSNR_std']:.4f} dB"
    )
    print(
        f"Clean SSIM : "
        f"{metrics['clean_SSIM_mean']:.6f} ± {metrics['clean_SSIM_std']:.6f}"
    )
    print(
        f"Noise RMSE : "
        f"{metrics['noise_RMSE_mean']:.6f} ± {metrics['noise_RMSE_std']:.6f}"
    )
    print("=" * 50)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate Wavelet-NAFNet on a paired CT test CSV."
    )

    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to checkpoint. Default: outputs/checkpoints/generator_best.pth",
    )

    parser.add_argument(
        "--csv",
        type=str,
        default=None,
        help="Evaluation CSV. Default: config.paths.test_csv",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Evaluation batch size. Default: config.eval.batch_size",
    )

    parser.add_argument(
        "--output-csv",
        type=str,
        default=None,
        help="Path to save per-slice metrics CSV.",
    )

    parser.add_argument(
        "--output-json",
        type=str,
        default=None,
        help="Path to save summary metrics JSON.",
    )

    parser.add_argument(
        "--compute-in-hu",
        action="store_true",
        help=(
            "If set, denormalize predictions and targets before computing metrics. "
            "Leave off to match normalized-space paper metrics."
        ),
    )

    parser.add_argument(
        "--save-figures",
        action="store_true",
        help="Save visual comparison examples.",
    )

    parser.add_argument(
        "--max-figures",
        type=int,
        default=5,
        help="Maximum number of figures to save.",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    config = get_config()

    seed_everything(config.train.seed)

    device = get_device()
    describe_device(device)

    checkpoint_path = (
        Path(args.checkpoint)
        if args.checkpoint is not None
        else config.paths.checkpoint_dir / "generator_best.pth"
    )

    csv_file = Path(args.csv) if args.csv is not None else Path(config.paths.test_csv)

    batch_size = args.batch_size if args.batch_size is not None else config.eval.batch_size

    output_csv = (
        Path(args.output_csv)
        if args.output_csv is not None
        else config.paths.metrics_dir / "test_metrics.csv"
    )

    output_json = (
        Path(args.output_json)
        if args.output_json is not None
        else config.paths.metrics_dir / "test_metrics_summary.json"
    )

    figure_dir = config.paths.figure_dir / "evaluation_examples"

    print("=" * 60)
    print("Wavelet-NAFNet Evaluation")
    print("=" * 60)
    print(f"Checkpoint   : {checkpoint_path}")
    print(f"CSV          : {csv_file}")
    print(f"Batch size   : {batch_size}")
    print(f"Metrics mode : {'HU' if args.compute_in_hu else 'normalized'}")
    print("=" * 60)

    loader = build_eval_loader(
        csv_file=csv_file,
        config=config,
        batch_size=batch_size,
    )

    model = build_model(config).to(device)

    load_weights(
        model=model,
        checkpoint_path=checkpoint_path,
        device=device,
    )

    print("Model loaded successfully.")

    metrics, metrics_df = evaluate_model(
        model=model,
        loader=loader,
        device=device,
        data_range=1.0,
        compute_in_hu=args.compute_in_hu,
        clip_hu=config.eval.clip_hu,
        save_figures=args.save_figures,
        figure_dir=figure_dir,
        max_figures=args.max_figures,
    )

    print_metrics(metrics)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    output_json.parent.mkdir(parents=True, exist_ok=True)

    metrics_df.to_csv(output_csv, index=False)

    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"Saved per-slice metrics to: {output_csv}")
    print(f"Saved summary metrics to  : {output_json}")

    if args.save_figures:
        print(f"Saved figures to          : {figure_dir}")


if __name__ == "__main__":
    main()