from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from config import get_config, ExperimentConfig
from data.collate import collate_denoise_samples
from data.datasets import MayoPairedDataset
from models.factory import build_model
from utils.device import describe_device, get_device
from utils.seed import create_generator, seed_everything, seed_worker
from visualization.dicom_plotter import save_batch_comparison_figure


def build_test_loader(
    csv_file: str | Path,
    config: ExperimentConfig,
    batch_size: int = 1,
    shuffle: bool = False,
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
        shuffle=shuffle,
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

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
    )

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


@torch.no_grad()
def predict_and_save_examples(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    output_dir: str | Path,
    max_examples: int = 10,
    show_noise: bool = True,
    window_index: int = 0,
) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model.eval()

    saved_count = 0

    for batch_idx, batch in enumerate(loader):
        noisy = batch.noisy.to(device, non_blocking=True)

        prediction = model(noisy)

        batch_size = noisy.shape[0]

        for sample_idx in range(batch_size):
            meta = batch.meta[sample_idx]

            patient_id = meta.patient_id or f"patient_{batch_idx:04d}"
            instance_number = meta.instance_number or sample_idx

            save_path = output_dir / (
                f"{saved_count:04d}_"
                f"{patient_id}_"
                f"slice_{instance_number}_prediction.png"
            )

            save_batch_comparison_figure(
                batch=batch,
                pred=prediction,
                save_path=save_path,
                index=sample_idx,
                window_index=window_index,
                use_fd_window=True,
                roi=None,
                dpi=300,
                show_noise=show_noise,
            )

            print(f"Saved: {save_path}")

            saved_count += 1

            if saved_count >= max_examples:
                return


@torch.no_grad()
def predict_and_save_tensors(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    output_dir: str | Path,
    max_examples: int = 10,
) -> None:
    """
    Optional: save raw normalized tensors as .pt files.

    Each saved file contains:
        noisy
        target_clean
        target_noise
        pred_clean
        pred_noise
        mean
        std
        meta
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model.eval()

    saved_count = 0

    for batch_idx, batch in enumerate(loader):
        noisy = batch.noisy.to(device, non_blocking=True)

        prediction = model(noisy)

        batch_size = noisy.shape[0]

        for sample_idx in range(batch_size):
            meta = batch.meta[sample_idx]

            patient_id = meta.patient_id or f"patient_{batch_idx:04d}"
            instance_number = meta.instance_number or sample_idx

            save_path = output_dir / (
                f"{saved_count:04d}_"
                f"{patient_id}_"
                f"slice_{instance_number}_prediction.pt"
            )

            item = {
                "noisy": batch.noisy[sample_idx].cpu(),
                "target_clean": batch.clean[sample_idx].cpu(),
                "target_noise": batch.noise[sample_idx].cpu(),
                "pred_clean": prediction.clean[sample_idx].cpu(),
                "pred_noise": prediction.noise[sample_idx].cpu(),
                "mean": batch.means[sample_idx].cpu(),
                "std": batch.stds[sample_idx].cpu(),
                "meta": meta,
            }

            torch.save(item, save_path)

            print(f"Saved tensor: {save_path}")

            saved_count += 1

            if saved_count >= max_examples:
                return


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Wavelet-NAFNet prediction and save comparison figures."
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
        help="CSV file for prediction. Default: config.paths.test_csv",
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory to save prediction figures. Default: outputs/figures/predictions",
    )

    parser.add_argument(
        "--max-examples",
        type=int,
        default=10,
        help="Maximum number of examples to save.",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Prediction batch size.",
    )

    parser.add_argument(
        "--shuffle",
        action="store_true",
        help="Shuffle prediction dataset before saving examples.",
    )

    parser.add_argument(
        "--no-noise",
        action="store_true",
        help="If set, save only Noisy | FD reference | Predicted clean.",
    )

    parser.add_argument(
        "--save-tensors",
        action="store_true",
        help="If set, also save raw prediction tensors as .pt files.",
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

    output_dir = (
        Path(args.output_dir)
        if args.output_dir is not None
        else config.paths.figure_dir / "predictions"
    )

    tensor_output_dir = output_dir / "tensors"

    print("=" * 60)
    print("Wavelet-NAFNet Prediction")
    print("=" * 60)
    print(f"Checkpoint : {checkpoint_path}")
    print(f"CSV        : {csv_file}")
    print(f"Output dir : {output_dir}")
    print("=" * 60)

    loader = build_test_loader(
        csv_file=csv_file,
        config=config,
        batch_size=args.batch_size,
        shuffle=args.shuffle,
    )

    model = build_model(config).to(device)

    load_weights(
        model=model,
        checkpoint_path=checkpoint_path,
        device=device,
    )

    print("Model loaded successfully.")

    predict_and_save_examples(
        model=model,
        loader=loader,
        device=device,
        output_dir=output_dir,
        max_examples=args.max_examples,
        show_noise=not args.no_noise,
        window_index=0,
    )

    if args.save_tensors:
        predict_and_save_tensors(
            model=model,
            loader=loader,
            device=device,
            output_dir=tensor_output_dir,
            max_examples=args.max_examples,
        )

    print("Prediction finished.")


if __name__ == "__main__":
    main()