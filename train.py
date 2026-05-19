from __future__ import annotations

import json
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from config import get_config, ExperimentConfig
from data.collate import collate_denoise_samples
from data.datasets import MayoPairedDataset
from models.factory import build_model
from training.checkpointing import CheckpointManager
from training.losses import DenoiseLoss
from training.trainer import Trainer
from utils.device import describe_device, get_device
from utils.seed import create_generator, seed_everything, seed_worker
from visualization.dicom_plotter import show_batch_example


def build_dataloader(
    csv_file: str | Path,
    config: ExperimentConfig,
    batch_size: int,
    shuffle: bool,
) -> DataLoader:
    """
    Build DataLoader for paired Mayo CT data.
    """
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


def save_config(config: ExperimentConfig) -> None:
    """
    Save a readable copy of the experiment config.
    """
    config_path = config.paths.output_dir / "config.json"

    def convert(obj):
        if isinstance(obj, Path):
            return str(obj)
        if isinstance(obj, tuple):
            return list(obj)
        if hasattr(obj, "__dict__"):
            return obj.__dict__
        return obj

    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, default=convert)


def main() -> None:
    config = get_config()

    seed_everything(config.train.seed)

    device = get_device()
    describe_device(device)

    save_config(config)

    train_loader = build_dataloader(
        csv_file=config.paths.train_csv,
        config=config,
        batch_size=config.train.batch_size,
        shuffle=True,
    )

    val_loader = None
    if config.paths.val_csv is not None:
        val_loader = build_dataloader(
            csv_file=config.paths.val_csv,
            config=config,
            batch_size=config.train.batch_size,
            shuffle=False,
        )

    model = build_model(config).to(device)

    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {num_params:,} ({num_params / 1e6:.3f}M)")

    loss_fn = DenoiseLoss(
        noise_weight=config.loss.noise_weight,
        grad_weight=config.loss.grad_weight,
        charbonnier_eps=config.loss.charbonnier_eps,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.train.lr,
        betas=config.train.betas,
        weight_decay=config.train.weight_decay,
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=config.train.num_epochs,
        eta_min=config.train.min_lr,
    )

    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        loss_fn=loss_fn,
        device=device,
        grad_clip=config.train.grad_clip,
    )

    checkpoint_manager = CheckpointManager(config.paths.checkpoint_dir)

    history = {
        "train_total": [],
        "train_noise": [],
        "train_grad": [],
        "train_grad_norm": [],
        "val_total": [],
        "val_noise": [],
        "val_grad": [],
        "lr": [],
        "epoch_time_sec": [],
        "gpu_mem_alloc_mb": [],
        "gpu_mem_reserved_mb": [],
    }

    best_metric = float("inf")

    print("=" * 60)
    print("Training Wavelet-NAFNet")
    print("=" * 60)

    for epoch in range(1, config.train.num_epochs + 1):
        epoch_start = time.time()

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        train_metrics = trainer.train_one_epoch(
            dataloader=train_loader,
            epoch=epoch,
            num_epochs=config.train.num_epochs,
            log_every=config.train.log_every,
        )

        history["train_total"].append(train_metrics.total)
        history["train_noise"].append(train_metrics.noise)
        history["train_grad"].append(train_metrics.grad)
        history["train_grad_norm"].append(train_metrics.grad_norm)

        if val_loader is not None:
            val_metrics = trainer.validate_one_epoch(val_loader)

            history["val_total"].append(val_metrics.total)
            history["val_noise"].append(val_metrics.noise)
            history["val_grad"].append(val_metrics.grad)

            monitor_metric = val_metrics.total

            print(
                f"Validation | "
                f"total={val_metrics.total:.4f} | "
                f"noise={val_metrics.noise:.4f} | "
                f"grad={val_metrics.grad:.4f}"
            )

        else:
            monitor_metric = train_metrics.total

        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]
        history["lr"].append(current_lr)

        epoch_time_sec = time.time() - epoch_start
        history["epoch_time_sec"].append(epoch_time_sec)

        if device.type == "cuda":
            peak_alloc_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
            peak_reserved_mb = torch.cuda.max_memory_reserved(device) / (1024 ** 2)
        else:
            peak_alloc_mb = 0.0
            peak_reserved_mb = 0.0

        history["gpu_mem_alloc_mb"].append(peak_alloc_mb)
        history["gpu_mem_reserved_mb"].append(peak_reserved_mb)

        print(
            f"\nEpoch {epoch:03d}/{config.train.num_epochs:03d} summary | "
            f"train_total={train_metrics.total:.4f} | "
            f"train_noise={train_metrics.noise:.4f} | "
            f"train_grad={train_metrics.grad:.4f} | "
            f"grad_norm={train_metrics.grad_norm:.4f} | "
            f"lr={current_lr:.6e} | "
            f"time={epoch_time_sec:.2f}s | "
            f"peak_alloc={peak_alloc_mb:.1f}MB | "
            f"peak_reserved={peak_reserved_mb:.1f}MB"
        )

        extra_info = {
            "seed": config.train.seed,
            "best_metric_so_far": best_metric,
            "train_csv": str(config.paths.train_csv),
            "val_csv": str(config.paths.val_csv),
            "model_name": config.model.name,
            "lr": current_lr,
        }

        checkpoint_manager.save_last(
            model=model,
            optimizer=optimizer,
            epoch=epoch,
            history=history,
            config=config,
            extra=extra_info,
        )

        torch.save(
            model.state_dict(),
            config.paths.checkpoint_dir / "generator_last.pth",
        )

        if epoch % config.train.save_every == 0:
            checkpoint_manager.save_epoch(
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                history=history,
                config=config,
                extra=extra_info,
            )

            torch.save(
                model.state_dict(),
                config.paths.checkpoint_dir / f"generator_epoch_{epoch:03d}.pth",
            )

        if monitor_metric < best_metric:
            best_metric = monitor_metric

            checkpoint_manager.save_best(
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                history=history,
                config=config,
                extra={**extra_info, "best_metric_so_far": best_metric},
            )

            torch.save(
                model.state_dict(),
                config.paths.checkpoint_dir / "generator_best.pth",
            )

            print(f"New best model saved at epoch {epoch:03d} | metric={best_metric:.4f}")

        checkpoint_manager.save_history_json(history)

        if config.eval.save_visual_examples:
            model.eval()
            batch_vis = next(iter(train_loader))

            with torch.no_grad():
                pred_vis = model(batch_vis.noisy.to(device))

            show_batch_example(
                batch=batch_vis,
                pred=pred_vis,
                index=0,
                window_index=0,
                use_fd_window=True,
            )

        print("-" * 60)

    print("Training finished.")
    print(f"Best metric: {best_metric:.4f}")
    print(f"Checkpoints saved to: {config.paths.checkpoint_dir}")


if __name__ == "__main__":
    main()