from __future__ import annotations

import json
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

import torch


class CheckpointManager:
    """
    Handles saving training checkpoints and experiment metadata.
    """

    def __init__(self, save_dir: str | Path) -> None:
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)

    def save_checkpoint(
        self,
        filename: str,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        epoch: int,
        history: dict[str, Any],
        config: Any | None = None,
        extra: dict[str, Any] | None = None,
    ) -> Path:
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "history": history,
            "config": self._serialize_config(config),
            "extra": extra or {},
        }

        path = self.save_dir / filename
        torch.save(checkpoint, path)
        return path

    def save_last(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        epoch: int,
        history: dict[str, Any],
        config: Any | None = None,
        extra: dict[str, Any] | None = None,
    ) -> Path:
        return self.save_checkpoint(
            filename="checkpoint_last.pth",
            model=model,
            optimizer=optimizer,
            epoch=epoch,
            history=history,
            config=config,
            extra=extra,
        )

    def save_best(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        epoch: int,
        history: dict[str, Any],
        config: Any | None = None,
        extra: dict[str, Any] | None = None,
    ) -> Path:
        return self.save_checkpoint(
            filename="checkpoint_best.pth",
            model=model,
            optimizer=optimizer,
            epoch=epoch,
            history=history,
            config=config,
            extra=extra,
        )

    def save_epoch(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        epoch: int,
        history: dict[str, Any],
        config: Any | None = None,
        extra: dict[str, Any] | None = None,
    ) -> Path:
        return self.save_checkpoint(
            filename=f"checkpoint_epoch_{epoch:03d}.pth",
            model=model,
            optimizer=optimizer,
            epoch=epoch,
            history=history,
            config=config,
            extra=extra,
        )

    def save_history_json(
        self,
        history: dict[str, Any],
        filename: str = "history.json",
    ) -> Path:
        path = self.save_dir / filename

        with open(path, "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

        return path

    @staticmethod
    def _serialize_config(config: Any | None) -> Any:
        if config is None:
            return None

        if is_dataclass(config):
            return asdict(config)

        return config