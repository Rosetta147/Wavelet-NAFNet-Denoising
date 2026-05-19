from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class PathsConfig:
    # CSV files
    train_csv: str = "train_split.csv"
    val_csv: str | None = None
    test_csv: str = "test_split.csv"

    # Output folders
    output_dir: Path = Path("outputs")
    checkpoint_dir: Path = Path("outputs/checkpoints")
    figure_dir: Path = Path("outputs/figures")
    metrics_dir: Path = Path("outputs/metrics")


@dataclass
class DataConfig:
    clip_hu: tuple[float, float] = (-1024.0, 1024.0)
    return_mode: str = "paper"
    check_files: bool = False

    num_workers: int = 0
    pin_memory: bool = True


@dataclass
class ModelConfig:
    name: str = "wavelet_nafnet"
    img_channel: int = 1

    # Low-frequency LL branch
    low_width: int = 16
    low_enc_blk_nums: tuple[int, ...] = (1, 2, 2)
    low_middle_blk_num: int = 4
    low_dec_blk_nums: tuple[int, ...] = (2, 2, 1)

    # High-frequency LH/HL/HH branch
    high_width: int = 16
    high_enc_blk_nums: tuple[int, ...] = (2, 3, 3)
    high_middle_blk_num: int = 6
    high_dec_blk_nums: tuple[int, ...] = (6, 6, 3)

    dropout_rate: float = 0.0

    # Your final model predicts residual noise:
    # pred_clean = noisy - pred_noise
    predict_mode: str = "noise"

    # Set True only if you want to inspect LL/LH/HL/HH outputs
    return_subbands: bool = False


@dataclass
class LossConfig:
    # Final paper loss:
    # L_total = 0.8 L_noise + 0.2 L_grad
    noise_weight: float = 0.8
    grad_weight: float = 0.2
    charbonnier_eps: float = 1e-3


@dataclass
class TrainConfig:
    num_epochs: int = 150
    batch_size: int = 4

    lr: float = 1e-4
    min_lr: float = 1e-6
    betas: tuple[float, float] = (0.9, 0.999)
    weight_decay: float = 1e-4

    grad_clip: float = 1.0

    log_every: int = 10
    save_every: int = 1

    use_amp: bool = False
    seed: int = 42


@dataclass
class EvalConfig:
    batch_size: int = 4
    clip_hu: tuple[float, float] = (-1024.0, 1024.0)

    save_metrics_csv: bool = True
    save_visual_examples: bool = True
    num_visual_examples: int = 5


@dataclass
class ExperimentConfig:
    paths: PathsConfig = field(default_factory=PathsConfig)
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)

    def create_dirs(self) -> None:
        self.paths.output_dir.mkdir(parents=True, exist_ok=True)
        self.paths.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.paths.figure_dir.mkdir(parents=True, exist_ok=True)
        self.paths.metrics_dir.mkdir(parents=True, exist_ok=True)


def get_config() -> ExperimentConfig:
    config = ExperimentConfig()
    config.create_dirs()
    return config