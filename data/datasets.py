from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import pydicom
import torch
from torch.utils.data import Dataset

from data.schemas import DenoiseMeta, DenoiseSample


def dicom_to_hu(path: str | Path) -> np.ndarray:
    path = Path(path)

    ds = pydicom.dcmread(str(path))

    image = ds.pixel_array.astype(np.float32)

    slope = float(getattr(ds, "RescaleSlope", 1.0))
    intercept = float(getattr(ds, "RescaleIntercept", 0.0))

    image_hu = image * slope + intercept

    return image_hu.astype(np.float32)


def clip_hu_image(
    image: np.ndarray,
    clip_hu: tuple[float, float],
) -> np.ndarray:
    low, high = clip_hu
    return np.clip(image, low, high).astype(np.float32)


def normalize_pair_using_qd(
    qd_hu: np.ndarray,
    fd_hu: np.ndarray,
    eps: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    mean = float(qd_hu.mean())
    std = float(qd_hu.std())

    if std < eps:
        std = eps

    qd_norm = (qd_hu - mean) / std
    fd_norm = (fd_hu - mean) / std

    return qd_norm.astype(np.float32), fd_norm.astype(np.float32), mean, std


def to_chw_tensor(image: np.ndarray) -> torch.Tensor:
    if image.ndim != 2:
        raise ValueError(f"Expected 2D image, got shape {image.shape}")

    return torch.from_numpy(image).float().unsqueeze(0)


def _find_column(
    df: pd.DataFrame,
    candidates: list[str],
    required: bool = True,
) -> Optional[str]:
    columns_lower = {col.lower(): col for col in df.columns}

    for candidate in candidates:
        if candidate.lower() in columns_lower:
            return columns_lower[candidate.lower()]

    if required:
        raise ValueError(
            f"Could not find any of these columns in CSV: {candidates}. "
            f"Available columns: {list(df.columns)}"
        )

    return None


class MayoPairedDataset(Dataset):
    """
    Paired Mayo LDCT dataset.

    Expected CSV columns can be any of these names:

        FD / clean path:
            fd_path, full_dose_path, clean_path, A

        QD / noisy path:
            qd_path, quarter_dose_path, noisy_path, B

    The dataset returns:
        noisy = normalized quarter-dose image
        clean = normalized full-dose image
        noise = noisy - clean
    """

    def __init__(
        self,
        csv_file: str | Path,
        clip_hu: tuple[float, float] = (-1024.0, 1024.0),
        check_files: bool = False,
    ) -> None:
        self.csv_file = Path(csv_file)
        self.clip_hu = clip_hu

        if not self.csv_file.exists():
            raise FileNotFoundError(f"CSV file not found: {self.csv_file}")

        self.df = pd.read_csv(self.csv_file)

        self.fd_col = _find_column(
            self.df,
            candidates=[
                "fd_path",
                "full_dose_path",
                "full_dose",
                "clean_path",
                "clean",
                "A",
            ],
            required=True,
        )

        self.qd_col = _find_column(
            self.df,
            candidates=[
                "qd_path",
                "quarter_dose_path",
                "quarter_dose",
                "noisy_path",
                "noisy",
                "B",
            ],
            required=True,
        )

        self.patient_col = _find_column(
            self.df,
            candidates=[
                "patient_id",
                "patient",
                "case_id",
                "case",
            ],
            required=False,
        )

        self.instance_col = _find_column(
            self.df,
            candidates=[
                "instance_number",
                "instance",
                "slice",
                "slice_index",
                "slice_id",
            ],
            required=False,
        )

        if check_files:
            self._check_files()

    def _check_files(self) -> None:
        missing = []

        for _, row in self.df.iterrows():
            fd_path = Path(row[self.fd_col])
            qd_path = Path(row[self.qd_col])

            if not fd_path.exists():
                missing.append(str(fd_path))

            if not qd_path.exists():
                missing.append(str(qd_path))

        if missing:
            raise FileNotFoundError(
                f"Found {len(missing)} missing files. First few: {missing[:5]}"
            )

    def __len__(self) -> int:
        return len(self.df)

    def _get_patient_id(self, row: pd.Series) -> Optional[str]:
        if self.patient_col is not None:
            value = row[self.patient_col]
            if pd.notna(value):
                return str(value)

        return None

    def _get_instance_number(self, row: pd.Series) -> Optional[int]:
        if self.instance_col is not None:
            value = row[self.instance_col]
            if pd.notna(value):
                try:
                    return int(value)
                except Exception:
                    return None

        return None

    def __getitem__(self, index: int) -> DenoiseSample:
        row = self.df.iloc[index]

        fd_path = str(row[self.fd_col])
        qd_path = str(row[self.qd_col])

        fd_hu = dicom_to_hu(fd_path)
        qd_hu = dicom_to_hu(qd_path)

        fd_hu = clip_hu_image(fd_hu, self.clip_hu)
        qd_hu = clip_hu_image(qd_hu, self.clip_hu)

        qd_norm, fd_norm, mean, std = normalize_pair_using_qd(
            qd_hu=qd_hu,
            fd_hu=fd_hu,
        )

        noise_norm = qd_norm - fd_norm

        noisy_tensor = to_chw_tensor(qd_norm)
        clean_tensor = to_chw_tensor(fd_norm)
        noise_tensor = to_chw_tensor(noise_norm)

        mean_tensor = torch.tensor(float(mean), dtype=torch.float32)
        std_tensor = torch.tensor(float(std), dtype=torch.float32)

        meta = DenoiseMeta(
            fd_path=fd_path,
            qd_path=qd_path,
            patient_id=self._get_patient_id(row),
            instance_number=self._get_instance_number(row),
        )

        return DenoiseSample(
            noisy=noisy_tensor,
            clean=clean_tensor,
            noise=noise_tensor,
            mean=mean_tensor,
            std=std_tensor,
            meta=meta,
        )