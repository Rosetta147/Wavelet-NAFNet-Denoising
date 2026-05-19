from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pydicom
import torch
from matplotlib.patches import Rectangle

from data.collate import DenoiseBatch
from data.schemas import DenoiseOutput


def get_dicom_window(
    ds: pydicom.dataset.FileDataset,
    index: int = 0,
    default_center: float = 40.0,
    default_width: float = 400.0,
) -> tuple[float, float, float, float]:
    """
    Read window center/width from a DICOM header.

    Returns:
        window_center, window_width, vmin, vmax
    """
    wc = ds.get("WindowCenter", default_center)
    ww = ds.get("WindowWidth", default_width)

    if not isinstance(wc, (int, float)):
        wc = float(wc[index])
    else:
        wc = float(wc)

    if not isinstance(ww, (int, float)):
        ww = float(ww[index])
    else:
        ww = float(ww)

    vmin = wc - ww / 2.0
    vmax = wc + ww / 2.0

    return wc, ww, vmin, vmax


def denormalize_image(
    image: np.ndarray,
    mean: float,
    std: float,
) -> np.ndarray:
    """
    Convert normalized image back to HU-like scale.
    """
    return image * std + mean


def denormalize_noise(
    noise: np.ndarray,
    std: float,
) -> np.ndarray:
    """
    Convert normalized noise back to HU-like scale.

    Noise is a difference term, so it is multiplied by std only.
    """
    return noise * std


def _to_numpy_2d(tensor: torch.Tensor) -> np.ndarray:
    """
    Convert tensor [H, W] or [1, H, W] to 2D numpy.
    """
    tensor = tensor.detach().cpu()

    if tensor.ndim == 3:
        tensor = tensor[0]

    return tensor.numpy()


def _add_rectangle(
    ax,
    roi: Optional[tuple[int, int, int, int]],
    edgecolor: str = "yellow",
    linewidth: float = 2.0,
) -> None:
    """
    Add rectangle ROI to an axis.

    roi format:
        (x, y, width, height)
    """
    if roi is None:
        return

    x, y, w, h = roi
    rect = Rectangle(
        (x, y),
        w,
        h,
        fill=False,
        edgecolor=edgecolor,
        linewidth=linewidth,
    )
    ax.add_patch(rect)


def prepare_visual_arrays(
    batch: DenoiseBatch,
    pred: Optional[DenoiseOutput] = None,
    index: int = 0,
    window_index: int = 0,
    use_fd_window: bool = True,
) -> dict[str, np.ndarray | float | str | int]:
    """
    Prepare denormalized arrays for visualization.

    Returned arrays:
        noisy_hu
        target_clean_hu
        target_noise_hu
        pred_clean_hu, if pred is provided
        pred_noise_hu, if pred is provided
    """
    noisy_norm = _to_numpy_2d(batch.noisy[index])
    target_clean_norm = _to_numpy_2d(batch.clean[index])
    target_noise_norm = _to_numpy_2d(batch.noise[index])

    mean_i = float(batch.means[index])
    std_i = float(batch.stds[index])

    noisy_hu = denormalize_image(noisy_norm, mean_i, std_i)
    target_clean_hu = denormalize_image(target_clean_norm, mean_i, std_i)
    target_noise_hu = denormalize_noise(target_noise_norm, std_i)

    meta = batch.meta[index]
    qd_path = Path(meta.qd_path)
    fd_path = Path(meta.fd_path)

    display_path = fd_path if use_fd_window else qd_path
    display_ds = pydicom.dcmread(str(display_path), stop_before_pixels=True)

    wc, ww, vmin, vmax = get_dicom_window(
        display_ds,
        index=window_index,
    )

    output: dict[str, np.ndarray | float | str | int] = {
        "noisy_hu": noisy_hu,
        "target_clean_hu": target_clean_hu,
        "target_noise_hu": target_noise_hu,
        "mean": mean_i,
        "std": std_i,
        "wc": wc,
        "ww": ww,
        "vmin": vmin,
        "vmax": vmax,
        "patient_id": meta.patient_id or "unknown",
        "instance_number": meta.instance_number or -1,
    }

    if pred is not None:
        pred_clean_norm = _to_numpy_2d(pred.clean[index])
        pred_noise_norm = _to_numpy_2d(pred.noise[index])

        pred_clean_hu = denormalize_image(pred_clean_norm, mean_i, std_i)
        pred_noise_hu = denormalize_noise(pred_noise_norm, std_i)

        output["pred_clean_hu"] = pred_clean_hu
        output["pred_noise_hu"] = pred_noise_hu

    return output


def show_batch_example(
    batch: DenoiseBatch,
    pred: Optional[DenoiseOutput] = None,
    index: int = 0,
    window_index: int = 0,
    use_fd_window: bool = True,
    roi: Optional[tuple[int, int, int, int]] = None,
) -> None:
    """
    Show one batch example.

    If pred is provided, displays:
        Noisy | FD reference | Target noise | Predicted clean | Predicted noise

    If pred is None, displays:
        Noisy | FD reference | Target noise
    """
    arrays = prepare_visual_arrays(
        batch=batch,
        pred=pred,
        index=index,
        window_index=window_index,
        use_fd_window=use_fd_window,
    )

    vmin = float(arrays["vmin"])
    vmax = float(arrays["vmax"])
    wc = float(arrays["wc"])
    ww = float(arrays["ww"])

    patient_id = str(arrays["patient_id"])
    instance_number = int(arrays["instance_number"])

    noisy_hu = arrays["noisy_hu"]
    target_clean_hu = arrays["target_clean_hu"]
    target_noise_hu = arrays["target_noise_hu"]

    if pred is not None:
        pred_clean_hu = arrays["pred_clean_hu"]
        pred_noise_hu = arrays["pred_noise_hu"]

        noise_lim = max(
            abs(target_noise_hu.min()),
            abs(target_noise_hu.max()),
            abs(pred_noise_hu.min()),
            abs(pred_noise_hu.max()),
        )

        images = [
            noisy_hu,
            target_clean_hu,
            target_noise_hu,
            pred_clean_hu,
            pred_noise_hu,
        ]

        titles = [
            f"Noisy\n{patient_id} | {instance_number}",
            f"FD reference\nWC={wc:.0f}, WW={ww:.0f}",
            "Target noise",
            "Predicted clean",
            "Predicted noise",
        ]

        cmaps = ["gray", "gray", "gray", "gray", "gray"]
        vmins = [vmin, vmin, -noise_lim, vmin, -noise_lim]
        vmaxs = [vmax, vmax, noise_lim, vmax, noise_lim]

    else:
        noise_lim = max(
            abs(target_noise_hu.min()),
            abs(target_noise_hu.max()),
        )

        images = [
            noisy_hu,
            target_clean_hu,
            target_noise_hu,
        ]

        titles = [
            f"Noisy\n{patient_id} | {instance_number}",
            f"FD reference\nWC={wc:.0f}, WW={ww:.0f}",
            "Target noise",
        ]

        cmaps = ["gray", "gray", "gray"]
        vmins = [vmin, vmin, -noise_lim]
        vmaxs = [vmax, vmax, noise_lim]

    fig, axes = plt.subplots(
        1,
        len(images),
        figsize=(4 * len(images), 4),
    )

    if len(images) == 1:
        axes = [axes]

    for ax, img, title, cmap, img_vmin, img_vmax in zip(
        axes,
        images,
        titles,
        cmaps,
        vmins,
        vmaxs,
    ):
        ax.imshow(
            img,
            cmap=cmap,
            vmin=img_vmin,
            vmax=img_vmax,
        )
        ax.set_title(title, fontsize=10, pad=4)
        ax.axis("off")

        if "noise" not in title.lower():
            _add_rectangle(ax, roi)

    plt.tight_layout()
    plt.show()


def save_batch_comparison_figure(
    batch: DenoiseBatch,
    pred: DenoiseOutput,
    save_path: str | Path,
    index: int = 0,
    window_index: int = 0,
    use_fd_window: bool = True,
    roi: Optional[tuple[int, int, int, int]] = None,
    dpi: int = 300,
    show_noise: bool = True,
) -> Path:
    """
    Save high-quality comparison figure.

    If show_noise=True:
        Noisy | FD reference | Target noise | Predicted clean | Predicted noise

    If show_noise=False:
        Noisy | FD reference | Predicted clean
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    arrays = prepare_visual_arrays(
        batch=batch,
        pred=pred,
        index=index,
        window_index=window_index,
        use_fd_window=use_fd_window,
    )

    vmin = float(arrays["vmin"])
    vmax = float(arrays["vmax"])

    noisy_hu = arrays["noisy_hu"]
    target_clean_hu = arrays["target_clean_hu"]
    pred_clean_hu = arrays["pred_clean_hu"]

    if show_noise:
        target_noise_hu = arrays["target_noise_hu"]
        pred_noise_hu = arrays["pred_noise_hu"]

        noise_lim = max(
            abs(target_noise_hu.min()),
            abs(target_noise_hu.max()),
            abs(pred_noise_hu.min()),
            abs(pred_noise_hu.max()),
        )

        images = [
            noisy_hu,
            target_clean_hu,
            target_noise_hu,
            pred_clean_hu,
            pred_noise_hu,
        ]

        titles = [
            "Noisy",
            "FD reference",
            "Target noise",
            "Predicted clean",
            "Predicted noise",
        ]

        vmins = [vmin, vmin, -noise_lim, vmin, -noise_lim]
        vmaxs = [vmax, vmax, noise_lim, vmax, noise_lim]

    else:
        images = [
            noisy_hu,
            target_clean_hu,
            pred_clean_hu,
        ]

        titles = [
            "Noisy",
            "FD reference",
            "Predicted clean",
        ]

        vmins = [vmin, vmin, vmin]
        vmaxs = [vmax, vmax, vmax]

    fig, axes = plt.subplots(
        1,
        len(images),
        figsize=(3.2 * len(images), 3.4),
    )

    if len(images) == 1:
        axes = [axes]

    for ax, img, title, img_vmin, img_vmax in zip(
        axes,
        images,
        titles,
        vmins,
        vmaxs,
    ):
        ax.imshow(
            img,
            cmap="gray",
            vmin=img_vmin,
            vmax=img_vmax,
        )
        ax.set_title(title, fontsize=10, pad=3)
        ax.axis("off")

        if "noise" not in title.lower():
            _add_rectangle(ax, roi)

    plt.subplots_adjust(
        left=0.01,
        right=0.99,
        top=0.90,
        bottom=0.02,
        wspace=0.04,
    )

    fig.savefig(
        save_path,
        dpi=dpi,
        bbox_inches="tight",
        pad_inches=0.02,
    )

    plt.close(fig)

    return save_path


@torch.no_grad()
def save_random_test_example(
    model: torch.nn.Module,
    loader,
    device: torch.device,
    save_path: str | Path,
    window_index: int = 0,
    use_fd_window: bool = True,
    roi: Optional[tuple[int, int, int, int]] = None,
    dpi: int = 300,
    show_noise: bool = True,
) -> Path:
    """
    Pick one random batch/sample from a loader, run the model, and save comparison.

    This is useful after evaluation.
    """
    model.eval()

    batches = list(loader)
    if len(batches) == 0:
        raise ValueError("Loader is empty.")

    batch_id = int(torch.randint(low=0, high=len(batches), size=(1,)).item())
    batch = batches[batch_id]

    noisy = batch.noisy.to(device)
    pred = model(noisy)

    sample_id = int(torch.randint(low=0, high=batch.noisy.shape[0], size=(1,)).item())

    return save_batch_comparison_figure(
        batch=batch,
        pred=pred,
        save_path=save_path,
        index=sample_id,
        window_index=window_index,
        use_fd_window=use_fd_window,
        roi=roi,
        dpi=dpi,
        show_noise=show_noise,
    )