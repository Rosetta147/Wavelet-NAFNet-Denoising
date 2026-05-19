from __future__ import annotations

from config import ExperimentConfig
from models.base import BaseDenoiser
from models.wavelet_nafnet import WaveletNAFNet


def build_model(config: ExperimentConfig) -> BaseDenoiser:
    """Build the selected denoising model."""

    model_name = config.model.name.lower()

    if model_name == "wavelet_nafnet":
        return WaveletNAFNet(
            img_channel=config.model.img_channel,
            low_width=config.model.low_width,
            low_enc_blk_nums=config.model.low_enc_blk_nums,
            low_middle_blk_num=config.model.low_middle_blk_num,
            low_dec_blk_nums=config.model.low_dec_blk_nums,
            high_width=config.model.high_width,
            high_enc_blk_nums=config.model.high_enc_blk_nums,
            high_middle_blk_num=config.model.high_middle_blk_num,
            high_dec_blk_nums=config.model.high_dec_blk_nums,
            dropout_rate=config.model.dropout_rate,
            predict_mode=config.model.predict_mode,
            return_subbands=config.model.return_subbands,
        )

    raise ValueError(f"Unknown model name: {config.model.name}")