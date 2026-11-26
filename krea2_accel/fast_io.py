"""Optional GPU color conversion and a lossless unfiltered PNG writer."""

from functools import wraps
import json
from pathlib import Path
import struct
import tempfile
import zlib

from comfy.cli_args import args
from comfy.ldm.wan.vae import WanVAE
import folder_paths
import nodes
import numpy as np
from PIL.PngImagePlugin import PngInfo, putchunk
import torch


IMAGE_SIZES = {(2560, 1920), (2048, 2048)}
LATENT_SIZES = {(320, 240), (256, 256)}


def write_png(file, pixels, metadata):
    height, width, _ = pixels.shape
    rows = np.empty((height, 1 + width * 3), dtype=np.uint8)
    rows[:, 0] = 0
    rows[:, 1:] = pixels.reshape(height, width * 3)
    file.write(b"\x89PNG\r\n\x1a\n")
    putchunk(file, b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
    for kind, data, *_ in metadata.chunks:
        putchunk(file, kind, data)
    putchunk(file, b"IDAT", zlib.compress(rows, level=0))
    putchunk(file, b"IEND")


def install():
    stock_decode = nodes.VAEDecode.decode
    stock_save = nodes.SaveImage.save_images

    @wraps(stock_decode)
    def decode(self, vae, samples):
        latent = samples.get("samples")
        if (
            type(self) is not nodes.VAEDecode or not isinstance(vae.first_stage_model, WanVAE)
            or vae.device.type != "cuda" or not isinstance(latent, torch.Tensor)
            or latent.ndim not in (4, 5) or latent.shape[:2] != (1, 16)
            or (latent.ndim == 5 and latent.shape[2] != 1)
            or tuple(latent.shape[-2:]) not in LATENT_SIZES
        ):
            return stock_decode(self, vae, samples)
        original_device = vae.output_device
        vae.output_device = vae.device
        try:
            return stock_decode(self, vae, samples)
        finally:
            vae.output_device = original_device

    @wraps(stock_save)
    def save(self, images, filename_prefix="ComfyUI", prompt=None, extra_pnginfo=None):
        if (
            type(self) is not nodes.SaveImage or not isinstance(images, torch.Tensor)
            or not images.is_cuda or images.ndim != 4 or images.shape[0] != 1
            or images.shape[-1] != 3 or images.dtype != torch.float32
            or tuple(images.shape[1:3]) not in IMAGE_SIZES
        ):
            return stock_save(self, images, filename_prefix, prompt, extra_pnginfo)

        height, width = images.shape[1:3]
        directory, stem, counter, subfolder, _ = folder_paths.get_save_image_path(
            filename_prefix + self.prefix_append, self.output_dir, width, height,
        )
        stem = stem.replace("%batch_num%", "0")
        filename = f"{stem}_{counter:05}_.png"
        metadata = PngInfo()
        if not args.disable_metadata:
            if prompt is not None:
                metadata.add_text("prompt", json.dumps(prompt))
            for key, value in (extra_pnginfo or {}).items():
                metadata.add_text(key, json.dumps(value))
        pixels = images[0].mul(255).clamp_(0, 255).to(torch.uint8).contiguous().cpu().numpy()
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=directory, suffix=".tmp", delete=False) as file:
                temporary = Path(file.name)
                write_png(file, pixels, metadata)
            temporary.replace(Path(directory) / filename)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        return {"ui": {"images": [{"filename": filename, "subfolder": subfolder, "type": self.type}]},
                "result": (images,)}

    nodes.VAEDecode.decode = decode
    nodes.SaveImage.save_images = save
