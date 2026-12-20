"""Predict one co-registered SEN12MS-CR patch without a clear target."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import rasterio
import torch

from config import find_config_using_name
from data.sen12mscr_dataset import process_MS, process_SAR, read_img
from test import get_device, load_model, save_prediction_png, tensor_to_numpy


@torch.inference_mode()
def predict(sar_path, cloudy_path, variant, gpu, output_dir):
    with rasterio.open(sar_path) as sar, rasterio.open(cloudy_path) as cloudy:
        if sar.count != 2 or cloudy.count != 13:
            raise ValueError("Expected two SAR bands and thirteen cloudy optical bands.")
        if sar.shape != (256, 256) or cloudy.shape != sar.shape:
            raise ValueError("Expected a pair of 256 × 256 SEN12MS-CR patches.")
        if sar.crs != cloudy.crs or not sar.transform.almost_equals(cloudy.transform):
            raise ValueError("Mismatched grids. Align the two patches before inference.")
        inputs = np.concatenate([process_SAR(read_img(sar)), process_MS(read_img(cloudy))])
        np.nan_to_num(inputs, copy=False)

    config_name = "ecrformer_light" if variant == "light" else "ecrformer"
    config = find_config_using_name(config_name)()
    checkpoint = Path(__file__).parent / "pretrained" / f"{variant}.ckpt"
    device = get_device(gpu)
    model = load_model(config, str(checkpoint), device)
    pred, _ = model(torch.from_numpy(inputs).unsqueeze(0).to(device))
    bands = tensor_to_numpy(pred[0])
    if not np.isfinite(bands).all():
        raise ValueError("Non-finite prediction. Check the input rasters.")
    output_dir.mkdir(parents=True, exist_ok=True)
    np.save(output_dir / "pred.npy", bands)
    save_prediction_png(output_dir / "pred.png", bands, [3, 2, 1])
    print(f"{variant} on {device} | {bands.shape} {bands.dtype} | "
          f"range [{bands.min():.5f}, {bands.max():.5f}] | {output_dir}")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--sar", required=True, type=Path)
    parser.add_argument("--cloudy", required=True, type=Path)
    parser.add_argument("--variant", choices=("light", "full"), default="light")
    parser.add_argument("--gpu", type=int, default=-1, help="CUDA index, or -1 for CPU")
    parser.add_argument("--output-dir", type=Path, default=Path("results/patch"))
    args = parser.parse_args()
    predict(args.sar, args.cloudy, args.variant, args.gpu, args.output_dir)
