<div align="center">

<img src="assets/banner.jpg" width="100%" alt="ECRformer combines cloudy optical imagery and SAR to recover structure and render texture">

## ECRformer: An Efficient Cloud Removal Transformer with Semantic-Decoupled Learning for Multimodal Satellite Imagery

**[ISPRS Journal of Photogrammetry and Remote Sensing](https://doi.org/10.1016/j.isprsjprs.2026.04.009), 237 (2026), 323–338**

[Zaiyan Zhang](https://zzaiyan.github.io/)<sup>a</sup>, Jie Li<sup>a,\*</sup>, Yuanqi Liang<sup>b</sup>, Jining Yan<sup>d</sup>, Yi Xiao<sup>e</sup>, Xin Su<sup>c</sup>, Qiangqiang Yuan<sup>a,\*</sup>

<sup>a</sup> SGG, Wuhan University<br>
<sup>b</sup> SRSIE, Wuhan University<br>
<sup>c</sup> SAI, Wuhan University<br>
<sup>d</sup> SCS, China University of Geosciences (Wuhan)<br>
<sup>e</sup> SCSAI, Zhengzhou University<br>
<sup>\*</sup> Corresponding authors

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-orange.svg)](https://zzaiyan.github.io/assets/pubs/ecrformer.pdf)
[![Project](https://img.shields.io/badge/Project-Page-007C83.svg)](https://zzaiyan.com/ecrformer/)
[![Checkpoints](https://img.shields.io/badge/Weights-Full_%26_Light-3972B8.svg)](pretrained/)
[![SEN12MS-CR](https://img.shields.io/badge/Data-SEN12MS--CR-green.svg)](https://patricktum.github.io/cloud_removal/sen12mscr/)
[![License](https://img.shields.io/badge/License-GPL--3.0-lightgrey.svg)](LICENSE)

[Updates](#updates) · [Overview](#overview) · [Results](#results) · [Model Zoo](#model-zoo) · [Quick Start](#quick-start) · [Evaluation](#evaluation) · [Training](#training) · [Citation](#citation)

</div>

> **Cloud removal with optical and radar imagery.** ECRformer estimates 13 Sentinel-2 bands from a cloudy observation and co-registered Sentinel-1 radar. [Compare four scenes](https://zzaiyan.com/ecrformer/#compare) or [run one patch](#quick-start) with the included weights.

## Updates

- **2026-12** · Launched the [project page](https://zzaiyan.com/ecrformer/) and added [single-patch inference](predict.py) from a radar and cloudy optical pair.
- **2026-11** · Fixed ROI matching to prevent leakage between training, validation and test splits.
- **2026-05** · Updated the evaluation script, visualization notebook and pretrained weights.
- **2026-04** · ECRformer was accepted by *ISPRS Journal of Photogrammetry and Remote Sensing*.
- **2026-03** · Released the code.
- **2025-11** · Created the repository.

## Overview

Radar traces field boundaries through clouds. Clear parts of the optical image supply color and texture. ECRformer uses the two sensors together to estimate structure and texture.

- **Efficient attention.** Cross-Covariance Attention (XCA) mixes feature channels. Multi-Dilation Window Attention (MDWA) gathers spatial context at several scales, from narrow roads to large fields.
- **Semantic-Decoupled Feature Learning (SDFL).** During training, auxiliary supervision emphasizes structural similarity (SSIM) in the encoder and pixel accuracy (L1) in the decoder to refine texture.

<p align="center">
  <a href="assets/ecrformer.png"><img src="assets/ecrformer.png" width="96%" alt="U-shaped ECRformer backbone with structure supervision in the encoder and texture supervision in the decoder"></a><br>
  <em><a href="https://zzaiyan.github.io/assets/pubs/ecrformer.pdf#page=4">Figure 2</a> · ECRformer architecture and intermediate training targets.</em>
</p>

## Results

### Roads and farmland

<p align="center">
  <a href="assets/comparison.webp"><img src="assets/comparison.webp" width="744" alt="Cloudy optical, SAR, ECRformer and clear reference for a road junction and farmland"></a><br>
  <em><a href="https://zzaiyan.github.io/assets/pubs/ecrformer.pdf#page=8">Figure 5(b,d)</a> · Crops from two SEN12MS-CR test scenes. The rightmost column shows the clear reference.</em>
</p>

Follow the curved road into the junction in the first row. In the second, compare the outline of the central field with the clear reference. [Zoom in and switch between Full and Light](https://zzaiyan.com/ecrformer/#compare).

### Different cloud cover conditions

<p align="center">
  <a href="assets/example_via_cloud_coverage.svg"><img src="assets/example_via_cloud_coverage.svg" width="96%" alt="Five cloud cover ranges from 0–20% to 80–100%, with SAR, cloudy optical and ECRformer predictions in three rows"></a><br>
  <em><a href="https://zzaiyan.github.io/assets/pubs/ecrformer.pdf#page=10">Figure 7</a> · Each column shows one scene. From top to bottom, the rows show SAR input, cloudy optical input and the ECRformer prediction.</em>
</p>

ECRformer averages **36.75 dB** PSNR at 0–20% cloud cover and **30.09 dB** at 80–100%, compared with 29.89 dB for EMRDM in the highest range ([Table 2](https://zzaiyan.github.io/assets/pubs/ecrformer.pdf#page=10)). SAR misalignment also reduces accuracy ([Figure 15](https://zzaiyan.github.io/assets/pubs/ecrformer.pdf#page=14)).

### Accuracy and efficiency

<p align="center">
  <a href="assets/table1.png"><img src="assets/table1.png" width="100%" alt="Paper results for SEN12MS-CR and LuojiaSET-OSFCR, including MAE, SAM, PSNR, SSIM and LPIPS"></a><br>
  <em><a href="https://zzaiyan.github.io/assets/pubs/ecrformer.pdf#page=7">Table 1</a> · Test results on SEN12MS-CR and cross-domain results on LuojiaSET-OSFCR. Select the table to enlarge it.</em>
</p>

The paper reports **PSNR (dB) / SSIM** on two test sets. Higher is better for both metrics.

| Test set | Light | Full |
| --- | ---: | ---: |
| SEN12MS-CR | 32.75 / 0.920 | **33.37 / 0.932** |
| LuojiaSET | 32.41 / 0.918 | **33.05 / 0.929** |

For comparison, EMRDM scored 32.14 / 0.924 on SEN12MS-CR and 32.15 / 0.921 on [LuojiaSET-OSFCR](https://github.com/RSIIPAC/LuojiaSET-OSFCR). The paper uses LuojiaSET-OSFCR for cross-domain testing. The evaluation commands below use the SEN12MS-CR loader.

## Model Zoo

Both checkpoints ship in [pretrained/](pretrained/). Use the matching config for evaluation and training.

- **Light** · [light.ckpt](https://raw.githubusercontent.com/zzaiyan/ECRformer/master/pretrained/light.ckpt) · [`ecrformer_light`](config/ecrformer_light_config.py)
- **Full** · [full.ckpt](https://raw.githubusercontent.com/zzaiyan/ECRformer/master/pretrained/full.ckpt) · [`ecrformer`](config/ecrformer_config.py)

| Cost | Light | Full |
| --- | ---: | ---: |
| Parameters | 3.70 M | 11.29 M |
| FLOPs | 35.78 G | 102.47 G |
| GPU hours | 78.4 | 142.1 |

[Table 5](https://zzaiyan.github.io/assets/pubs/ecrformer.pdf#page=13) reports these costs on a server with four NVIDIA RTX 4090 GPUs. GPU hours measure training cost. EMRDM used 39.13 M parameters, 417.85 G FLOPs and 231.7 GPU hours.

<details>
<summary>Architecture settings</summary>

| Setting | Light | Full |
| --- | ---: | ---: |
| Embedding width | 32 | 48 |
| Blocks per stage | 2, 2, 1 | 2, 3, 2 |
| Bottleneck blocks | 1 | 2 |
| Refinement blocks | 2 | 4 |

</details>

## Quick Start

Run from the repository root. The CPU example uses **Python 3.12**. For CUDA, install matching PyTorch and torchvision wheels first.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### Run one patch

Obtain the **spring** S1 and S2 cloudy archives from [SEN12MS-CR](https://patricktum.github.io/cloud_removal/sen12mscr/) using the provider's download instructions. Extract them under one directory. The example uses **scene 106, patch 30** in the test split. Only the two named TIFFs are needed for prediction.

```bash
export SEN12MSCR_ROOT=/path/to/SEN12MS-CR
python predict.py \
  --sar "$SEN12MSCR_ROOT/ROIs1158_spring_s1/s1_106/ROIs1158_spring_s1_106_p30.tif" \
  --cloudy "$SEN12MSCR_ROOT/ROIs1158_spring_s2_cloudy/s2_cloudy_106/ROIs1158_spring_s2_cloudy_106_p30.tif" \
  --variant light --output-dir results/light
```

The CPU command prints the output shape and range. Open `results/light/pred.png` for a B4/B3/B2 preview (3× brightness, clipped for display). `pred.npy` contains all 13 bands as float32 in **(13, 256, 256)** order, before display clipping. Add `--gpu 0` for CUDA. For the larger network, use `--variant full --output-dir results/full`.

**CPU check on spring 106 / p30.** The predictions ranged from 0.00114 to 0.36954 for Light and 0.00058 to 0.37527 for Full. These values come from one test patch exported locally to TIFF. They may vary slightly across platforms.

<details>
<summary>Tested environment, alignment and preprocessing</summary>

The CPU check used Python 3.12, PyTorch 2.7.1, torchvision 0.22.1, PyTorch Lightning 2.6.5 and rasterio 1.5.2.

Use co-registered 256 × 256 patches in the original band order and units. Check that corresponding landmarks line up in both images. The released loader clips **both** SAR channels to [−25, 0] dB and optical bands to [0, 10000], then scales each to [0, 1]. Section 4.1.1 specifies a different lower bound for VH (−35 dB). Both `predict.py` and `test.py` use the released normalization.

</details>

## Evaluation

Evaluation requires a **clear S2 reference** for each input pair. Add the clear S2 archive under the same root, matching the season, scene and patch ID. For the example above, the target is `ROIs1158_spring_s2/s2_106/ROIs1158_spring_s2_106_p30.tif`. The [loader](data/sen12mscr_dataset.py) indexes complete triplets by ROI and skips missing pairs. Verify the printed count. The first evaluation may download VGG16 weights for RGB LPIPS.

```bash
python test.py --config ecrformer_light --ckpt-path pretrained/light.ckpt \
  --gpu -1 --num-workers 0 --batch-size 1 --max-samples 1 --export-format both
python test.py --config ecrformer --ckpt-path pretrained/full.ckpt \
  --gpu -1 --num-workers 0 --batch-size 1 --max-samples 1 --export-format both
```

With just the example triplet, expect one row for `ROIs1158_spring_s2_106_p30` in `results/<config>/test/metrics.csv`. With more files, `--max-samples 1` takes the first indexed sample. Remove that limit for the complete test split and use `--gpu 0` for CUDA. Choose `--export-format none` for metrics only.

<details>
<summary>Metrics, exports, visualization and checkpoint selection</summary>

- `summary.json` reports the count and means of RMSE, MAE, PSNR (dB), SAM (degrees), SSIM and LPIPS.
- `pred_npz/` and `pred_rgb/` hold per-patch predictions. Set the matching configuration in [the notebook](visualize_predictions.ipynb) to inspect SAR, cloudy RGB, predictions, targets and errors for multiple samples. The notebook uses the same RGB rendering as `test.py` and can compute per-band statistics from the NPZ exports.
- Without `--ckpt-path`, evaluation searches the latest experiment version, preferring `last.ckpt`.
- The default [raw TIFF loader](data/sen12mscr_dataset.py) expects the S1, cloudy S2 and clear S2 trees shown above. The [NPZ loader](data/npz_dataset.py) remains available for legacy workflows.

</details>

## Training

For training, unpack **all seasons** under the same root. [Default splits](config/base_config.py) use train and val for fitting, test for evaluation. Use separate run names (for example, `--name my_experiment`) or `--no-resume` to start fresh.

```bash
python train.py --config ecrformer --gpu 0 --no-resume
python train.py --config ecrformer_light --gpu 0 --no-resume
tensorboard --logdir experiments/
```

TensorBoard logs and training checkpoints go under `experiments/`. Both configurations accumulate 16 examples per optimizer step on one GPU (4 × 4 or 8 × 2). The public [training loop](train.py) uses AdamW and MultiStepLR. Section 4.1.3 describes a validation-plateau schedule. The included checkpoints are for evaluation. Resume training from a Lightning training checkpoint.

## Citation

```bibtex
@article{zhang2026ecrformer,
    title     = {{ECRformer: An efficient cloud removal Transformer with semantic-decoupled learning for multimodal satellite imagery}},
    author    = {Zhang, Zaiyan and Li, Jie and Liang, Yuanqi and Yan, Jining and Xiao, Yi and Su, Xin and Yuan, Qiangqiang},
    journal   = {ISPRS Journal of Photogrammetry and Remote Sensing},
    volume    = {237},
    pages     = {323--338},
    year      = {2026},
    publisher = {Elsevier},
    doi       = {10.1016/j.isprsjprs.2026.04.009}
}
```

## Credits and contact

The repository carries the [GNU GPL v3 license](LICENSE). Use the datasets under the providers’ terms and cite the original sources. The comparison panels come from the authors’ paper. The raw scenes are distributed separately by the dataset providers.

Thanks to [Restormer](https://github.com/swz30/Restormer), [timm](https://github.com/huggingface/pytorch-image-models) and [PyTorch Lightning](https://github.com/Lightning-AI/pytorch-lightning).

Contact [Zaiyan Zhang](mailto:zzaiyan@whu.edu.cn) or [1@zzaiyan.com](mailto:1@zzaiyan.com). [DeepWiki](https://deepwiki.com/zzaiyan/ECRformer)
