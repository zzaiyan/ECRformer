# ECRformer

**[ECRformer: An efficient cloud removal Transformer with semantic-decoupled learning for multimodal satellite imagery](https://doi.org/10.1016/j.isprsjprs.2026.04.009)**<br>
*ISPRS Journal of Photogrammetry and Remote Sensing*, 237 (2026), 323–338

[Zaiyan Zhang](https://zzaiyan.github.io/)<sup>a</sup>, Jie Li<sup>a,✉</sup>, Yuanqi Liang<sup>b</sup>, Jining Yan<sup>d</sup>, Yi Xiao<sup>e</sup>, Xin Su<sup>c</sup>, Qiangqiang Yuan<sup>a,✉</sup>

<sup>a,b,c</sup> Wuhan University · <sup>d</sup> China University of Geosciences (Wuhan) · <sup>e</sup> Zhengzhou University · ✉ Corresponding authors

[Paper PDF](https://zzaiyan.github.io/assets/pubs/ecrformer.pdf) · [Checkpoints](pretrained/) · [SEN12MS-CR](https://patricktum.github.io/cloud_removal/sen12mscr/) · [Run one patch](#run-one-patch) · [Citation](#citation)

ECRformer estimates 13 optical bands from a cloudy Sentinel-2 patch and co-registered Sentinel-1 radar. Follow the curved road in the first row. In the second row, dense clouds hide most of the fields. The model recovers some boundaries but misses fine details visible in the reference.

| Cloudy | SAR | ECRformer | Clear reference |
| :---: | :---: | :---: | :---: |
| ![Road under clouds](assets/b-cloudy.webp) | ![Road in SAR](assets/b-sar.webp) | ![Reconstructed road](assets/b-full.webp) | ![Reference road](assets/b-label.webp) |
| ![Fields under clouds](assets/d-cloudy.webp) | ![Fields in SAR](assets/d-sar.webp) | ![Reconstructed fields](assets/d-full.webp) | ![Reference fields](assets/d-label.webp) |

*SEN12MS-CR test scenes from [Fig. 5(b,d)](https://zzaiyan.github.io/assets/pubs/ecrformer.pdf#page=8) of Zhang et al. (2026). Cropped RGB and radar previews from the published comparison. See also [five cloud-cover ranges](assets/example_via_cloud_coverage.svg) (Fig. 7, no reference row).*

## Run one patch

Both checkpoints ship with the repository. Run from the repository root. The CPU example was checked with Python 3.12, PyTorch 2.7.1, torchvision 0.22.1, Lightning 2.6.5 and rasterio 1.5.2. For CUDA, install the matching PyTorch and torchvision wheels first.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Obtain the **spring** S1 and S2 cloudy archives from [SEN12MS-CR](https://patricktum.github.io/cloud_removal/sen12mscr/) using the provider's download instructions. Extract them under one directory. The example uses **scene 106, patch 30** in the test split. Only the two named TIFFs are needed for prediction.

```bash
export SEN12MSCR_ROOT=/path/to/SEN12MS-CR
python predict.py \
  --sar "$SEN12MSCR_ROOT/ROIs1158_spring_s1/s1_106/ROIs1158_spring_s1_106_p30.tif" \
  --cloudy "$SEN12MSCR_ROOT/ROIs1158_spring_s2_cloudy/s2_cloudy_106/ROIs1158_spring_s2_cloudy_106_p30.tif" \
  --variant light --output-dir results/light
```

The CPU command prints the output shape and range. Open `results/light/pred.png` for a B4/B3/B2 preview (3× brightness, clipped for display). `pred.npy` contains all 13 bands as float32 in **(13, 256, 256)** order, before display clipping. Add `--gpu 0` for CUDA. For the larger network, use `--variant full --output-dir results/full`.

| Variant | Config | Weights | Width | Blocks incl. bottleneck | Refinement |
| --- | --- | --- | ---: | --- | ---: |
| light | `ecrformer_light` | [light.ckpt](pretrained/light.ckpt) | 32 | 2, 2, 1, 1 | 2 |
| full | `ecrformer` | [full.ckpt](pretrained/full.ckpt) | 48 | 2, 3, 2, 2 | 4 |

As a single-patch check, the spring 106 / p30 test arrays produced ranges of about [0.00114, 0.36954] (Light) and [0.00058, 0.37527] (Full) on CPU. The arrays were exported to TIFF locally. Values may vary slightly across platforms.

Use co-registered 256 × 256 patches in the original band order and units. Matching grid metadata alone cannot guarantee alignment. The released loader clips **both** SAR channels to [−25, 0] dB and optical bands to [0, 10000], then scales each to [0, 1]. Section 4.1.1 specifies a different lower bound for VH (−35 dB). The two entry points here use the released normalization.

## Evaluate and train

For evaluation, add the clear S2 archive. Keep matching filenames across all three trees. For the example above the target is `ROIs1158_spring_s2/s2_106/ROIs1158_spring_s2_106_p30.tif`. The [loader](data/sen12mscr_dataset.py) indexes complete triplets by ROI and skips missing pairs. Verify the printed count. The first evaluation may download VGG16 weights for RGB LPIPS.

```bash
python test.py --config ecrformer_light --ckpt-path pretrained/light.ckpt \
  --gpu -1 --num-workers 0 --batch-size 1 --max-samples 1 --export-format both
python test.py --config ecrformer --ckpt-path pretrained/full.ckpt \
  --gpu -1 --num-workers 0 --batch-size 1 --max-samples 1 --export-format both
```

With just the example triplet, expect one row for `ROIs1158_spring_s2_106_p30` in `results/<config>/test/metrics.csv`. With more files, `--max-samples 1` takes the first indexed sample. Remove that limit for the complete test split and use `--gpu 0` for CUDA. Choose `--export-format none` for metrics only.

- `summary.json` reports the count and means of RMSE, MAE, PSNR (dB), SAM (degrees), SSIM and LPIPS.
- `pred_npz/` and `pred_rgb/` hold per-patch predictions. Set the matching configuration in [the notebook](visualize_predictions.ipynb) to inspect predictions, targets and errors.
- Without `--ckpt-path`, evaluation searches the latest experiment version, preferring `last.ckpt`.

For training, unpack **all seasons** under the same root. [Default splits](config/base_config.py) use train and val for fitting, test for evaluation. Use separate run names or `--no-resume` to start fresh.

```bash
python train.py --config ecrformer --gpu 0 --no-resume
python train.py --config ecrformer_light --gpu 0 --no-resume
tensorboard --logdir experiments/
```

Both configurations accumulate 16 examples per optimizer step on one GPU (4 × 4 or 8 × 2). The public [training loop](train.py) uses AdamW and MultiStepLR. Section 4.1.3 describes a validation-plateau schedule. The included checkpoints are for evaluation. Resume training from a Lightning training checkpoint.

## How it works

[![U-shaped network with encoder structure supervision and decoder texture supervision](assets/ecrformer.png)](assets/ecrformer.png)

[Figure 2](https://zzaiyan.github.io/assets/pubs/ecrformer.pdf#page=4) · [Concept banner](assets/banner.jpg)

Radar helps trace boundaries through clouds. Cross-covariance attention mixes feature channels, while multi-dilation window attention samples spatial context at several scales. Semantic-Decoupled Feature Learning (SDFL) supervises intermediate encoder outputs with an emphasis on structure (SSIM) and decoder outputs with an emphasis on texture (L1). These auxiliary targets are used during training.

## Reported results

[Table 1](https://zzaiyan.github.io/assets/pubs/ecrformer.pdf#page=7) · [Table 5](https://zzaiyan.github.io/assets/pubs/ecrformer.pdf#page=13) · PSNR (dB) / SSIM ↑ · [Complete comparison](assets/table1.png)

| Model | SEN12MS-CR test | LuojiaSET-OSFCR | Params ↓ | FLOPs ↓ | GPU hours ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| EMRDM | 32.14 / 0.924 | 32.15 / 0.921 | 39.13 M | 417.85 G | 231.7 |
| ECRformer-Light | 32.75 / 0.920 | 32.41 / 0.918 | 3.70 M | 35.78 G | 78.4 |
| ECRformer | 33.37 / 0.932 | 33.05 / 0.929 | 11.29 M | 102.47 G | 142.1 |

These are paper results. The authors used a server with four RTX 4090 GPUs. GPU hours measure training cost. [LuojiaSET-OSFCR](https://github.com/RSIIPAC/LuojiaSET-OSFCR) is a cross-domain test set without a dedicated loader here. Dense cloud and SAR misalignment reduce accuracy (Table 2 and Fig. 15). Treat reconstructed details as estimates.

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
