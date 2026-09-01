# PromptSR: Cascade Prompting for Lightweight Image Super-Resolution

Official PyTorch implementation of **"PromptSR: Cascade Prompting for Lightweight Image
Super-Resolution"**, *IEEE Transactions on Multimedia (TMM)*, vol. 28, pp. 2564–2577, 2026.

[[Paper](https://doi.org/10.1109/TMM.2026.3651035)]

Wenyang Liu, Chen Cai, Jianjun Gao, Kejun Wu, Yi Wang, Kim-Hui Yap, Lap-Pui Chau

<p align="center"><img width="620" src="figures/psnr_params.png"></p>

## Introduction

Window-based self-attention makes lightweight SR Transformers efficient, but it also locks each
token into a small window, and the quadratic cost of attention makes simply enlarging that window
impractical. PromptSR recovers the global receptive field through **prompting** instead.

The building block is the **Cascade Prompting Block (CPB)**, which chains three prompting layers:

- **GAPL** (Global Anchor Prompting Layer) downscales the feature map by a factor *d* to obtain a
  handful of *anchors*, lets them attend to the whole image so that they become **anchor prompts**,
  and then prompts every token with them. Working in the downscaled space cuts the cost of global
  attention to roughly *1/d²*.
- **Two LPLs** (Local Prompting Layers) refine the result locally. They reuse the similarity maps
  produced by the GAPL as extra prompts, the coarse map first and the fine one second, to group
  tokens for category-based self-attention alongside ordinary window attention.

Anchor prompts are also carried over between consecutive CPBs through a weighted update (α), which
keeps the global context consistent across the network.

<p align="center"><img width="900" src="figures/motivation.png"></p>
<p align="center"><img width="900" src="figures/overview.png"></p>

## Models

The two released models differ only in the number of CPBs per residual group:

| Model | CPBs per RG | `depths` | #Params (x2 / x3 / x4) |
| :--- | :---: | :--- | :--- |
| PromptSR | N = 3 | `[9, 9, 9, 9]` | 764K / 770K / 779K |
| PromptSR\* | N = 4 | `[12, 12, 12, 12]` | 982K / 989K / 998K |

All six checkpoints ship with this repository under `pretrained_models/`, so testing works right
after cloning.

## Installation

```bash
git clone https://github.com/wenyang001/PromptSR.git
cd PromptSR

conda create -n promptsr python=3.9
conda activate promptsr

pip install -r requirements.txt
python setup.py develop
```

## Datasets

Trained on the 800 training images of **DIV2K**, evaluated on **Set5**, **Set14**, **BSD100**,
**Urban100** and **Manga109**, with bicubic downsampling. Place the data under `datasets/`
following [datasets/README.md](datasets/README.md).

## Testing

```bash
python basicsr/test.py -opt options/test/PromptSR_SRx4_finetune.yml
```

Swap in any of the six option files under `options/test/`. Results go to `results/`; set
`val: save_img: true` to also write out the SR images.

## Training

The x2 models are trained from scratch for 500K iterations; x3 and x4 are fine-tuned from the
x2 model for 250K iterations. Training uses 4 GPUs with a total batch size of 48 and 64x64 LR
patches.

```bash
# x2 from scratch
torchrun --nproc_per_node=4 --master_port=4321 \
    basicsr/train.py -opt options/train/PromptSR_SRx2_scratch.yml --launcher pytorch

# x3 / x4 fine-tuned from the x2 model
torchrun --nproc_per_node=4 --master_port=4321 \
    basicsr/train.py -opt options/train/PromptSR_SRx3_finetune.yml --launcher pytorch
```

Replace `PromptSR` with `PromptSR_star` for the enhanced model.

## Results

PSNR / SSIM on the Y channel of YCbCr.

| Model | Scale | #Params | Set5 | Set14 | BSD100 | Urban100 | Manga109 |
| :--- | :---: | ---: | :--- | :--- | :--- | :--- | :--- |
| PromptSR | x2 | 764K | 38.30 / 0.9617 | 34.10 / 0.9221 | 32.37 / 0.9022 | 33.39 / 0.9390 | 39.56 / 0.9790 |
| PromptSR\* | x2 | 982K | 38.30 / 0.9617 | 34.13 / 0.9231 | 32.39 / 0.9023 | 33.53 / 0.9396 | 39.60 / 0.9791 |
| PromptSR | x3 | 770K | 34.73 / 0.9300 | 30.68 / 0.8486 | 29.30 / 0.8105 | 29.26 / 0.8725 | 34.63 / 0.9507 |
| PromptSR\* | x3 | 989K | 34.78 / 0.9301 | 30.74 / 0.8493 | 29.32 / 0.8109 | 29.31 / 0.8735 | 34.71 / 0.9511 |
| PromptSR | x4 | 779K | 32.61 / 0.8999 | 28.94 / 0.7892 | 27.77 / 0.7435 | 27.02 / 0.8116 | 31.50 / 0.9198 |
| PromptSR\* | x4 | 998K | 32.65 / 0.9001 | 28.95 / 0.7895 | 27.79 / 0.7441 | 27.07 / 0.8134 | 31.57 / 0.9205 |

<p align="center"><img width="800" src="figures/visual_urban100.png"></p>
<p align="center"><img width="800" src="figures/visual_manga109.png"></p>

LAM analysis, showing that PromptSR activates a noticeably wider range of pixels than the compared
methods:

<p align="center"><img width="800" src="figures/lam.png"></p>

## Citation

```bibtex
@article{liu2026promptsr,
  title   = {PromptSR: Cascade Prompting for Lightweight Image Super-Resolution},
  author  = {Liu, Wenyang and Cai, Chen and Gao, Jianjun and Wu, Kejun and Wang, Yi and Yap, Kim-Hui and Chau, Lap-Pui},
  journal = {IEEE Transactions on Multimedia},
  volume  = {28},
  pages   = {2564--2577},
  year    = {2026},
  doi     = {10.1109/TMM.2026.3651035}
}
```

## Acknowledgements

This code is built on [BasicSR](https://github.com/XPixelGroup/BasicSR) and
[ATD](https://github.com/LabShuHangGU/Adaptive-Token-Dictionary). Thanks to the authors for
sharing their work.
