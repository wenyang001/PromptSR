# Pretrained models

The six models reported in the paper. They ship with the repository, so
`python basicsr/test.py -opt options/test/<name>.yml` works right after cloning.

| File | Model | Scale | #Params | Set5 (PSNR / SSIM) |
| :--- | :--- | :---: | ---: | :--- |
| `PromptSR_SRx2_latest.pth` | PromptSR (N = 3 CPBs) | x2 | 764K | 38.30 / 0.9617 |
| `PromptSR_SRx3_latest.pth` | PromptSR (N = 3 CPBs) | x3 | 770K | 34.73 / 0.9300 |
| `PromptSR_SRx4_latest.pth` | PromptSR (N = 3 CPBs) | x4 | 779K | 32.61 / 0.8999 |
| `PromptSR_star_SRx2_latest.pth` | PromptSR* (N = 4 CPBs) | x2 | 982K | 38.30 / 0.9617 |
| `PromptSR_star_SRx3_latest.pth` | PromptSR* (N = 4 CPBs) | x3 | 989K | 34.78 / 0.9301 |
| `PromptSR_star_SRx4_latest.pth` | PromptSR* (N = 4 CPBs) | x4 | 998K | 32.65 / 0.9001 |

The checkpoints store the EMA weights under the `params_ema` key, which is what the test option
files read (`path: param_key_g: params_ema`).
