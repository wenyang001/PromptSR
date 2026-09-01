Download the training and testing datasets and put them here. We also provide the directory structure.

Training reads pre-cropped sub-images of DIV2K (`DIV2K_train_HR_sub` and
`DIV2K_train_LR_bicubic/X{2,3,4}_sub`). They are generated once from the full images with the
standard BasicSR script:

```bash
python scripts/data_preparation/extract_subimages.py
```

which is available in the [BasicSR](https://github.com/XPixelGroup/BasicSR) repository. To train on
the full images instead, point `dataroot_gt` / `dataroot_lq` in the training option files at
`DIV2K_train_HR` / `DIV2K_train_LR_bicubic/X2` and set `filename_tmpl: '{}x2'`.
```
├── DF2K
│   ├── DF2K_train_HR
│   └── DF2K_train_LR_bicubic
│       ├── X2
│       ├── X3
│       └── X4
├── DIV2K
│   ├── DIV2K_train_HR
│   └── DIV2K_train_LR_bicubic
│       ├── X2
│       ├── X3
│       └── X4
└── TestDataSR
    ├── HR
    │   ├── B100
    │   │   ├── x2
    │   │   ├── x3
    │   │   └── x4
    │   ├── Manga109
    │   │   ├── x2
    │   │   ├── x3
    │   │   └── x4
    │   ├── Set14
    │   │   ├── x2
    │   │   ├── x3
    │   │   └── x4
    │   ├── Set5
    │   │   ├── x2
    │   │   ├── x3
    │   │   └── x4
    │   └── Urban100
    │       ├── x2
    │       ├── x3
    │       └── x4
    └── LR
        └── LRBI
            ├── B100
            │   ├── x2
            │   ├── x3
            │   └── x4
            ├── Manga109
            │   ├── x2
            │   ├── x3
            │   └── x4
            ├── Set14
            │   ├── x2
            │   ├── x3
            │   └── x4
            ├── Set5
            │   ├── x2
            │   ├── x3
            │   └── x4
            └── Urban100
                ├── x2
                ├── x3
                └── x4
```
