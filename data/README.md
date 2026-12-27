# Data

No images are committed to this repository. The pipeline is config-driven
(`config.yaml`): point it at a labels CSV (id + grade columns) and an images
folder.

## Primary dataset: APTOS 2019 Blindness Detection (Kaggle)

3,662 labelled training images, 5-class ICDR grades 0–4, quadratic weighted
kappa is the official metric. This is the dataset the original version of
this project used.

**Access requires a personal step:** the competition rules are a personal
agreement, so the account holder must accept them before any download works.

1. Log in at kaggle.com.
2. Open https://www.kaggle.com/competitions/aptos2019-blindness-detection
   → **Join Competition / Late Submission** → accept the competition rules.
3. Download (web "Download All", or with your own Kaggle API token):
   ```bash
   kaggle competitions download -c aptos2019-blindness-detection
   unzip aptos2019-blindness-detection.zip -d data/aptos2019
   ```
4. Expected layout: `data/aptos2019/train.csv` (columns `id_code`,
   `diagnosis`) and `data/aptos2019/train_images/*.png`.

**Licence warning:** APTOS is non-commercial / academic use only, with **no
redistribution** to anyone who has not accepted the rules. Do not commit the
images to git (they are gitignored) and do not embed APTOS images in the
README.

Published context for honest reporting: the competition winner scored QWK
0.9361 on the private test set with an 8-model ensemble plus external
EyePACS data. Strong single models report local CV QWK around 0.90–0.92.
The competition test labels were never released, so this project reports
its own seeded stratified hold-out/CV numbers — not a leaderboard score.

## README visuals: IDRiD (CC BY 4.0)

Sample fundus images and Grad-CAM panels in the README come from IDRiD
(Indian Diabetic Retinopathy Image Dataset, IEEE DataPort; Porwal et al.),
which is CC BY 4.0 and also provides lesion masks for 81 images. Download:
https://ieee-dataport.org/open-access/indian-diabetic-retinopathy-image-dataset-idrid

## Fallback: DDR

If Kaggle access is a blocker, DDR (13,673 images, 5 grades + an
"ungradable" class, CC BY-NC-SA 4.0, direct download with no registration)
works with this pipeline by changing `config.yaml` — handle the extra
ungradable class explicitly. https://github.com/nkicsl/DDR-dataset
