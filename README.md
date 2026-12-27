# Diabetic Retinopathy Screening

Deep-learning grading of diabetic retinopathy (DR) severity from retinal
fundus images: a 5-class ICDR grade (0 = no DR … 4 = proliferative) plus a
binary referable-DR output (grade ≥ 2), with quadratic weighted kappa (QWK)
as the headline metric.

> **Status of v2 (read this first).** This repository is mid-rebuild, and
> this README only claims what the committed code supports:
>
> - **v2 code is complete and runnable** (`src/`, `config.yaml`): Keras 3
>   EfficientNetB3 and ResNet50 backbones with dual heads, seeded stratified
>   splits with duplicate removal, class weights, Grad-CAM, and an
>   evaluation script that reports QWK / accuracy / per-class recall /
>   referable-DR sensitivity, specificity and AUC. The data pipeline and
>   metrics are covered by tests (`tests/`, 4 passing) run against the real
>   APTOS label file.
> - **v2 training has not been run yet** — it needs the dataset (a personal
>   Kaggle rules-acceptance step, see `data/README.md`) and a GPU. No v2
>   accuracy or QWK number is published here, because none has been
>   produced. Published context for the target: strong single models on
>   APTOS report local CV QWK ≈ 0.90–0.92; the competition winner reached
>   0.9361 with an 8-model ensemble and external data.
> - **The v1 numbers previously shown here (82.7% accuracy, 86.6% ROC-AUC,
>   "EfficientNetB3 + ResNet50 ensemble") came from an experiment whose code
>   was never committed.** The notebook that *was* in this repo
>   (`notebooks/v1_original.ipynb`) builds a small from-scratch CNN with
>   since-removed TensorFlow APIs — it does not contain either backbone and
>   cannot reproduce those numbers. They are therefore no longer presented
>   as results of this repository. v2 exists to make the described
>   architecture real and measurable.

## Dataset

Primary: **APTOS 2019 Blindness Detection** (Kaggle) — 3,662 labelled
training images, grades 0–4 (0: 1,805 · 1: 370 · 2: 999 · 3: 193 · 4: 295).
Access steps, licence terms and the fallback dataset (DDR) are documented
in [`data/README.md`](data/README.md). No dataset images are committed to
this repo; `data/labels_example.csv` is the APTOS label file (ids + grades
only), used by the tests.

## Method (v2)

1. **Splits** — duplicates removed first (APTOS contains duplicate images,
   some with conflicting grades), then a seeded (42) stratified
   70/15/15 train/val/test split. Splits are saved to `outputs/`.
2. **Models** — EfficientNetB3 and ResNet50 (ImageNet weights), two-phase
   training (frozen backbone, then fine-tune the top block), dual heads:
   5-class softmax + referable-DR sigmoid. Config in `config.yaml`
   (384 px inputs).
3. **Ensemble** — `src/evaluate.py` averages both models' grade
   probabilities when both are supplied.
4. **Metrics** — QWK (headline), accuracy, per-class recall, confusion
   matrix, and referable-DR AUC / sensitivity / specificity.
5. **Explainability** — Grad-CAM (`src/gradcam.py`). README figures will
   use IDRiD images (CC BY 4.0), never APTOS images, which the competition
   rules do not allow redistributing.

## Run it

```bash
pip install -r requirements.txt
# download the data first — see data/README.md
python src/train.py --config config.yaml --backbone efficientnetb3
python src/train.py --config config.yaml --backbone resnet50
python src/evaluate.py --config config.yaml \
    --models outputs/efficientnetb3.keras outputs/resnet50.keras
pytest tests/
```

A single consumer GPU or a free Colab T4 is enough for this dataset size.

## Layout

```
config.yaml        dataset paths/labels, split seed, model + training settings
src/dataset.py     labels, duplicate removal, seeded stratified splits, class weights
src/model.py       Keras 3 backbone builders + fine-tune helper
src/train.py       tf.data pipeline + two-phase training
src/evaluate.py    ensemble averaging + results.json
src/metrics.py     QWK, per-class recall, referable-DR metrics
src/gradcam.py     Grad-CAM heatmaps
data/README.md     dataset access steps and licence notes
tests/             split/metric tests (run on the real label file)
notebooks/         v1_original.ipynb — the original notebook, kept for reference
```

## Limitations

Screening aid research, not a diagnostic tool. APTOS labels are
single-source clinical grades with known label noise; the competition test
labels were never released, so all v2 numbers will be local hold-out/CV
numbers and will be labelled as such. External validation on Messidor-2
(adjudicated grades, never trained on) is the planned next step after the
first training run.

## Licence

MIT — see `LICENSE`. Dataset licences are separate and are described in
`data/README.md`.
