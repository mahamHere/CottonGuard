# CottonGuard: Cotton Leaf Disease Detection

Lightweight cotton leaf disease classifier (MobileNetV3-Small) with uncertainty-aware predictions and an int8 TFLite export for on-device use.

## Classes (7)
bacterial_blight, curl_virus, healthy, herbicide_damage, leaf_hopper_jassids, leaf_redding, leaf_variegation

## Data (not included, download from Mendeley Data)
- Main: SAR-CLD-2024, 2,127 images used, 320 in the test split: https://data.mendeley.com/datasets/b3jy2p6k8w/1
- Second dataset (cross-dataset check): Cotton Leaf Disease Dataset with Severity Levels, Original subset, 933 images: https://data.mendeley.com/datasets/74jsdxtmx2/3
- Split manifests: `results/splits.csv`, `results/cross_images.csv`

## Results
| Metric | Value |
|---|---|
| Test accuracy | 0.928 |
| Test macro F1 | 0.933 |
| Confident predictions (max prob >= 0.80) | 75.6% of test, accuracy 0.975 |
| Uncertain predictions | accuracy 0.782 |
| Second dataset accuracy / macro F1 | 0.377 / 0.156 |
| TFLite int8 | 1.25 MB, 78.7 ms/image (Colab CPU), test accuracy 0.759 |

Full numbers: `results/metrics.json`. Figures: `results/figures/`.

## How to run
1. Open the notebook in Google Colab and select a GPU runtime.
2. Download the two datasets above and place them as described in the notebook.
3. Run the cells in order: data preparation, training, evaluation (writes `results/metrics.json` and the figures).
4. Trained models are saved in `results/artifacts/` (`.keras`, float32 and int8 `.tflite`, head `.npz`).

## Limitations
- Accuracy drops sharply on a different cotton dataset (0.377), a domain-shift gap.
- Latency was measured on Colab CPU, not on a phone.
- The int8 model scores lower than the Keras model on the test set.

## Use of AI tools
AI tools (Claude) were used to help write code and draft parts of the report and this README. All experiments were run by the author and the reported numbers come from the author's runs.
