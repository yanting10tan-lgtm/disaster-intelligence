# Disaster damage and flood intelligence (ML)

Four models that find buildings, grade their damage, map flood water and flag high-impact areas from satellite data. All were tested on disaster events they never saw in training.

| Model | Data | Task | Test score |
| --- | --- | --- | --- |
| ResNet34 U-Net | xBD pre-disaster images | Building outlines | IoU 0.680 |
| Siamese EfficientNet-B2 | xBD before/after building crops | 4-level building damage | macro-F1 0.451 |
| ResNet34 U-Net | Sen1Floods11 Sentinel-1 radar | Flood water | IoU 0.648 |
| Logistic regression (chosen over random forest and XGBoost) | Damage model outputs per 250 m cell | High-impact cells | PR-AUC 0.803 (baseline 0.772) |

All scores, copied by script from the evaluation reports: [results/RESULTS.md](results/RESULTS.md).

## Limitations
- The damage model is good at destroyed buildings (F1 0.745) but weak on minor (0.241) and major damage (0.028).
- The impact model is about level with a simple baseline: F1 is 0.682 against 0.690.
- The impact target is built from xBD labels. It does not measure casualties or emergency need.

## Rules
- Splits are by whole disaster event (`ml/configs/data.yaml`, `ml/configs/flood_seg.yaml`).
- Models, thresholds and temperatures are chosen without the test events, which are scored once.

## Run

    pip install -r requirements.txt           # plus torch and torchvision
    python -m pytest
    python -m ml.datasets.build_manifest --config ml/configs/data.yaml
    python -m ml.preprocessing.tiling --config ml/configs/data.yaml
    python -m ml.preprocessing.make_crops --config ml/configs/data.yaml
    python -m ml.datasets.make_splits --config ml/configs/data.yaml
    python -m ml.datasets.sen1floods11 --config ml/configs/flood_seg.yaml
    python -m ml.sweep --task building        # also: damage, flood
    python -m ml.evaluation.evaluate_building --checkpoint <best.pt> --split test   # also: evaluate_damage, evaluate_flood
    python -m ml.impact_prediction.crossfit --config ml/configs/damage_cls.yaml --final-checkpoint <best.pt>
    python -m ml.impact_prediction.build_dataset --config ml/configs/impact.yaml
    python -m ml.impact_prediction.train --config ml/configs/impact.yaml
    python -m ml.report_results

Training ran on Google Colab.

## Data
- xBD (xView2): https://xview2.org, used under its licence terms.
- Sen1Floods11: https://github.com/cloudtostreet/Sen1Floods11
