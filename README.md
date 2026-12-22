Disaster damage and flood intelligence (ML)
Four models trained and evaluated on disaster events they never saw:

Model	Data	Task
ResNet34 U-Net	xBD pre-disaster images	Building footprint segmentation
Siamese EfficientNet-B2	xBD pre/post building crops	4-class building damage
ResNet34 U-Net	Sen1Floods11 Sentinel-1 radar	Flood water segmentation
XGBoost vs. RF vs. logistic regression	Damage-model outputs per 250 m cell	High-impact cell (label-derived)
Results: see results/RESULTS.md. Every number there is copied by script from an evaluation report.

Rules
Splits are by whole disaster event (ml/configs/data.yaml, ml/configs/flood_seg.yaml).
Models, thresholds and temperatures are chosen on validation events; test events are scored once.
The impact target is built from xBD ground-truth labels; it is not casualties or emergency need.
Run
pip install -r requirements.txt           # plus torch and torchvision
python -m pytest
python -m ml.datasets.build_manifest --config ml/configs/data.yaml
python -m ml.preprocessing.tiling --config ml/configs/data.yaml
python -m ml.preprocessing.make_crops --config ml/configs/data.yaml
python -m ml.datasets.make_splits --config ml/configs/data.yaml
python -m ml.datasets.sen1floods11 --config ml/configs/flood_seg.yaml
python -m ml.sweep --task building        # also: damage, flood
python -m ml.evaluation.evaluate_building --checkpoint <best.pt> --split test
python -m ml.impact_prediction.crossfit --config ml/configs/damage_cls.yaml --final-checkpoint <best.pt>
python -m ml.impact_prediction.build_dataset --config ml/configs/impact.yaml
python -m ml.impact_prediction.train --config ml/configs/impact.yaml
python -m ml.report_results
Training ran on Google Colab (notebooks/colab_train.ipynb).

Data
xBD (xView2): https://xview2.org, used under its licence terms.
Sen1Floods11: https://github.com/cloudtostreet/Sen1Floods11
