# Results on held-out disaster events

Every number below is copied by script from a report file. Test events were never used for training, model selection or threshold tuning.

| Model | Test events | Metric | Score | Report |
| --- | --- | --- | --- | --- |
| Building segmentation (ResNet34 U-Net) | hurricane-michael, santa-rosa-wildfire | iou | 0.680 | `model_artifacts/building_seg/20261222-130416-resnet34-unet-lr1e-4/building_report_test.json` |
| Building segmentation (ResNet34 U-Net) | hurricane-michael, santa-rosa-wildfire | f1 | 0.810 | `model_artifacts/building_seg/20261222-130416-resnet34-unet-lr1e-4/building_report_test.json` |
| Damage classification (Siamese CNN) | hurricane-michael, santa-rosa-wildfire | macro_f1 | 0.451 | `model_artifacts/damage_cls/20261224-130738-siamese-effb2-focal-balanced-lr1e-4/damage_report_test.json` |
| Damage classification (Siamese CNN) | hurricane-michael, santa-rosa-wildfire | harmonic_mean_f1 | 0.093 | `model_artifacts/damage_cls/20261224-130738-siamese-effb2-focal-balanced-lr1e-4/damage_report_test.json` |
| Damage classification (Siamese CNN) | hurricane-michael, santa-rosa-wildfire | accuracy | 0.675 | `model_artifacts/damage_cls/20261224-130738-siamese-effb2-focal-balanced-lr1e-4/damage_report_test.json` |
| Damage classification (Siamese CNN) | hurricane-michael, santa-rosa-wildfire | F1 no-damage | 0.791 | `model_artifacts/damage_cls/20261224-130738-siamese-effb2-focal-balanced-lr1e-4/damage_report_test.json` |
| Damage classification (Siamese CNN) | hurricane-michael, santa-rosa-wildfire | F1 minor-damage | 0.241 | `model_artifacts/damage_cls/20261224-130738-siamese-effb2-focal-balanced-lr1e-4/damage_report_test.json` |
| Damage classification (Siamese CNN) | hurricane-michael, santa-rosa-wildfire | F1 major-damage | 0.028 | `model_artifacts/damage_cls/20261224-130738-siamese-effb2-focal-balanced-lr1e-4/damage_report_test.json` |
| Damage classification (Siamese CNN) | hurricane-michael, santa-rosa-wildfire | F1 destroyed | 0.745 | `model_artifacts/damage_cls/20261224-130738-siamese-effb2-focal-balanced-lr1e-4/damage_report_test.json` |
| Flood segmentation (ResNet34 U-Net, Sentinel-1) | Bolivia, Sri-Lanka | iou | 0.648 | `model_artifacts/flood_seg/20261222-125557-resnet34-unet-s1-pretrained-lr1e-3/flood_report_test.json` |
| Flood segmentation (ResNet34 U-Net, Sentinel-1) | Bolivia, Sri-Lanka | f1 | 0.787 | `model_artifacts/flood_seg/20261222-125557-resnet34-unet-s1-pretrained-lr1e-3/flood_report_test.json` |
| Flood segmentation (ResNet34 U-Net, Sentinel-1) | Bolivia, Sri-Lanka | fpr | 0.019 | `model_artifacts/flood_seg/20261222-125557-resnet34-unet-s1-pretrained-lr1e-3/flood_report_test.json` |
| Impact model (logistic_regression) | hurricane-michael, santa-rosa-wildfire | pr_auc | 0.803 | `model_artifacts/impact/20261230-103551/impact_report.json` |
| Baseline (share predicted severe) | hurricane-michael, santa-rosa-wildfire | pr_auc | 0.772 | `model_artifacts/impact/20261230-103551/impact_report.json` |
| Impact model (logistic_regression) | hurricane-michael, santa-rosa-wildfire | roc_auc | 0.830 | `model_artifacts/impact/20261230-103551/impact_report.json` |
| Baseline (share predicted severe) | hurricane-michael, santa-rosa-wildfire | roc_auc | 0.820 | `model_artifacts/impact/20261230-103551/impact_report.json` |
| Impact model (logistic_regression) | hurricane-michael, santa-rosa-wildfire | f1 | 0.682 | `model_artifacts/impact/20261230-103551/impact_report.json` |
| Baseline (share predicted severe) | hurricane-michael, santa-rosa-wildfire | f1 | 0.690 | `model_artifacts/impact/20261230-103551/impact_report.json` |
