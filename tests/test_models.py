import torch

from ml.classification.damage.siamese import SiameseDamageClassifier
from ml.segmentation.models import ResNetUNet


def test_unet_output_shape_rgb_and_radar():
    for channels in (3, 2):
        model = ResNetUNet("resnet34", pretrained=False, in_channels=channels)
        assert model(torch.randn(2, channels, 64, 64)).shape == (2, 1, 64, 64)


def test_siamese_output_shape():
    model = SiameseDamageClassifier("resnet18", pretrained=False, num_classes=4)
    assert model(torch.randn(3, 3, 64, 64), torch.randn(3, 3, 64, 64)).shape == (3, 4)
