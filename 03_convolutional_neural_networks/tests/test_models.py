import torch

from cnn_chapter.models import LeNet, SmallCNN


def test_lenet_output_shape():
    model = LeNet(num_classes=10)
    output = model(torch.randn(4, 3, 32, 32))
    assert output.shape == (4, 10)


def test_small_cnn_output_shape():
    model = SmallCNN(num_classes=10)
    output = model(torch.randn(4, 3, 32, 32))
    assert output.shape == (4, 10)
