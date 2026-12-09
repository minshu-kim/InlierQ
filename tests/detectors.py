"""Small detector modules for CPU tests of both model adapters."""

from collections import OrderedDict
from types import SimpleNamespace

from torch import nn
from torch.nn import functional as F


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride, groups):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 1)
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, 3, padding=1, stride=stride, groups=groups
        )
        self.conv3 = nn.Conv2d(out_channels, out_channels, 1)
        self.downsample = nn.Sequential(nn.Conv2d(in_channels, out_channels, 1, stride=stride))

    def forward(self, x):
        return self.conv3(self.conv2(self.conv1(x))) + self.downsample(x)


class RetinaPredictions(nn.Module):
    def __init__(self):
        super().__init__()
        self.retina_cls = nn.Conv2d(4, 80, 1)
        self.retina_reg = nn.Conv2d(4, 4, 1)

    def forward(self, features):
        return [self.retina_cls(features[0])], [self.retina_reg(features[0])]


class RoIPredictions(nn.Module):
    def __init__(self):
        super().__init__()
        self.bbox_head = nn.Module()
        self.bbox_head.fc_cls = nn.Linear(4, 81)
        self.bbox_head.fc_reg = nn.Linear(4, 4)

    def _bbox_forward(self, features, rois):
        x = features[0].mean((2, 3))
        return {"cls_score": self.bbox_head.fc_cls(x), "bbox_pred": self.bbox_head.fc_reg(x)}


class SyntheticDetector(nn.Module):
    def __init__(self, regnet=False):
        super().__init__()
        self.backbone = nn.Sequential(
            OrderedDict(
                [
                    ("conv1", nn.Conv2d(3, 4, 3, stride=2, padding=1)),
                    ("relu", nn.ReLU(inplace=True)),
                    (
                        "layer1",
                        nn.Sequential(ResidualBlock(4, 8, 2 if regnet else 1, 2 if regnet else 1)),
                    ),
                    ("layer2", nn.Sequential(ResidualBlock(8, 8, 2, 2 if regnet else 1))),
                ]
            )
        )
        self.neck = nn.Sequential(
            nn.Conv2d(8, 4, 1),
            nn.Conv2d(4, 4, 3, padding=1, stride=2) if regnet else nn.MaxPool2d(1, stride=2),
        )
        self.test_cfg = SimpleNamespace(rpn={})

        class RPN(nn.Module):
            def forward(self, feat):
                return feat, feat

            def get_bboxes(self, scores, regs, img_metas, cfg):
                return [scores[0].new_zeros(1, 5)]

        self.rpn_head = RPN()
        if regnet:
            self.bbox_head = RetinaPredictions()
        else:
            self.roi_head = RoIPredictions()

    def extract_feat(self, x):
        return (self.neck(self.backbone(x)),)


class Pyramid(nn.Module):
    def __init__(self):
        super().__init__()

        # Match MMDetection FPN's ModuleList and ConvModule parameter paths.
        def conv(*args, **kwargs):
            return nn.Sequential(OrderedDict([("conv", nn.Conv2d(*args, **kwargs))]))

        self.lateral_convs = nn.ModuleList([conv(8, 4, 1), conv(8, 4, 1)])
        self.fpn_convs = nn.ModuleList([conv(4, 4, 3, padding=1), conv(4, 4, 1, stride=2)])

    def forward(self, features):
        fine, coarse = self.lateral_convs[0](features[0]), self.lateral_convs[1](features[1])
        return (
            self.fpn_convs[0](fine + F.interpolate(coarse, size=fine.shape[-2:])),
            coarse,
            self.fpn_convs[1](coarse),
        )


class PyramidDetector(SyntheticDetector):
    def __init__(self, name):
        super().__init__(regnet=(name == "retinanet"))
        self.neck = Pyramid()

    def extract_feat(self, x):
        x = self.backbone.relu(self.backbone.conv1(x))
        fine = self.backbone.layer1(x).relu()
        coarse = self.backbone.layer2(fine).relu()
        return self.neck((fine, coarse))


def objective(teacher, x, *_):
    return sum((i + 1) * level.square().mean() for i, level in enumerate(teacher.extract_feat(x)))
