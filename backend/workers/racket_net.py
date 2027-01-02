"""Networks that find the racket in an image and five points of it, in plain PyTorch.

Same architecture as the racket models of RacketVision, RTMDet-m and RTMPose-m, written again so
as not to need the whole OpenMMLab: https://github.com/OrcustD/RacketVision (MIT). The names of
the parts are those of the original weights.

    python racket_net.py <original weights> <clean weights>

keeps only the numbers of the published files, without running anything they may contain.
"""

import collections
import pickle
import sys
import types
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from _device import torch_device
from torch import nn

POINTS = ("top", "bottom", "handle", "left", "right")
TABLE_TENNIS = 1  # the detector also knows the rackets of badminton and tennis
MEAN, STD = (123.675, 116.28, 103.53), (58.395, 57.12, 57.375)  # RGB
SMALL, CLOSE = 640, 256  # sides of the input of each network
STRIDES = (8, 16, 32)


class Conv(nn.Module):
    def __init__(self, inside, out, size=1, stride=1, groups=1):
        super().__init__()
        self.conv = nn.Conv2d(inside, out, size, stride, size // 2, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(out)

    def forward(self, x):
        return F.silu(self.bn(self.conv(x)))


class Separable(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.depthwise_conv = Conv(width, width, 5, groups=width)
        self.pointwise_conv = Conv(width, width)

    def forward(self, x):
        return self.pointwise_conv(self.depthwise_conv(x))


class Block(nn.Module):
    def __init__(self, width, add):
        super().__init__()
        self.conv1, self.conv2, self.add = Conv(width, width, 3), Separable(width), add

    def forward(self, x):
        out = self.conv2(self.conv1(x))
        return out + x if self.add else out


class Attention(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.fc = nn.Conv2d(width, width, 1)

    def forward(self, x):
        return x * F.hardsigmoid(self.fc(x.mean((2, 3), keepdim=True)))


class Split(nn.Module):
    def __init__(self, inside, out, blocks, add, attention):
        super().__init__()
        half = out // 2
        self.main_conv, self.short_conv = Conv(inside, half), Conv(inside, half)
        self.final_conv = Conv(2 * half, out)
        self.blocks = nn.Sequential(*[Block(half, add) for _ in range(blocks)])
        self.attention = Attention(2 * half) if attention else nn.Identity()

    def forward(self, x):
        both = torch.cat([self.blocks(self.main_conv(x)), self.short_conv(x)], 1)
        return self.final_conv(self.attention(both))


class Pyramid(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.conv1, self.conv2 = Conv(width, width // 2), Conv(width * 2, width)

    def forward(self, x):
        x = self.conv1(x)
        return self.conv2(torch.cat([x, *(F.max_pool2d(x, k, 1, k // 2) for k in (5, 9, 13))], 1))


class Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(Conv(3, 24, 3, 2), Conv(24, 24, 3), Conv(24, 48, 3))
        for i, (inside, out, blocks) in enumerate(
            [(48, 96, 2), (96, 192, 4), (192, 384, 4), (384, 768, 2)], 1
        ):
            last = i == 4
            parts = [Conv(inside, out, 3, 2), *([Pyramid(out)] if last else [])]
            self.add_module(
                f"stage{i}", nn.Sequential(*parts, Split(out, out, blocks, not last, True))
            )

    def forward(self, x):
        second = self.stage2(self.stage1(self.stem(x)))
        third = self.stage3(second)
        return second, third, self.stage4(third)


class Neck(nn.Module):
    def __init__(self):
        super().__init__()
        self.reduce_layers = nn.ModuleList([Conv(768, 384), Conv(384, 192)])
        self.top_down_blocks = nn.ModuleList(
            [Split(768, 384, 2, False, False), Split(384, 192, 2, False, False)]
        )
        self.downsamples = nn.ModuleList([Conv(192, 192, 3, 2), Conv(384, 384, 3, 2)])
        self.bottom_up_blocks = nn.ModuleList(
            [Split(384, 384, 2, False, False), Split(768, 768, 2, False, False)]
        )
        self.out_convs = nn.ModuleList([Conv(w, 192, 3) for w in (192, 384, 768)])

    def forward(self, levels):
        low, middle, high = levels
        high = self.reduce_layers[0](high)
        middle = self.top_down_blocks[0](
            torch.cat([F.interpolate(high, scale_factor=2), middle], 1)
        )
        middle = self.reduce_layers[1](middle)
        low = self.top_down_blocks[1](torch.cat([F.interpolate(middle, scale_factor=2), low], 1))
        middle = self.bottom_up_blocks[0](torch.cat([self.downsamples[0](low), middle], 1))
        high = self.bottom_up_blocks[1](torch.cat([self.downsamples[1](middle), high], 1))
        return [conv(x) for conv, x in zip(self.out_convs, (low, middle, high), strict=True)]


class BoxHead(nn.Module):
    def __init__(self):
        super().__init__()

        def twice():
            return nn.ModuleList(
                [nn.ModuleList([Conv(192, 192, 3) for _ in range(2)]) for _ in STRIDES]
            )

        self.cls_convs, self.reg_convs = twice(), twice()
        self.rtm_cls = nn.ModuleList([nn.Conv2d(192, 3, 1) for _ in STRIDES])
        self.rtm_reg = nn.ModuleList([nn.Conv2d(192, 4, 1) for _ in STRIDES])

    def forward(self, levels):
        scores, boxes = [], []
        for i, (x, stride) in enumerate(zip(levels, STRIDES, strict=True)):
            a, b = x, x
            for f, g in zip(self.cls_convs[i], self.reg_convs[i], strict=True):
                a, b = f(a), g(b)
            score, reach = self.rtm_cls[i](a).sigmoid(), self.rtm_reg[i](b).exp() * stride
            rows, columns = torch.meshgrid(
                *(torch.arange(n, device=x.device) * stride for n in x.shape[2:]), indexing="ij"
            )
            left, up, right, down = reach.unbind(1)
            box = torch.stack([columns - left, rows - up, columns + right, rows + down], -1)
            scores.append(score[:, TABLE_TENNIS].flatten(1))
            boxes.append(box.flatten(1, 2))
        return torch.cat(scores, 1), torch.cat(boxes, 1)


class Detector(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone, self.neck, self.bbox_head = Backbone(), Neck(), BoxHead()

    def forward(self, x):
        return self.bbox_head(self.neck(self.backbone(x)))


class ScaleNorm(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.scale, self.g = width**-0.5, nn.Parameter(torch.ones(1))

    def forward(self, x):
        return x / (x.norm(dim=-1, keepdim=True) * self.scale).clamp(min=1e-5) * self.g


class Scale(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(width))


class Gate(nn.Module):
    """Attention between the points of the racket."""

    def __init__(self, width=256, inner=128):
        super().__init__()
        self.sizes = (2 * width, 2 * width, inner)
        self.uv = nn.Linear(width, sum(self.sizes), bias=False)
        self.o = nn.Linear(2 * width, width, bias=False)
        self.gamma = nn.Parameter(torch.ones(2, inner))
        self.beta = nn.Parameter(torch.zeros(2, inner))
        self.ln, self.res_scale = ScaleNorm(width), Scale(width)

    def forward(self, x):
        u, v, base = F.silu(self.uv(self.ln(x))).split(self.sizes, 2)
        q, k = (base[:, :, None] * self.gamma + self.beta).unbind(2)
        kernel = F.relu(q @ k.transpose(1, 2) / self.sizes[2] ** 0.5) ** 2
        return x * self.res_scale.scale + self.o(u * (kernel @ v))


class PointHead(nn.Module):
    def __init__(self):
        super().__init__()
        cells = (CLOSE // 32) ** 2
        self.final_layer = nn.Conv2d(768, len(POINTS), 7, padding=3)
        self.mlp = nn.Sequential(ScaleNorm(cells), nn.Linear(cells, 256, bias=False))
        self.gau = Gate()
        self.cls_x = nn.Linear(256, 2 * CLOSE, bias=False)
        self.cls_y = nn.Linear(256, 2 * CLOSE, bias=False)

    def forward(self, x):
        x = self.gau(self.mlp(self.final_layer(x).flatten(2)))
        (a, column), (b, row) = self.cls_x(x).max(-1), self.cls_y(x).max(-1)
        return torch.stack([column, row], -1) / 2, torch.minimum(a, b)


class Pose(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone, self.head = Backbone(), PointHead()

    def forward(self, x):
        return self.head(self.backbone(x)[-1])


class Nothing:
    """Stands for whatever is not a number."""

    def __init__(self, *_, **__):
        pass

    def __setstate__(self, _):
        pass

    def __call__(self, *_, **__):
        return Nothing()


class OnlyNumbers(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) == ("collections", "OrderedDict"):
            return collections.OrderedDict
        if module == "torch._utils" and name in ("_rebuild_tensor_v2", "_rebuild_parameter"):
            return getattr(torch._utils, name)
        if module == "torch" and name.endswith("Storage"):
            return super().find_class(module, name)
        return Nothing


def clean(source, dest):
    reader = types.SimpleNamespace(Unpickler=OnlyNumbers, load=None, __name__="only_numbers")
    kept = torch.load(source, map_location="cpu", weights_only=False, pickle_module=reader)
    torch.save(collections.OrderedDict(kept["state_dict"]), dest)


def load(kind, file, device):
    net = kind()
    net.load_state_dict(torch.load(file, map_location="cpu", weights_only=True))
    return net.eval().to(device)


def _overlap(box, boxes):
    low, high = torch.maximum(box[:2], boxes[:, :2]), torch.minimum(box[2:], boxes[:, 2:])
    shared = (high - low).clamp(min=0).prod(1)
    area = lambda b: (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])  # noqa: E731
    return shared / (area(box) + area(boxes) - shared)


class Rackets:
    """Finds rackets in square BGR images."""

    def __init__(self, home, device=None):
        device = torch_device() if device is None else device
        self.detector = load(Detector, home / "detector.pt", device)
        self.pose = load(Pose, home / "points.pt", device)
        self.device = device

    def _tensor(self, images, swapped):
        """``swapped``: the detector learnt with the colours in the wrong order."""
        x = torch.from_numpy(np.stack(images)).to(self.device).permute(0, 3, 1, 2).float()
        if swapped:
            mean, std = MEAN[::-1], STD[::-1]
        else:
            x, mean, std = x.flip(1), MEAN, STD
        return (x - x.new_tensor(mean)[:, None, None]) / x.new_tensor(std)[:, None, None]

    @torch.inference_mode()
    def __call__(self, images, sure=0.2, most=4):
        """For each image, up to ``most`` tuples (score, five points, score of each point)."""
        small = [cv2.resize(i, (SMALL, SMALL), interpolation=cv2.INTER_LINEAR) for i in images]
        scores, boxes = self.detector(self._tensor(small, swapped=True))
        found, crops = [], []
        for n, (score, box) in enumerate(zip(scores, boxes, strict=True)):
            good = (score > sure) & ((box[:, 2:] - box[:, :2]).prod(1) < 0.3 * SMALL**2)
            score, order = score[good].sort(descending=True)
            box, taken = box[good][order], []
            for i in range(len(score)):
                if len(taken) == most:
                    break
                if not taken or _overlap(box[i], box[taken]).max() < 0.6:
                    taken.append(i)
            for i in taken:
                zoom = images[n].shape[0] / SMALL
                a, b = box[i, :2].cpu().numpy() * zoom, box[i, 2:].cpu().numpy() * zoom
                side = max(1.25 * float((b - a).max()), 1.0)
                corner = (a + b) / 2 - side / 2
                shrink = CLOSE / side
                move = np.array(
                    [[shrink, 0, -corner[0] * shrink], [0, shrink, -corner[1] * shrink]]
                )
                crops.append(cv2.warpAffine(images[n], move, (CLOSE, CLOSE)))
                found.append((n, float(score[i]), corner, side))
        result = [[] for _ in images]
        if crops:
            spots, sureness = self.pose(self._tensor(crops, swapped=False))
            spots, sureness = spots.cpu().numpy(), sureness.cpu().numpy()
            for (n, score, corner, side), p, s in zip(found, spots, sureness, strict=True):
                result[n].append((score, p / CLOSE * side + corner, s))
        return result


if __name__ == "__main__":
    clean(Path(sys.argv[1]), Path(sys.argv[2]))
