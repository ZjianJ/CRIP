# model/resnet18.py
import torch
import torch.nn as nn
import torch.nn.functional as F


class BasicBlock(nn.Module):
    """ResNet18/34 使用的基础残差块"""
    expansion = 1

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()

        self.conv1 = nn.Conv2d(
            in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_channels)

        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)

        # 如果尺寸/通道数不匹配，用 1x1 下采样对齐 shortcut
        self.downsample = None
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = F.relu(out, inplace=True)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            identity = self.downsample(identity)

        out = out + identity
        out = F.relu(out, inplace=True)
        return out


class ResNet18(nn.Module):
    def __init__(self, num_classes: int = 10, in_channels: int = 3):
        super().__init__()

        # stem: 7x7 conv + maxpool（标准 ResNet18）
        self.conv1 = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # ResNet18 的 4 个 stage，每个 stage 有 2 个 BasicBlock
        self.layer1 = self._make_layer(64,  64, blocks=2, stride=1)
        self.layer2 = self._make_layer(64, 128, blocks=2, stride=2)
        self.layer3 = self._make_layer(128, 256, blocks=2, stride=2)
        self.layer4 = self._make_layer(256, 512, blocks=2, stride=2)

        # 自适应池化：把任意 H,W → 1x1（ResNet 标准做法）
        self.gap = nn.AdaptiveAvgPool2d((1, 1))

        self.fc = nn.Linear(512 * BasicBlock.expansion, num_classes)

        # 可选：初始化（更稳一点）
        self._init_weights()

    def _make_layer(self, in_channels: int, out_channels: int, blocks: int, stride: int):
        layers = []
        layers.append(BasicBlock(in_channels, out_channels, stride=stride))
        for _ in range(1, blocks):
            layers.append(BasicBlock(out_channels, out_channels, stride=1))
        return nn.Sequential(*layers)

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # stem
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        # stages
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        # head
        x = self.gap(x)                 # [B, 512, 1, 1]
        x = torch.flatten(x, 1)         # [B, 512]
        x = self.fc(x)                  # [B, num_classes]
        return x


def get_resnet18(
    num_classes: int = 10,
    in_channels: int = 3,
    pretrained: bool = False,
    strict: bool = False,   # 建议 False：允许跳过 fc
) -> nn.Module:
    """
    自定义 ResNet18 工厂函数，支持加载 torchvision 的 ImageNet 预训练权重。
    - pretrained=True: 尝试从 torchvision 加载 resnet18 权重
    - strict=False: 自动忽略不匹配的层（通常是 fc）
    """
    model = ResNet18(num_classes=num_classes, in_channels=in_channels)

    if not pretrained:
        return model

    # ---- load torchvision pretrained weights ----
    try:
        from torchvision.models import resnet18, ResNet18_Weights
        tv_model = resnet18(weights=ResNet18_Weights.DEFAULT)
        tv_state = tv_model.state_dict()
    except Exception:
        # 兼容旧版本 torchvision
        from torchvision.models import resnet18
        tv_model = resnet18(pretrained=True)
        tv_state = tv_model.state_dict()

    state = model.state_dict()

    # 1) 如果类别数不同，跳过 fc
    # torchvision: fc.weight [1000,512], fc.bias [1000]
    # yours:       fc.weight [num_classes,512]
    for k in ["fc.weight", "fc.bias"]:
        if k in tv_state and k in state and tv_state[k].shape != state[k].shape:
            tv_state.pop(k)

    # 2) 如果 in_channels != 3，可选处理 conv1（最简单：复制/截断）
    # torchvision conv1.weight: [64,3,7,7]
    if in_channels != 3 and "conv1.weight" in tv_state and "conv1.weight" in state:
        w = tv_state["conv1.weight"]  # [64,3,7,7]
        if in_channels == 1:
            # 灰度：用 RGB 平均
            tv_state["conv1.weight"] = w.mean(dim=1, keepdim=True)
        else:
            # >3 通道：先拷贝前三通道，其余通道用前三通道均值填充
            new_w = torch.zeros((w.shape[0], in_channels, w.shape[2], w.shape[3]), dtype=w.dtype)
            new_w[:, :3] = w
            if in_channels > 3:
                new_w[:, 3:] = w.mean(dim=1, keepdim=True)
            tv_state["conv1.weight"] = new_w

    missing, unexpected = model.load_state_dict(tv_state, strict=strict)
    
    # print("[Pretrain] missing keys:", missing)
    # print("[Pretrain] unexpected keys:", unexpected)

    return model
