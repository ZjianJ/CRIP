# model/TWOlayerCNN.py
import torch.nn as nn
import torch.nn.functional as F
import torch

# model/TWOlayerCNN.py 里示意

class TwoLayerCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, padding=1)

        # ⭐ 自适应池化，把任意 H,W → 4x4
        self.gap = nn.AdaptiveAvgPool2d((4, 4))

        # 这里仍然可以用 128*4*4=2048
        self.fc = nn.Linear(128 * 4 * 4, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))  # [B,64,H/2,W/2]
        x = self.pool(F.relu(self.conv2(x)))  # [B,128,H/4,W/4]（如果输入大就 H/4,W/4 也大）

        x = self.gap(x)                       # 强制变为 [B,128,4,4]

        x = torch.flatten(x, 1)              # [B, 128*4*4]
        x = self.fc(x)                       # [B, num_classes]
        return x



def get_two_layer_cnn(num_classes: int = 10) -> nn.Module:
    """
    对外暴露一个工厂函数，方便 main / trainer 构建模型。
    """
    return TwoLayerCNN(num_classes=num_classes)
