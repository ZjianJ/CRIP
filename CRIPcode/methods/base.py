# methods/base.py
from abc import ABC, abstractmethod
from typing import List
import torch
from torch import nn

class BaseFusion(ABC):
    """
    所有“模型融合方法”的抽象基类。

    约定：
      - 输入是一组 client 模型（结构相同）
      - 输出是一个新的、融合后的模型
    """

    def __init__(self, device: torch.device | str = "cpu"):
        if isinstance(device, str):
            device = torch.device(device)
        self.device = device

    @abstractmethod
    def fuse(self, client_models: List[nn.Module]) -> nn.Module:
        """
        子类必须实现的接口：
        给定若干个 client 模型，返回一个融合后的新模型。
        """
        raise NotImplementedError
