# methods/fedavg.py
from typing import List
import copy
import torch
from torch import nn

from .base import BaseFusion


class FedAvgFusion(BaseFusion):
    """
    经典 FedAvg：对所有 client 的参数做逐元素平均。

    使用方式：
      fusion = FedAvgFusion(device="cuda")
      global_model = fusion.fuse(client_models)
    """

    def __init__(self, device: torch.device | str = "cpu"):
        super().__init__(device=device)

    def fuse(self, client_models: List[nn.Module]) -> nn.Module:
        """
        输入：
            client_models: List[nn.Module]，若干个结构完全相同的 client 模型

        输出：
            fused_model: 一个新的 nn.Module，参数是所有 client 参数的平均值
        """
        assert len(client_models) > 0, "FedAvgFusion: 至少需要 1 个 client 模型。"

        # 1. 深拷贝第一个 client 作为“结果模型”的骨架
        fused_model = copy.deepcopy(client_models[0]).to(self.device)

        # 2. 取出所有 client 的 state_dict
        state_dicts = [m.state_dict() for m in client_models]

        # 3. 新建一个字典存储融合后的参数
        fused_state = {}

        # 4. 遍历每一个参数 key（假设结构完全一致）
        for key in state_dicts[0].keys():
            # 把不同 client 对应的参数堆叠在一起
            # stacked 形状：[num_clients, ...参数本身的形状...]
            stacked = torch.stack(
                [sd[key].to(self.device) for sd in state_dicts],
                dim=0
            )

            # 沿着第 0 维求平均，得到融合参数
            fused_param = stacked.mean(dim=0)

            # 写入融合字典
            fused_state[key] = fused_param

        # 5. 把融合好的参数 load 回 fused_model
        fused_model.load_state_dict(fused_state)

        return fused_model
