# utils/trainer.py
from typing import Optional
import torch
from torch import nn
from torch.utils.data import DataLoader


class ClientTrainer:
    """
    管理单个 client 的本地训练和测试。
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        test_loader: Optional[DataLoader],
        device: torch.device,
        lr: float = 0.01,
        weight_decay: float = 5e-4,
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.device = device

        # 优化器，这里用最经典的 SGD
        self.optimizer = torch.optim.SGD(
            self.model.parameters(),
            lr=lr,
            momentum=0.9,
            weight_decay=weight_decay,
        )
        self.criterion = nn.CrossEntropyLoss()

    def local_train(self, num_epochs: int = 1):
        self.model.train()

        for epoch in range(num_epochs):
            total_loss = 0.0
            total_samples = 0

            for batch in self.train_loader:
                # 支持 Dataset 返回 (img, label) 或 (img, label, domain, path) 等
                images = batch[0]
                labels = batch[1]

                images = images.to(self.device)
                labels = labels.to(self.device)

                self.optimizer.zero_grad()
                logits = self.model(images)
                loss = self.criterion(logits, labels)
                loss.backward()
                self.optimizer.step()

                batch_size = labels.size(0)
                total_loss += loss.item() * batch_size
                total_samples += batch_size

            avg_loss = total_loss / total_samples
            print(f"[ClientTrain] Epoch {epoch+1}/{num_epochs}, Loss: {avg_loss:.4f}")

    @torch.no_grad()
    def evaluate(self):
        if self.test_loader is None:
            print("[Eval] No test_loader provided, skip evaluation.")
            return None

        self.model.eval()
        correct = 0
        total = 0

        for batch in self.test_loader:
            images = batch[0]
            labels = batch[1]

            images = images.to(self.device)
            labels = labels.to(self.device)

            logits = self.model(images)
            preds = logits.argmax(dim=1)

            correct += (preds == labels).sum().item()
            total += labels.size(0)

        acc = correct / total
        print(f"[Eval] Accuracy: {acc:.4f}")
        return acc

