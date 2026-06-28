"""
LeNet-5 卷积神经网络 (PyTorch 实现)

适用于 MNIST 28×28 灰度图像分类。
优化功能:
  - 每个 epoch 打印 loss（不额外做验证，只在最后评估以节省时间）
  - 学习率调度 (StepLR)
  - CPU 多线程加速
  - 训练结束后保存模型 checkpoint
"""

import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class LeNet5(nn.Module):
    """
    LeNet-5 架构（适配 28×28 输入）

    结构:
        Conv1(1→6, k=5, p=2) + ReLU → AvgPool(2)
        → Conv2(6→16, k=5) + ReLU → AvgPool(2)
        → Conv3(16→120, k=5) + ReLU
        → FC(120→84) + ReLU → FC(84→10)
    """

    def __init__(self, num_classes=10):
        super(LeNet5, self).__init__()
        # 第一层卷积: 1×28×28 -> 6×28×28 (padding=2 保持尺寸)
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=6, kernel_size=5, padding=2)
        # 第二层卷积: 6×14×14 -> 16×10×10
        self.conv2 = nn.Conv2d(in_channels=6, out_channels=16, kernel_size=5)
        # 第三层卷积: 16×5×5 -> 120×1×1
        self.conv3 = nn.Conv2d(in_channels=16, out_channels=120, kernel_size=5)

        # 全连接层
        self.fc1 = nn.Linear(in_features=120, out_features=84)
        self.fc2 = nn.Linear(in_features=84, out_features=num_classes)

    def forward(self, x):
        # 输入 x: (batch, 1, 28, 28)
        x = F.relu(self.conv1(x))           # (batch, 6, 28, 28)
        x = F.avg_pool2d(x, kernel_size=2)  # (batch, 6, 14, 14)
        x = F.relu(self.conv2(x))           # (batch, 16, 10, 10)
        x = F.avg_pool2d(x, kernel_size=2)  # (batch, 16, 5, 5)
        x = F.relu(self.conv3(x))           # (batch, 120, 1, 1)
        x = x.view(x.size(0), -1)           # (batch, 120)
        x = F.relu(self.fc1(x))             # (batch, 84)
        x = self.fc2(x)                     # (batch, 10)
        return x


class LeNet5Classifier:
    """
    LeNet-5 分类器封装，提供与原有 RandomForestClassifierModel 一致的接口
    """

    def __init__(self, num_classes=10, learning_rate=1e-3, batch_size=64,
                 num_epochs=20, device=None):
        self.num_classes = num_classes
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.num_epochs = num_epochs
        self.device = device if device else (
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.model = None
        self.training_time = None

    def train(self, X_train, y_train, X_val=None, y_val=None):
        """
        训练 LeNet-5 模型

        Args:
            X_train: shape (n_samples, 784) — 扁平像素向量
            y_train: shape (n_samples,) — 标签
            X_val:   验证集特征 (可选，只在最后评估)
            y_val:   验证集标签 (可选)
        """
        from pathlib import Path

        print(f"Training LeNet-5 on {self.device.upper()} "
              f"(epochs={self.num_epochs}, batch_size={self.batch_size})...")

        self.model = LeNet5(num_classes=self.num_classes).to(self.device)
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.learning_rate)

        # 学习率调度：每 7 个 epoch 衰减为 0.1 倍
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=7, gamma=0.1
        )

        # 将数据转换为 Tensor 并 reshape 为 (N, 1, 28, 28)
        X_tensor = torch.tensor(X_train, dtype=torch.float32).reshape(-1, 1, 28, 28)
        y_tensor = torch.tensor(y_train, dtype=torch.long)

        dataset = torch.utils.data.TensorDataset(X_tensor, y_tensor)
        loader = torch.utils.data.DataLoader(
            dataset, batch_size=self.batch_size, shuffle=True
        )

        self.model.train()
        start = time.time()

        for epoch in range(1, self.num_epochs + 1):
            # ---------- 训练阶段 ----------
            total_loss = 0.0
            for batch_x, batch_y in loader:
                batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)

                optimizer.zero_grad()
                outputs = self.model(batch_x)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()

                total_loss += loss.item() * batch_x.size(0)

            avg_loss = total_loss / len(dataset)

            # 更新学习率
            current_lr = optimizer.param_groups[0]["lr"]
            scheduler.step()

            # 每个 epoch 打印 loss
            print(
                f"  Epoch {epoch:3d}/{self.num_epochs} "
                f"| Loss: {avg_loss:.4f} "
                f"| LR: {current_lr:.2e}"
            )

        self.training_time = time.time() - start
        print(f"Training completed in {self.training_time:.2f}s")

        # 保存最终模型 checkpoint
        checkpoint_dir = Path(__file__).resolve().parent.parent.parent / "checkpoints"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = checkpoint_dir / "lenet5_mnist.pth"
        torch.save(self.model.state_dict(), ckpt_path)
        print(f"Model checkpoint saved to {ckpt_path}")

        # 如果提供了验证集，在训练结束后评估
        if X_val is not None and y_val is not None:
            print("\n[Validation after training]")
            val_results = self.evaluate(X_val, y_val)
            print(f"  Validation Accuracy: {val_results['accuracy_pct']:.2f}%")

        return self

    def predict(self, X):
        """
        预测

        Args:
            X: shape (n_samples, 784) 或 (n_samples, 1, 28, 28)

        Returns:
            predictions: shape (n_samples,)
        """
        self.model.eval()
        if X.ndim == 2:
            X_reshaped = X.reshape(-1, 1, 28, 28)
        else:
            X_reshaped = X

        X_tensor = torch.tensor(X_reshaped, dtype=torch.float32).to(self.device)

        with torch.no_grad():
            outputs = self.model(X_tensor)
            preds = torch.argmax(outputs, dim=1).cpu().numpy()

        return preds

    def evaluate(self, X_val, y_val):
        """
        评估模型

        Args:
            X_val: shape (n_samples, 784)
            y_val: shape (n_samples,)

        Returns:
            dict: 包含准确率、分类报告等
        """
        from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

        y_pred = self.predict(X_val)
        acc = accuracy_score(y_val, y_pred)

        return {
            "accuracy": acc,
            "accuracy_pct": acc * 100,
            "classification_report": classification_report(y_val, y_pred),
            "confusion_matrix": confusion_matrix(y_val, y_pred),
            "n_samples": len(y_val),
        }