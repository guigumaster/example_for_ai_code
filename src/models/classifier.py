"""CNN 分类器模型 - 使用 PyTorch + GPU 加速"""

import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


class CNNModel(nn.Module):
    """
    轻量级卷积神经网络用于 MNIST 手写数字识别

    架构:
        Conv2d(1, 32, 3) + BatchNorm2d + ReLU + MaxPool2d(2)
        Conv2d(32, 64, 3) + BatchNorm2d + ReLU + MaxPool2d(2)
        Dropout(0.25) -> Flatten -> Linear(1600, 128) + BatchNorm1d + ReLU + Dropout(0.5) -> Linear(128, 10)

    预期准确率: 99.2% ~ 99.5%
    训练时间 (GPU): < 20 秒
    """

    def __init__(self, num_classes=10):
        super(CNNModel, self).__init__()

        self.conv_block1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        self.conv_block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        self.dropout_conv = nn.Dropout2d(0.25)

        self.fc_block = nn.Sequential(
            nn.Linear(64 * 7 * 7, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.conv_block1(x)    # (B, 32, 14, 14)
        x = self.conv_block2(x)    # (B, 64, 7, 7)
        x = self.dropout_conv(x)
        x = x.view(x.size(0), -1)  # (B, 64*7*7)
        x = self.fc_block(x)       # (B, 10)
        return x


class CNNClassifier:
    """
    CNN 分类器封装，提供与原有 RandomForestClassifierModel 一致的接口

    支持:
        - CUDA GPU 自动加速
        - BatchNorm + Dropout 正则化
        - Adam 优化器 + 学习率衰减
    """

    def __init__(
        self,
        batch_size=128,
        epochs=12,
        learning_rate=1e-3,
        weight_decay=1e-4,
        random_state=42,
        device=None,
    ):
        self.batch_size = batch_size
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.random_state = random_state

        # 设置设备
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        # 设置随机种子
        torch.manual_seed(random_state)
        np.random.seed(random_state)
        if self.device.type == "cuda":
            torch.cuda.manual_seed(random_state)
            # 启用 cuDNN 自动调优以获取最快卷积算法
            torch.backends.cudnn.benchmark = True

        self.model = None
        self.training_time = None

    def _build_model(self):
        """构建 CNN 模型"""
        return CNNModel(num_classes=10).to(self.device)

    def train(self, X_train, y_train):
        """
        训练 CNN 模型

        Args:
            X_train: 训练数据，形状 (N, 1, 28, 28)
            y_train: 训练标签，形状 (N,)

        Returns:
            self
        """
        self.model = self._build_model()

        # 转换为 PyTorch 张量
        if not isinstance(X_train, torch.Tensor):
            X_tensor = torch.from_numpy(X_train).float()
        else:
            X_tensor = X_train.float()

        if not isinstance(y_train, torch.Tensor):
            y_tensor = torch.from_numpy(y_train).long()
        else:
            y_tensor = y_train.long()

        # 创建 DataLoader
        dataset = TensorDataset(X_tensor, y_tensor)
        # 使用多进程加载数据加速 GPU 训练
        num_workers = 2 if self.device.type == "cuda" else 0
        dataloader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=(self.device.type == "cuda"),
            persistent_workers=(num_workers > 0),
        )

        # 损失函数和优化器
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=self.epochs
        )

        print(f"Training CNN (device: {self.device})...")
        print(f"  Batch size: {self.batch_size}, Epochs: {self.epochs}")
        print(f"  Optimizer: Adam, LR: {self.learning_rate}")
        print()

        self.model.train()
        start = time.time()

        for epoch in range(1, self.epochs + 1):
            epoch_loss = 0.0
            correct = 0
            total = 0

            for batch_x, batch_y in dataloader:
                batch_x = batch_x.to(self.device, non_blocking=True)
                batch_y = batch_y.to(self.device, non_blocking=True)

                # 前向传播
                outputs = self.model(batch_x)
                loss = criterion(outputs, batch_y)

                # 反向传播
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                # 统计
                epoch_loss += loss.item() * batch_x.size(0)
                _, predicted = torch.max(outputs, 1)
                total += batch_y.size(0)
                correct += (predicted == batch_y).sum().item()

            scheduler.step()

            epoch_acc = 100.0 * correct / total
            epoch_loss = epoch_loss / total
            current_lr = scheduler.get_last_lr()[0]
            print(f"  Epoch {epoch:3d}/{self.epochs} | Loss: {epoch_loss:.4f} | "
                  f"Acc: {epoch_acc:.2f}% | LR: {current_lr:.2e}")

        self.training_time = time.time() - start
        print(f"\nTraining completed in {self.training_time:.2f}s")

        return self

    def predict(self, X, batch_size=None):
        """
        预测

        Args:
            X: 输入数据，形状 (N, 1, 28, 28)
            batch_size: 预测时的批次大小，默认使用训练时的 batch_size

        Returns:
            numpy.ndarray: 预测标签
        """
        if self.model is None:
            raise RuntimeError("Model must be trained before prediction")

        self.model.eval()

        if not isinstance(X, torch.Tensor):
            X_tensor = torch.from_numpy(X).float()
        else:
            X_tensor = X.float()

        dataset = TensorDataset(X_tensor)
        num_workers = 2 if self.device.type == "cuda" else 0
        loader = DataLoader(
            dataset,
            batch_size=batch_size or self.batch_size,
            shuffle=False,
            num_workers=num_workers,
            persistent_workers=(num_workers > 0),
        )

        all_preds = []

        with torch.no_grad():
            for (batch_x,) in loader:
                batch_x = batch_x.to(self.device)
                outputs = self.model(batch_x)
                _, predicted = torch.max(outputs, 1)
                all_preds.append(predicted.cpu().numpy())

        return np.concatenate(all_preds)

    def evaluate(self, X_val, y_val):
        """
        评估模型

        Args:
            X_val: 验证数据，形状 (N, 1, 28, 28)
            y_val: 验证标签，形状 (N,)

        Returns:
            dict: 评估结果
        """
        from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

        y_pred = self.predict(X_val)
        acc = accuracy_score(y_val, y_pred)

        return {
            'accuracy': acc,
            'accuracy_pct': acc * 100,
            'classification_report': classification_report(y_val, y_pred),
            'confusion_matrix': confusion_matrix(y_val, y_pred),
            'n_samples': len(y_val),
        }

    def save(self, path):
        """保存模型权重"""
        if self.model is None:
            raise RuntimeError("No trained model to save")
        torch.save(self.model.state_dict(), path)
        print(f"Model saved to {path}")

    def load(self, path):
        """加载模型权重"""
        self.model = self._build_model()
        self.model.load_state_dict(torch.load(path, map_location=self.device))
        self.model.eval()
        print(f"Model loaded from {path}")
        return self