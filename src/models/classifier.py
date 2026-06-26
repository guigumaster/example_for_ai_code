"""LeNet-5 风格 CNN 模型 — PyTorch 实现（GPU 加速 + 混合精度）"""

import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


class LeNet5(nn.Module):
    """LeNet-5 变体 CNN

    架构:
        Input: (1, 28, 28)
        Conv1:  1 -> 6,  kernel=5 -> (6, 24, 24)
        MaxPool1:   2x2          -> (6, 12, 12)
        Conv2:  6 -> 16, kernel=5 -> (16, 8, 8)
        MaxPool2:   2x2          -> (16, 4, 4)
        Flatten: 16*4*4 = 256
        FC1:  256 -> 120
        FC2:  120 -> 84
        FC3:  84  -> 10 (分类数)
    """

    def __init__(self, num_classes=10):
        super(LeNet5, self).__init__()
        self.conv1 = nn.Conv2d(1, 6, kernel_size=5, stride=1, padding=0)
        self.bn1 = nn.BatchNorm2d(6)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.conv2 = nn.Conv2d(6, 16, kernel_size=5, stride=1, padding=0)
        self.bn2 = nn.BatchNorm2d(16)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.fc1 = nn.Linear(16 * 4 * 4, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, num_classes)

        self.dropout = nn.Dropout(0.5)

    def forward(self, x):
        # x: (batch, 1, 28, 28)
        x = self.pool1(F.relu(self.bn1(self.conv1(x))))   # -> (batch, 6, 12, 12)
        x = self.pool2(F.relu(self.bn2(self.conv2(x))))   # -> (batch, 16, 4, 4)

        x = x.view(x.size(0), -1)                         # -> (batch, 256)

        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.fc3(x)                                    # -> (batch, 10)

        return x


class CNNClassifier:
    """PyTorch CNN 分类器封装，支持 GPU 加速与混合精度训练"""

    def __init__(self, num_classes=10, lr=1e-3, device=None, use_amp=True):
        """
        Args:
            num_classes: 分类数
            lr: 学习率
            device: 运行设备 ('cuda'/'cpu')，默认自动选择
            use_amp: 是否使用混合精度加速 (仅 GPU 生效)
        """
        self.num_classes = num_classes
        self.lr = lr
        self.use_amp = use_amp

        # 设备选择
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

        print(f"[CNNClassifier] Using device: {self.device}")
        if self.device.type == 'cuda':
            print(f"[CNNClassifier] GPU: {torch.cuda.get_device_name(0)}")
            props = torch.cuda.get_device_properties(0)
            total_mem = getattr(props, 'total_memory', getattr(props, 'total_mem', 0))
            print(f"[CNNClassifier] GPU Memory: {total_mem / 1024**3:.1f} GB")
            if self.use_amp:
                print("[CNNClassifier] Mixed precision (AMP) enabled")

        # 创建模型
        self.model = LeNet5(num_classes=num_classes).to(self.device)

        # 损失函数与优化器
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)

        # 学习率调度器
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='max', factor=0.5, patience=3
        )

        # 混合精度缩放器
        self.scaler = torch.amp.GradScaler('cuda', enabled=(self.device.type == 'cuda' and self.use_amp))

        self.training_time = None
        self.history = {'train_loss': [], 'val_acc': []}

    def train_one_epoch(self, train_loader):
        """训练一个 epoch"""
        self.model.train()
        total_loss = 0.0
        num_batches = 0

        pbar = train_loader
        for images, labels in pbar:
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            self.optimizer.zero_grad()

            # 混合精度前向传播
            with torch.amp.autocast('cuda', enabled=(self.device.type == 'cuda' and self.use_amp)):
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)

            # 反向传播（混合精度缩放）
            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()

            total_loss += loss.item()
            num_batches += 1

        avg_loss = total_loss / max(num_batches, 1)
        return avg_loss

    @torch.no_grad()
    def evaluate(self, val_loader):
        """评估模型，返回准确率、分类报告、混淆矩阵"""
        self.model.eval()

        all_preds = []
        all_labels = []

        for images, labels in val_loader:
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            outputs = self.model(images)
            _, predicted = torch.max(outputs, 1)

            all_preds.append(predicted.cpu())
            all_labels.append(labels.cpu())

        y_pred = torch.cat(all_preds).numpy()
        y_true = torch.cat(all_labels).numpy()

        acc = accuracy_score(y_true, y_pred)

        return {
            'accuracy': acc,
            'accuracy_pct': acc * 100,
            'classification_report': classification_report(y_true, y_pred),
            'confusion_matrix': confusion_matrix(y_true, y_pred),
            'n_samples': len(y_true)
        }

    def train(self, train_loader, val_loader, epochs=15):
        """完整训练流程

        Args:
            train_loader: 训练 DataLoader
            val_loader: 验证 DataLoader
            epochs: 训练轮数

        Returns:
            训练历史记录
        """
        print(f"\n{'='*50}")
        print(f"Training LeNet-5 CNN (PyTorch)")
        print(f"Epochs: {epochs}, Optimizer: Adam, LR: {self.lr}")
        print(f"Batch Size: {train_loader.batch_size}")
        print(f"Device: {self.device}")
        print(f"{'='*50}\n")

        start = time.time()
        best_acc = 0.0

        for epoch in range(1, epochs + 1):
            # 训练一个 epoch
            train_loss = self.train_one_epoch(train_loader)

            # 验证
            val_results = self.evaluate(val_loader)
            val_acc = val_results['accuracy']

            # 学习率调度
            self.scheduler.step(val_acc)

            # 保存最佳模型
            if val_acc > best_acc:
                best_acc = val_acc

            # 记录历史
            self.history['train_loss'].append(train_loss)
            self.history['val_acc'].append(val_acc)

            # 打印进度
            print(f"Epoch [{epoch:2d}/{epochs}]  "
                  f"Loss: {train_loss:.4f}  "
                  f"Val Acc: {val_acc:.4f} ({val_acc*100:.2f}%)  "
                  f"Best: {best_acc*100:.2f}%")

        self.training_time = time.time() - start
        print(f"\nTraining completed in {self.training_time:.2f}s")
        print(f"Best validation accuracy: {best_acc*100:.2f}%")

        return self.history

    def predict(self, X):
        """批量预测（兼容旧接口，输入 numpy 数组）

        Args:
            X: numpy array of shape (N, 784)

        Returns:
            numpy array of predicted labels
        """
        self.model.eval()
        # 将 numpy 转为 tensor 并 reshape
        if isinstance(X, np.ndarray):
            X = torch.from_numpy(X).float()

        # 如果是一维向量 [784]，reshape 为 [1,1,28,28]
        if X.dim() == 1:
            X = X.view(1, 1, 28, 28)
        elif X.dim() == 2:
            # (N, 784) -> (N, 1, 28, 28)
            X = X.view(-1, 1, 28, 28)

        X = X.to(self.device)

        with torch.no_grad():
            outputs = self.model(X)
            _, predicted = torch.max(outputs, 1)

        return predicted.cpu().numpy()