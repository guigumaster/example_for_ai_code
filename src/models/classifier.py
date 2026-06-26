"""
分类器模型模块

包含：
1. LeNet5CNN — 基于 LeNet-5 架构的卷积神经网络 (PyTorch + CUDA)
2. RandomForestClassifierModel — 原始随机森林模型 (保留作对比基线)
"""

import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


# ============================================================================
# LeNet-5 CNN (改进版) — PyTorch CUDA GPU 加速
# ============================================================================

class LeNet5CNN(nn.Module):
    """
    改进的 LeNet-5 架构，适配 MNIST 28×28 灰度输入。

    架构:
        Input:  1 × 28 × 28
        C1:     6 × 28 × 28  (Conv 5×5, pad=2)
        S2:     6 × 14 × 14  (MaxPool 2×2)
        C3:    16 × 10 × 10  (Conv 5×5)
        S4:    16 × 5  × 5   (MaxPool 2×2)
        C5:   120 × 1  × 1   (Conv 5×5)
        F6:   84              (FC)
        Out:  10              (FC, LogSoftmax)

    改进点:
        - ReLU 激活替代原始 tanh
        - MaxPool 替代 AvgPool
        - 可选 BatchNorm + Dropout 提升泛化
        - 适配 28×28 输入 (原始 LeNet-5 为 32×32)
    """

    def __init__(self, num_classes=10, use_batchnorm=True, dropout_rate=0.5):
        super(LeNet5CNN, self).__init__()

        # ---- 卷积层 ----
        self.conv1 = nn.Conv2d(1, 6, kernel_size=5, padding=2)   # 28 -> 28
        self.bn1   = nn.BatchNorm2d(6) if use_batchnorm else nn.Identity()

        self.conv2 = nn.Conv2d(6, 16, kernel_size=5)             # 14 -> 10
        self.bn2   = nn.BatchNorm2d(16) if use_batchnorm else nn.Identity()

        self.conv3 = nn.Conv2d(16, 120, kernel_size=5)           # 5 -> 1
        self.bn3   = nn.BatchNorm2d(120) if use_batchnorm else nn.Identity()

        # ---- 全连接层 ----
        self.fc1 = nn.Linear(120, 84)
        self.bn4 = nn.BatchNorm1d(84) if use_batchnorm else nn.Identity()

        self.fc2 = nn.Linear(84, num_classes)

        # ---- 正则化 ----
        self.dropout = nn.Dropout(dropout_rate) if dropout_rate > 0 else nn.Identity()

        # ---- 权重初始化 ----
        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d) or isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        # 卷积块 1: Conv -> BN -> ReLU -> Pool
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x)
        x = F.max_pool2d(x, 2)                                  # 28 -> 14

        # 卷积块 2: Conv -> BN -> ReLU -> Pool
        x = self.conv2(x)
        x = self.bn2(x)
        x = F.relu(x)
        x = F.max_pool2d(x, 2)                                  # 14 -> 5 (10/2=5)

        # 卷积块 3: Conv -> BN -> ReLU (输出 120×1×1)
        x = self.conv3(x)
        x = self.bn3(x)
        x = F.relu(x)                                           # 5 -> 1

        # 展平
        x = x.view(x.size(0), -1)

        # 全连接层 1
        x = self.fc1(x)
        x = self.bn4(x)
        x = F.relu(x)
        x = self.dropout(x)

        # 输出层
        x = self.fc2(x)

        return x


# ============================================================================
# 训练器封装
# ============================================================================

class CNNTrainer:
    """
    CNN 训练器 — 封装训练、验证、测试流程
    自动利用 CUDA GPU 加速
    """

    def __init__(self, model, device=None, lr=1e-3, weight_decay=1e-4):
        self.model = model
        self.device = device if device else (
            torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
        )
        self.model = self.model.to(self.device)

        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.Adam(
            model.parameters(),
            lr=lr,
            weight_decay=weight_decay
        )
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='max', factor=0.5, patience=3, verbose=True
        )

        self.train_losses = []
        self.val_accuracies = []
        self.best_val_acc = 0.0
        self.training_time = 0.0

    def train_epoch(self, train_loader):
        """训练一个 epoch"""
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images, labels = images.to(self.device), labels.to(self.device)

            self.optimizer.zero_grad()
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        avg_loss = total_loss / total
        accuracy = 100.0 * correct / total
        return avg_loss, accuracy

    @torch.no_grad()
    def validate(self, val_loader):
        """验证集评估"""
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        all_preds = []
        all_labels = []

        for images, labels in val_loader:
            images, labels = images.to(self.device), labels.to(self.device)
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)

            total_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

        avg_loss = total_loss / total
        accuracy = 100.0 * correct / total
        return avg_loss, accuracy, np.array(all_preds), np.array(all_labels)

    def fit(self, train_loader, val_loader, epochs=20):
        """完整训练流程"""
        print(f"\n{'='*60}")
        print(f"Training LeNet-5 CNN on {self.device}")
        print(f"{'='*60}")
        print(f"{'Epoch':<8} {'Train Loss':<14} {'Train Acc':<14} {'Val Loss':<14} {'Val Acc':<14} {'LR':<10}")
        print(f"{'-'*60}")

        start_time = time.time()

        for epoch in range(1, epochs + 1):
            train_loss, train_acc = self.train_epoch(train_loader)
            val_loss, val_acc, _, _ = self.validate(val_loader)

            self.train_losses.append(train_loss)
            self.val_accuracies.append(val_acc)

            current_lr = self.optimizer.param_groups[0]['lr']
            self.scheduler.step(val_acc)

            print(f"{epoch:<8} {train_loss:<14.4f} {train_acc:<14.2f} {val_loss:<14.4f} {val_acc:<14.2f} {current_lr:<10.2e}")

            # 保存最佳模型
            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc

        self.training_time = time.time() - start_time
        print(f"{'='*60}")
        print(f"Training completed in {self.training_time:.2f}s")
        print(f"Best validation accuracy: {self.best_val_acc:.2f}%")
        print(f"{'='*60}\n")

        return {
            'best_val_acc': self.best_val_acc,
            'training_time': self.training_time,
            'train_losses': self.train_losses,
            'val_accuracies': self.val_accuracies
        }

    def save(self, path):
        """保存模型权重和训练状态"""
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_val_acc': self.best_val_acc,
            'train_losses': self.train_losses,
            'val_accuracies': self.val_accuracies,
            'training_time': self.training_time
        }
        torch.save(checkpoint, path)
        print(f"Model saved to {path}")

    def load(self, path):
        """加载模型权重"""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.best_val_acc = checkpoint.get('best_val_acc', 0.0)
        self.train_losses = checkpoint.get('train_losses', [])
        self.val_accuracies = checkpoint.get('val_accuracies', [])
        self.training_time = checkpoint.get('training_time', 0.0)
        print(f"Model loaded from {path}")
        return self

    @torch.no_grad()
    def evaluate(self, val_loader, return_details=True):
        """评估模型并返回详细结果"""
        val_loss, val_acc, y_pred, y_true = self.validate(val_loader)

        results = {
            'accuracy': val_acc / 100.0,
            'accuracy_pct': val_acc,
            'loss': val_loss,
            'n_samples': len(val_loader.dataset),
            'predictions': y_pred,
            'true_labels': y_true,
            'classification_report': classification_report(y_true, y_pred, digits=4),
            'confusion_matrix': confusion_matrix(y_true, y_pred)
        }

        return results


# ============================================================================
# 原始 Random Forest 模型 (保留用作对比基线)
# ============================================================================

class RandomForestClassifierModel:
    """随机森林分类器 — 原始基线模型"""

    def __init__(self, n_estimators=100, random_state=42):
        self.n_estimators = n_estimators
        self.random_state = random_state
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            random_state=random_state,
            n_jobs=-1
        )
        self.training_time = None

    def train(self, X_train, y_train):
        """训练模型"""
        print(f"Training Random Forest (n_estimators={self.n_estimators})...")
        start = time.time()
        self.model.fit(X_train, y_train)
        self.training_time = time.time() - start
        print(f"Training completed in {self.training_time:.2f}s")
        return self

    def predict(self, X):
        """预测"""
        return self.model.predict(X)

    def evaluate(self, X_val, y_val):
        """评估模型"""
        y_pred = self.predict(X_val)
        acc = accuracy_score(y_val, y_pred)

        return {
            'accuracy': acc,
            'accuracy_pct': acc * 100,
            'classification_report': classification_report(y_val, y_pred),
            'confusion_matrix': confusion_matrix(y_val, y_pred),
            'n_samples': len(y_val)
        }