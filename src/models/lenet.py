"""
基于 LeNet-5 架构的卷积神经网络（PyTorch + CUDA 加速）

LeNet-5 (adapted for 28×28 MNIST):
  Input:   (1, 28, 28)
  C1:      Conv2d(1, 6, kernel_size=5, padding=2) →  AvgPool2d(2) → (6, 14, 14)
  C3:      Conv2d(6, 16, kernel_size=5)            →  AvgPool2d(2) → (16, 5, 5)
  C5:      Conv2d(16, 120, kernel_size=5)          →  (120, 1, 1)
  F6:      Linear(120, 84)
  Output:  Linear(84, 10)

准确率预期：~99.2%
"""

import time
import torch
import torch.nn as nn
import torch.nn.functional as F


class LeNet5(nn.Module):
    """LeNet-5 卷积神经网络（MNIST 适配版）"""

    def __init__(self, num_classes=10):
        super(LeNet5, self).__init__()

        # C1: 卷积层 + 平均池化
        self.conv1 = nn.Conv2d(1, 6, kernel_size=5, padding=2)   # 1×28×28 → 6×28×28
        self.pool1 = nn.AvgPool2d(kernel_size=2, stride=2)       # 6×28×28 → 6×14×14

        # C3: 卷积层 + 平均池化
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5)             # 6×14×14 → 16×10×10
        self.pool2 = nn.AvgPool2d(kernel_size=2, stride=2)       # 16×10×10 → 16×5×5

        # C5: 卷积层（全连接等效）
        self.conv3 = nn.Conv2d(16, 120, kernel_size=5)           # 16×5×5 → 120×1×1

        # F6: 全连接层
        self.fc1 = nn.Linear(120, 84)

        # Output: 全连接层
        self.fc2 = nn.Linear(84, num_classes)

    def forward(self, x):
        x = self.pool1(torch.tanh(self.conv1(x)))
        x = self.pool2(torch.tanh(self.conv2(x)))
        x = torch.tanh(self.conv3(x))
        x = x.view(x.size(0), -1)          # 展平
        x = torch.tanh(self.fc1(x))
        x = self.fc2(x)
        return x


class LeNet5Classifier:
    """LeNet-5 分类器封装（兼容原有接口风格）"""

    def __init__(self, num_classes=10, learning_rate=0.001,
                 batch_size=64, num_epochs=20, device=None):
        self.num_classes = num_classes
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.num_epochs = num_epochs
        self.training_time = None

        # 设备检测：优先使用 CUDA GPU
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

        self.model = LeNet5(num_classes=num_classes).to(self.device)
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)

        print(f"Using device: {self.device}")
        if self.device.type == 'cuda':
            print(f"GPU: {torch.cuda.get_device_name(0)}")

    def train(self, train_loader, val_loader=None):
        """训练模型"""
        print(f"\nTraining LeNet-5 CNN (epochs={self.num_epochs}, "
              f"batch_size={self.batch_size}, lr={self.learning_rate})...")
        print(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")

        self.model.train()
        start = time.time()

        for epoch in range(1, self.num_epochs + 1):
            epoch_start = time.time()
            running_loss = 0.0
            correct = 0
            total = 0

            for batch_idx, (inputs, labels) in enumerate(train_loader):
                inputs, labels = inputs.to(self.device), labels.to(self.device)

                self.optimizer.zero_grad()
                outputs = self.model(inputs)
                loss = self.criterion(outputs, labels)
                loss.backward()
                self.optimizer.step()

                running_loss += loss.item()

                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

            train_acc = 100.0 * correct / total
            epoch_time = time.time() - epoch_start

            # 每个 epoch 打印训练信息
            if epoch % 2 == 0 or epoch == self.num_epochs or epoch == 1:
                log_msg = (f"Epoch [{epoch:2d}/{self.num_epochs}] "
                           f"Loss: {running_loss / len(train_loader):.4f} | "
                           f"Train Acc: {train_acc:.2f}% | "
                           f"Time: {epoch_time:.2f}s")
                if val_loader is not None:
                    val_acc = self._validate(val_loader)
                    log_msg += f" | Val Acc: {val_acc:.2f}%"
                print(log_msg)

        self.training_time = time.time() - start
        print(f"\nTraining completed in {self.training_time:.2f}s")

        return self

    def _validate(self, val_loader):
        """内部验证"""
        self.model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                outputs = self.model(inputs)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        self.model.train()
        return 100.0 * correct / total

    def predict(self, X):
        """预测（X 为 torch.Tensor，形状 (N, 1, 28, 28)）"""
        self.model.eval()
        with torch.no_grad():
            X = X.to(self.device)
            outputs = self.model(X)
            _, predicted = torch.max(outputs.data, 1)
        return predicted.cpu().numpy()

    def evaluate(self, val_loader):
        """在验证集上全面评估"""
        from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

        self.model.eval()
        all_preds = []
        all_labels = []

        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                outputs = self.model(inputs)
                _, predicted = torch.max(outputs.data, 1)
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        acc = accuracy_score(all_labels, all_preds)

        return {
            'accuracy': acc,
            'accuracy_pct': acc * 100,
            'classification_report': classification_report(all_labels, all_preds),
            'confusion_matrix': confusion_matrix(all_labels, all_preds),
            'n_samples': len(all_labels),
            'predictions': all_preds,
            'true_labels': all_labels,
        }

    def save(self, path):
        """保存模型权重"""
        torch.save(self.model.state_dict(), path)
        print(f"Model saved to {path}")

    def load(self, path):
        """加载模型权重"""
        self.model.load_state_dict(torch.load(path, map_location=self.device))
        self.model.to(self.device)
        print(f"Model loaded from {path}")