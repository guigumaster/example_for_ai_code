"""
CNN 分类器模型 — LeNet-5 风格架构 (PyTorch + CUDA)
支持: 训练 / 验证 / 测试 / 模型保存与加载 / 学习率调度 / 早停
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import time
import os
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


class CNNClassifier(nn.Module):
    """
    LeNet-5 风格的卷积神经网络 (增强版: 加入 Dropout 正则化)
    输入: (batch_size, 1, 28, 28)
    输出: (batch_size, 10)
    """

    def __init__(self, num_classes=10, dropout_rate=0.3):
        super(CNNClassifier, self).__init__()
        # 卷积层块
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=6, kernel_size=5, padding=2)   # 28 -> 28 (with padding)
        self.conv2 = nn.Conv2d(in_channels=6, out_channels=16, kernel_size=5)              # 14 -> 10
        self.pool = nn.AvgPool2d(kernel_size=2, stride=2)                                  # 2x2 平均池化

        # Dropout 层 (防止过拟合)
        self.dropout1 = nn.Dropout2d(p=dropout_rate)
        self.dropout2 = nn.Dropout(p=dropout_rate)

        # 全连接层
        self.fc1 = nn.Linear(in_features=16 * 5 * 5, out_features=120)
        self.fc2 = nn.Linear(in_features=120, out_features=84)
        self.fc3 = nn.Linear(in_features=84, out_features=num_classes)

    def forward(self, x):
        # x: (batch, 1, 28, 28)
        x = F.relu(self.conv1(x))       # -> (batch, 6, 28, 28)
        x = self.pool(x)                # -> (batch, 6, 14, 14)
        x = self.dropout1(x)            # Dropout2d

        x = F.relu(self.conv2(x))       # -> (batch, 16, 10, 10)
        x = self.pool(x)                # -> (batch, 16, 5, 5)

        x = x.view(x.size(0), -1)       # -> (batch, 16*5*5=400)
        x = F.relu(self.fc1(x))         # -> (batch, 120)
        x = self.dropout2(x)            # Dropout
        x = F.relu(self.fc2(x))         # -> (batch, 84)
        x = self.fc3(x)                 # -> (batch, 10)
        return x


class CNNClassifierModel:
    """
    CNN 分类器封装 (训练 / 验证 / 测试 / 保存 / 加载)
    """

    def __init__(self, num_classes=10, learning_rate=1e-3, device=None,
                 weight_decay=1e-4, dropout_rate=0.3):
        self.num_classes = num_classes
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.device = device if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.model = CNNClassifier(num_classes=num_classes, dropout_rate=dropout_rate).to(self.device)
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay          # L2 正则化
        )
        # 学习率调度器: 当验证 loss 连续 patience 轮不下降时, LR *= factor
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.5, patience=3, verbose=True
        )

        self.training_time = None
        self.history = {'train_loss': [], 'val_loss': [], 'val_acc': []}
        self.best_val_acc = 0.0
        self.best_model_path = None

    def train(self, train_loader, val_loader, epochs=10,
              save_best=True, save_dir='checkpoints', early_stop_patience=5):
        """
        端到端训练 (支持早停和模型保存)

        Args:
            train_loader: 训练 DataLoader
            val_loader:   验证 DataLoader
            epochs:       最大训练轮数
            save_best:    是否保存最佳模型
            save_dir:     模型保存目录
            early_stop_patience: 早停耐心值 (验证 loss 连续多少轮不下降则停止)

        Returns:
            self
        """
        print(f"Training CNN on {self.device} ...")
        print(f"Model architecture:\n{self.model}\n")
        start = time.time()

        if save_best:
            os.makedirs(save_dir, exist_ok=True)

        best_val_loss = float('inf')
        patience_counter = 0

        for epoch in range(1, epochs + 1):
            # --- 训练阶段 ---
            self.model.train()
            train_loss = 0.0
            for images, labels in train_loader:
                images, labels = images.to(self.device), labels.to(self.device)

                self.optimizer.zero_grad()
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                loss.backward()
                self.optimizer.step()

                train_loss += loss.item() * images.size(0)

            avg_train_loss = train_loss / len(train_loader.dataset)

            # --- 验证阶段 ---
            val_loss, val_acc = self._validate(val_loader)

            # 学习率调度
            self.scheduler.step(val_loss)

            self.history['train_loss'].append(avg_train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)

            print(f"Epoch {epoch:2d}/{epochs}  |  "
                  f"Train Loss: {avg_train_loss:.4f}  |  "
                  f"Val Loss: {val_loss:.4f}  |  "
                  f"Val Acc: {val_acc:.2f}%")

            # --- 保存最佳模型 ---
            if save_best and val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                model_path = os.path.join(save_dir, 'best_model.pt')
                self.save(model_path)
                self.best_model_path = model_path

            # --- 早停检查 ---
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
            else:
                patience_counter += 1
                if early_stop_patience > 0 and patience_counter >= early_stop_patience:
                    print(f"\nEarly stopping triggered after {epoch} epochs "
                          f"(val loss didn't improve for {early_stop_patience} consecutive epochs)")
                    break

        self.training_time = time.time() - start
        print(f"\nTraining completed in {self.training_time:.2f}s")
        if save_best and self.best_model_path:
            print(f"Best model saved to {self.best_model_path} (Val Acc: {self.best_val_acc:.2f}%)")
        return self

    def _validate(self, val_loader):
        """验证集评估"""
        self.model.eval()
        val_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                val_loss += loss.item() * images.size(0)

                _, predicted = torch.max(outputs, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        avg_val_loss = val_loss / len(val_loader.dataset)
        val_acc = 100.0 * correct / total
        return avg_val_loss, val_acc

    def predict(self, X):
        """
        对 numpy 数组或 DataLoader 进行预测
        X: numpy array of shape (N, 784) 或 DataLoader
        """
        self.model.eval()
        if isinstance(X, torch.utils.data.DataLoader):
            all_preds = []
            with torch.no_grad():
                for images, _ in X:
                    images = images.to(self.device)
                    outputs = self.model(images)
                    _, preds = torch.max(outputs, 1)
                    all_preds.append(preds.cpu().numpy())
            return np.concatenate(all_preds)
        else:
            # numpy array (N, 784) -> reshape -> tensor
            X_tensor = torch.from_numpy(X.reshape(-1, 1, 28, 28).astype(np.float32)).to(self.device)
            with torch.no_grad():
                outputs = self.model(X_tensor)
                _, preds = torch.max(outputs, 1)
            return preds.cpu().numpy()

    def evaluate(self, data_loader, dataset_name="Validation"):
        """
        对数据集进行全面评估

        Args:
            data_loader: DataLoader (验证集或测试集)
            dataset_name: 数据集名称 (用于打印)

        Returns:
            dict: {accuracy, accuracy_pct, classification_report, confusion_matrix, n_samples}
        """
        self.model.eval()
        all_preds = []
        all_labels = []

        with torch.no_grad():
            for images, labels in data_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                outputs = self.model(images)
                _, preds = torch.max(outputs, 1)
                all_preds.append(preds.cpu().numpy())
                all_labels.append(labels.cpu().numpy())

        y_pred = np.concatenate(all_preds)
        y_true = np.concatenate(all_labels)

        acc = accuracy_score(y_true, y_pred)

        return {
            'accuracy': acc,
            'accuracy_pct': acc * 100,
            'classification_report': classification_report(y_true, y_pred),
            'confusion_matrix': confusion_matrix(y_true, y_pred),
            'n_samples': len(y_true),
            'dataset_name': dataset_name
        }

    def save(self, path):
        """保存模型权重和优化器状态"""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_val_acc': self.best_val_acc,
            'history': self.history,
            'num_classes': self.num_classes,
        }, path)

    def load(self, path):
        """加载模型权重"""
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.best_val_acc = checkpoint.get('best_val_acc', 0.0)
        self.history = checkpoint.get('history', self.history)
        print(f"Model loaded from {path} (best_val_acc={self.best_val_acc:.2f}%)")
        return self