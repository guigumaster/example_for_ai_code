"""
LeNet-5 风格卷积神经网络 (改进版)
专为 MNIST 28×28 灰度图像设计的轻量 CNN 架构
包含 Dropout 正则化与学习率调度，缓解过拟合
"""

import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader


class LeNet5(nn.Module):
    """
    LeNet-5 变体 (适配 MNIST 28x28 输入，改进版)

    架构:
        Conv1 (1→6, 5×5, pad=2) → ReLU → AvgPool2d(2×2)
        Conv2 (6→16, 5×5)       → ReLU → AvgPool2d(2×2)
        Flatten → FC(400→120)   → ReLU → Dropout(0.5)
                  FC(120→84)    → ReLU → Dropout(0.5)
                  FC(84→10)

    改进点:
        - 全连接层后添加 Dropout(0.5) 防止过拟合
        - 更好的权重初始化 (kaiming_uniform)
    """

    def __init__(self, num_classes=10, dropout_rate=0.5):
        super(LeNet5, self).__init__()
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=6, kernel_size=5, padding=2)
        self.pool1 = nn.AvgPool2d(kernel_size=2, stride=2)
        self.conv2 = nn.Conv2d(in_channels=6, out_channels=16, kernel_size=5)
        self.pool2 = nn.AvgPool2d(kernel_size=2, stride=2)

        # 经过 conv1 + pool1:  28→14
        # 经过 conv2 + pool2:  14→10→5
        self.fc1 = nn.Linear(in_features=16 * 5 * 5, out_features=120)
        self.fc2 = nn.Linear(in_features=120, out_features=84)
        self.fc3 = nn.Linear(in_features=84, out_features=num_classes)

        # Dropout 层 (训练时生效)
        self.dropout = nn.Dropout(p=dropout_rate)

        # 权重初始化
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_uniform_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, mode='fan_out', nonlinearity='relu')
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.pool1(F.relu(self.conv1(x)))   # (N, 6, 14, 14)
        x = self.pool2(F.relu(self.conv2(x)))   # (N, 16, 5, 5)
        x = x.view(x.size(0), -1)               # (N, 400)
        x = F.relu(self.fc1(x))                 # (N, 120)
        x = self.dropout(x)                     # Dropout
        x = F.relu(self.fc2(x))                 # (N, 84)
        x = self.dropout(x)                     # Dropout
        x = self.fc3(x)                         # (N, 10)
        return x


class CNNClassifier:
    """LeNet-5 CNN 分类器封装 (改进版)"""

    def __init__(
        self,
        num_classes=10,
        learning_rate=1e-3,
        batch_size=64,
        num_epochs=20,
        device=None,
        random_state=42,
        dropout_rate=0.5,
        lr_decay_factor=0.5,
        lr_decay_patience=3,
    ):
        self.num_classes = num_classes
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.num_epochs = num_epochs
        self.random_state = random_state

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = device

        torch.manual_seed(random_state)
        self.model = LeNet5(num_classes=num_classes, dropout_rate=dropout_rate).to(self.device)
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)

        # 学习率调度器: 验证 loss 停滞时降低 LR
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', factor=lr_decay_factor,
            patience=lr_decay_patience, verbose=True
        )

        self.training_time = None
        self.train_loss_history = []
        self.train_acc_history = []
        self.val_loss_history = []

    def train(self, X_train, y_train, X_val=None, y_val=None):
        """
        训练 CNN 模型 (支持验证集监控)

        Args:
            X_train: 4D 张量 (N, 1, 28, 28)
            y_train: 标签张量 (N,)
            X_val:   可选，验证集特征
            y_val:   可选，验证集标签
        """
        if X_train.dim() == 2:
            X_train = X_train.reshape(-1, 1, 28, 28)

        dataset = TensorDataset(X_train, y_train)
        dataloader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        # 验证集 DataLoader
        val_loader = None
        if X_val is not None and y_val is not None:
            if X_val.dim() == 2:
                X_val = X_val.reshape(-1, 1, 28, 28)
            val_dataset = TensorDataset(X_val, y_val)
            val_loader = DataLoader(val_dataset, batch_size=self.batch_size, shuffle=False)

        print(f"Training LeNet-5 CNN on {self.device} ...")
        print(f"  Epochs: {self.num_epochs}, Batch size: {self.batch_size}, LR: {self.learning_rate}")
        print(f"  Dropout: {self.model.dropout.p}")
        print(f"  Train samples: {len(X_train)}")
        if val_loader:
            print(f"  Val samples:   {len(X_val)}")
        print("-" * 50)

        self.model.train()
        start = time.time()
        best_val_loss = float('inf')

        for epoch in range(1, self.num_epochs + 1):
            # --- 训练阶段 ---
            self.model.train()
            epoch_loss = 0.0
            correct = 0
            total = 0

            for inputs, targets in dataloader:
                inputs, targets = inputs.to(self.device), targets.to(self.device)

                self.optimizer.zero_grad()
                outputs = self.model(inputs)
                loss = self.criterion(outputs, targets)
                loss.backward()
                self.optimizer.step()

                epoch_loss += loss.item() * inputs.size(0)
                _, predicted = torch.max(outputs, 1)
                total += targets.size(0)
                correct += (predicted == targets).sum().item()

            avg_loss = epoch_loss / total
            acc = correct / total
            self.train_loss_history.append(avg_loss)
            self.train_acc_history.append(acc)

            # --- 验证阶段 ---
            val_loss_avg = None
            if val_loader is not None:
                self.model.eval()
                val_loss = 0.0
                val_total = 0
                with torch.no_grad():
                    for inputs, targets in val_loader:
                        inputs, targets = inputs.to(self.device), targets.to(self.device)
                        outputs = self.model(inputs)
                        loss = self.criterion(outputs, targets)
                        val_loss += loss.item() * inputs.size(0)
                        val_total += targets.size(0)
                val_loss_avg = val_loss / val_total
                self.val_loss_history.append(val_loss_avg)

                # 学习率调度
                self.scheduler.step(val_loss_avg)

                if val_loss_avg < best_val_loss:
                    best_val_loss = val_loss_avg

            if epoch % 5 == 0 or epoch == 1:
                val_str = f" | Val Loss: {val_loss_avg:.4f}" if val_loss_avg is not None else ""
                print(f"  Epoch {epoch:3d}/{self.num_epochs} | Loss: {avg_loss:.4f} | Acc: {acc:.4f}{val_str}")

        self.training_time = time.time() - start
        print(f"\nTraining completed in {self.training_time:.2f}s")
        return self

    def predict(self, X):
        """预测"""
        self.model.eval()
        if X.dim() == 2:
            X = X.reshape(-1, 1, 28, 28)

        with torch.no_grad():
            X = X.to(self.device)
            outputs = self.model(X)
            _, predicted = torch.max(outputs, 1)

        return predicted.cpu().numpy()

    def predict_proba(self, X):
        """预测概率"""
        self.model.eval()
        if X.dim() == 2:
            X = X.reshape(-1, 1, 28, 28)

        with torch.no_grad():
            X = X.to(self.device)
            outputs = self.model(X)
            probs = F.softmax(outputs, dim=1)

        return probs.cpu().numpy()

    def evaluate(self, X_val, y_val):
        """评估模型"""
        from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

        y_pred = self.predict(X_val)
        y_true = y_val.cpu().numpy() if torch.is_tensor(y_val) else y_val
        acc = accuracy_score(y_true, y_pred)

        return {
            'accuracy': acc,
            'accuracy_pct': acc * 100,
            'classification_report': classification_report(y_true, y_pred),
            'confusion_matrix': confusion_matrix(y_true, y_pred),
            'n_samples': len(y_val),
        }

    def save(self, path):
        """保存模型权重"""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'num_classes': self.num_classes,
        }, path)
        print(f"Model saved to {path}")

    def load(self, path):
        """加载模型权重"""
        checkpoint = torch.load(path, map_location=self.device)
        self.model = LeNet5(num_classes=checkpoint['num_classes']).to(self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.learning_rate)
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        print(f"Model loaded from {path}")
        return self