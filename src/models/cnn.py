"""LeNet-5 风格卷积神经网络模型"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import time
import numpy as np


class LeNet5(nn.Module):
    """
    LeNet-5 风格CNN，适配MNIST 28×28灰度图像
    增加了Batch Normalization以提升训练稳定性和收敛速度

    架构:
        Conv1:  1→6,  kernel=5, padding=2  → 28×28×6
        BN1
        Pool1:  AvgPool 2×2                 → 14×14×6
        Conv2:  6→16, kernel=5              → 10×10×16
        BN2
        Pool2:  AvgPool 2×2                 → 5×5×16
        FC1:    16*5*5 → 120
        BN3
        FC2:    120 → 84
        FC3:    84 → 10
        Dropout用于正则化
    """

    def __init__(self, num_classes=10, dropout_rate=0.5):
        super(LeNet5, self).__init__()

        # 卷积层组 + BatchNorm
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=6, kernel_size=5, padding=2)
        self.bn1 = nn.BatchNorm2d(6)
        self.conv2 = nn.Conv2d(in_channels=6, out_channels=16, kernel_size=5)
        self.bn2 = nn.BatchNorm2d(16)

        # 池化层
        self.pool = nn.AvgPool2d(kernel_size=2, stride=2)

        # 全连接层 + BatchNorm
        self.fc1 = nn.Linear(in_features=16 * 5 * 5, out_features=120)
        self.bn3 = nn.BatchNorm1d(120)
        self.fc2 = nn.Linear(in_features=120, out_features=84)
        self.fc3 = nn.Linear(in_features=84, out_features=num_classes)

        # Dropout
        self.dropout1 = nn.Dropout(p=dropout_rate)
        self.dropout2 = nn.Dropout(p=dropout_rate)

        # 权重初始化
        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d) or isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        # Conv1 + BN + ReLU + Pool
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        # Conv2 + BN + ReLU + Pool
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        # 展平
        x = x.view(x.size(0), -1)
        # FC1 + BN + ReLU + Dropout
        x = F.relu(self.bn3(self.fc1(x)))
        x = self.dropout1(x)
        # FC2 + ReLU + Dropout
        x = F.relu(self.fc2(x))
        x = self.dropout2(x)
        # FC3 (输出层)
        x = self.fc3(x)
        return x


class CNNModel:
    """CNN模型包装器，提供与baseline一致的train/evaluate接口"""

    def __init__(self, num_classes=10, learning_rate=0.001, batch_size=64,
                 epochs=20, device=None, dropout_rate=0.5):
        self.num_classes = num_classes
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.epochs = epochs
        self.dropout_rate = dropout_rate

        # 设备
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

        # 模型、优化器、损失函数
        self.model = LeNet5(num_classes=num_classes, dropout_rate=dropout_rate).to(self.device)
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.5, patience=3
        )

        self.training_time = None
        self.train_losses = []
        self.val_accuracies = []

    def train(self, train_loader, val_loader=None):
        """训练模型

        Args:
            train_loader: 训练数据DataLoader
            val_loader: 验证数据DataLoader (可选)
        """
        print(f"Training LeNet-5 CNN on {self.device}")
        print(f"  Epochs: {self.epochs}, Batch Size: {self.batch_size}, LR: {self.learning_rate}")
        print(f"  Dropout: {self.dropout_rate}")
        print("-" * 50)

        start_time = time.time()

        for epoch in range(1, self.epochs + 1):
            # 训练阶段
            self.model.train()
            running_loss = 0.0
            correct = 0
            total = 0

            for batch_idx, (images, labels) in enumerate(train_loader):
                images = images.to(self.device)
                labels = labels.to(self.device)

                # 前向传播
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)

                # 反向传播和优化
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

                running_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

            epoch_loss = running_loss / len(train_loader)
            epoch_acc = 100.0 * correct / total
            self.train_losses.append(epoch_loss)

            log_msg = f"Epoch [{epoch:2d}/{self.epochs}]  Loss: {epoch_loss:.4f}  Train Acc: {epoch_acc:.2f}%"

            # 验证阶段
            if val_loader is not None:
                val_acc = self._validate(val_loader)
                self.val_accuracies.append(val_acc)
                log_msg += f"  Val Acc: {val_acc:.2f}%"
                # 学习率调度
                self.scheduler.step(epoch_loss)

            print(log_msg)

        self.training_time = time.time() - start_time
        print("-" * 50)
        print(f"Training completed in {self.training_time:.2f}s")
        return self

    def _validate(self, val_loader):
        """验证模型"""
        self.model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(self.device)
                labels = labels.to(self.device)
                outputs = self.model(images)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        return 100.0 * correct / total

    def predict(self, X):
        """预测 (接受numpy数组，返回numpy数组)

        Args:
            X: numpy array of shape (N, 784) 或 (N, 1, 28, 28)
        Returns:
            numpy array of predictions
        """
        self.model.eval()
        if isinstance(X, np.ndarray):
            if X.ndim == 2 and X.shape[1] == 784:
                # 从扁平向量reshape
                X = X.reshape(-1, 1, 28, 28)
            elif X.ndim == 3:
                X = np.expand_dims(X, axis=1)

        # 转换为tensor
        if not isinstance(X, torch.Tensor):
            X = torch.from_numpy(X).float()

        X = X.to(self.device)

        with torch.no_grad():
            outputs = self.model(X)
            _, predicted = torch.max(outputs, 1)

        return predicted.cpu().numpy()

    def evaluate(self, val_loader_or_X, y_val=None):
        """评估模型（兼容两种模式）

        Args:
            val_loader_or_X: DataLoader 或 numpy array
            y_val: 如果第一个参数是numpy array，则需要提供标签
        Returns:
            评估结果字典
        """
        from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

        if isinstance(val_loader_or_X, torch.utils.data.DataLoader):
            # DataLoader模式
            y_true_list = []
            y_pred_list = []
            self.model.eval()
            with torch.no_grad():
                for images, labels in val_loader_or_X:
                    images = images.to(self.device)
                    outputs = self.model(images)
                    _, predicted = torch.max(outputs, 1)
                    y_true_list.extend(labels.cpu().numpy())
                    y_pred_list.extend(predicted.cpu().numpy())
            y_true = np.array(y_true_list)
            y_pred = np.array(y_pred_list)
        else:
            # numpy数组模式
            X_val = val_loader_or_X
            y_pred = self.predict(X_val)
            y_true = y_val

        acc = accuracy_score(y_true, y_pred)

        return {
            'accuracy': acc,
            'accuracy_pct': acc * 100,
            'classification_report': classification_report(y_true, y_pred),
            'confusion_matrix': confusion_matrix(y_true, y_pred),
            'n_samples': len(y_true)
        }

    def save(self, path):
        """保存模型权重"""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'epochs': self.epochs,
            'learning_rate': self.learning_rate,
            'batch_size': self.batch_size,
            'training_time': self.training_time,
            'train_losses': self.train_losses,
            'val_accuracies': self.val_accuracies,
        }, path)

    def load(self, path):
        """加载模型权重"""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Model loaded from {path}")
        return self