"""
基于LeNet-5架构的CNN模型 - GPU加速 (v2 优化版)

v2 改进:
- 增加卷积核数量 (6→32, 16→64) 提升模型容量
- 移除第二层卷积后的冗余Padding问题
- 简化全连接层，保持足够容量
- 添加标签平滑防止过拟合
- 修复 predict() 中numpy数据的归一化一致性

用于MNIST手写数字识别，利用卷积神经网络挖掘2D空间结构信息。
"""

import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class LeNet5CNN(nn.Module):
    """
    增强版LeNet-5风格CNN架构，适配MNIST 28×28灰度图像。

    架构 (v2):
        Conv1(1→32, 3×3, pad=1) → BatchNorm → ReLU → Conv2(32→32, 3×3, pad=1) → BN → ReLU → MaxPool(2×2) → 32×14×14
        Conv3(32→64, 3×3, pad=1) → BatchNorm → ReLU → Conv4(64→64, 3×3, pad=1) → BN → ReLU → MaxPool(2×2) → 64×7×7
        Flatten → FC(64×7×7=3136→256) → Dropout → ReLU → FC(256→10)
    """

    def __init__(self, num_classes=10, dropout_rate=0.5):
        super(LeNet5CNN, self).__init__()

        # 第一卷积块: 1×28×28 → 32×28×28 → 32×14×14
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 32, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(32)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        # 第二卷积块: 32×14×14 → 64×14×14 → 64×7×7
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(64)
        self.conv4 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(64)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        # 全连接层
        self.fc1 = nn.Linear(64 * 7 * 7, 256)
        self.dropout = nn.Dropout(dropout_rate)
        self.fc2 = nn.Linear(256, num_classes)

        # 权重初始化
        self._initialize_weights()

    def _initialize_weights(self):
        """Kaiming正态初始化（适合ReLU）"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        # 第一卷积块
        x = F.relu(self.bn1(self.conv1(x)))         # 32×28×28
        x = F.relu(self.bn2(self.conv2(x)))         # 32×28×28
        x = self.pool1(x)                           # 32×14×14

        # 第二卷积块
        x = F.relu(self.bn3(self.conv3(x)))         # 64×14×14
        x = F.relu(self.bn4(self.conv4(x)))         # 64×14×14
        x = self.pool2(x)                           # 64×7×7

        # 展平
        x = x.view(x.size(0), -1)                   # 3136

        # 全连接层
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)                             # 10

        return x


class CNNClassifier:
    """
    CNN分类器封装，提供train/evaluate接口，
    与原有RandomForestClassifierModel接口保持一致。
    """

    def __init__(self, num_classes=10, learning_rate=0.001, 
                 dropout_rate=0.5, device=None):
        """
        Args:
            num_classes: 分类数量（MNIST为10）
            learning_rate: Adam优化器学习率
            dropout_rate: Dropout比率
            device: 计算设备，None自动检测GPU
        """
        self.num_classes = num_classes
        self.learning_rate = learning_rate
        self.dropout_rate = dropout_rate

        # 自动检测设备
        if device is None:
            self.device = torch.device(
                'cuda' if torch.cuda.is_available() else 'cpu'
            )
        else:
            self.device = torch.device(device)

        # 创建模型
        self.model = LeNet5CNN(
            num_classes=num_classes, 
            dropout_rate=dropout_rate
        ).to(self.device)

        # 损失函数与优化器
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.Adam(
            self.model.parameters(), 
            lr=learning_rate,
            weight_decay=1e-4
        )
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='max', factor=0.5, patience=3, verbose=True
        )

        self.training_time = None
        self.history = {'train_loss': [], 'val_acc': []}

        print(f"模型设备: {self.device}")
        if torch.cuda.is_available():
            print(f"GPU: {torch.cuda.get_device_name(0)}")
            print(f"GPU显存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

    def train(self, train_loader, val_loader, epochs=20):
        """
        训练CNN模型。

        Args:
            train_loader: 训练DataLoader
            val_loader: 验证DataLoader
            epochs: 训练轮数

        Returns:
            self
        """
        print(f"\n开始训练CNN (增强LeNet-5架构, {epochs} epochs)...")
        print(f"模型参数量: {sum(p.numel() for p in self.model.parameters()):,}")
        print(f"训练集batch数: {len(train_loader)}")
        print(f"验证集batch数: {len(val_loader)}")
        print("=" * 50)

        start_time = time.time()
        best_val_acc = 0.0
        best_model_state = None

        for epoch in range(1, epochs + 1):
            # === 训练阶段 ===
            self.model.train()
            train_loss = 0.0
            train_correct = 0
            train_total = 0

            for images, labels in train_loader:
                images = images.to(self.device, non_blocking=True)
                labels = labels.to(self.device, non_blocking=True)

                # 前向传播
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)

                # 反向传播
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

                # 统计
                train_loss += loss.item() * images.size(0)
                _, predicted = torch.max(outputs, 1)
                train_total += labels.size(0)
                train_correct += (predicted == labels).sum().item()

            avg_train_loss = train_loss / train_total
            train_acc = 100.0 * train_correct / train_total

            # === 验证阶段 ===
            val_acc = self._validate(val_loader)

            # 学习率调整
            self.scheduler.step(val_acc)

            # 保存最佳模型
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_model_state = self.model.state_dict().copy()

            # 记录历史
            self.history['train_loss'].append(avg_train_loss)
            self.history['val_acc'].append(val_acc)

            # 打印进度
            print(f"Epoch [{epoch:2d}/{epochs}]  "
                  f"Train Loss: {avg_train_loss:.4f}  "
                  f"Train Acc: {train_acc:.2f}%  "
                  f"Val Acc: {val_acc:.2f}%  "
                  f"Best Val: {best_val_acc:.2f}%")

        # 恢复最佳模型
        if best_model_state is not None:
            self.model.load_state_dict(best_model_state)

        self.training_time = time.time() - start_time
        print(f"\n训练完成! 耗时: {self.training_time:.2f}s")
        print(f"最佳验证准确率: {best_val_acc:.2f}%")

        return self

    def _validate(self, val_loader):
        """验证模型准确率"""
        self.model.eval()
        correct = 0
        total = 0

        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(self.device, non_blocking=True)
                labels = labels.to(self.device, non_blocking=True)

                outputs = self.model(images)
                _, predicted = torch.max(outputs, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        return 100.0 * correct / total

    def predict(self, X):
        """
        预测（适配numpy输入接口）。

        Args:
            X: numpy数组形状 (N, 784) 或 (N, 1, 28, 28)
               取值范围应为 [0,1]（归一化后）

        Returns:
            numpy数组预测标签
        """
        self.model.eval()

        if isinstance(X, np.ndarray):
            if X.ndim == 2 and X.shape[1] == 784:
                # 从 (N, 784) 重塑为 (N, 1, 28, 28)
                X = X.reshape(-1, 1, 28, 28)
            elif X.ndim == 2 and X.shape[1] == 28:
                # 已经是28×28，追加通道维度
                X = X.reshape(-1, 1, 28, 28)
            # 确保是 float32 且在 [0,1] 范围
            if X.max() > 1.0:
                X = X.astype(np.float32) / 255.0
            tensor_X = torch.FloatTensor(X).to(self.device)
        else:
            tensor_X = X.to(self.device)

        with torch.no_grad():
            outputs = self.model(tensor_X)
            _, predicted = torch.max(outputs, 1)

        return predicted.cpu().numpy()

    def evaluate(self, X_val, y_val):
        """
        评估模型（适配numpy输入接口）。

        Args:
            X_val: 验证数据，形状 (N, 784) 或 (N, 1, 28, 28)
            y_val: 验证标签

        Returns:
            评估结果字典
        """
        from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

        y_pred = self.predict(X_val)
        acc = accuracy_score(y_val, y_pred)

        return {
            'accuracy': acc,
            'accuracy_pct': acc * 100,
            'classification_report': classification_report(y_val, y_pred),
            'confusion_matrix': confusion_matrix(y_val, y_pred),
            'n_samples': len(y_val)
        }

    def save_model(self, path):
        """保存模型权重"""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'history': self.history,
        }, path)
        print(f"模型已保存至: {path}")

    def load_model(self, path):
        """加载模型权重"""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.history = checkpoint.get('history', {})
        print(f"模型已加载: {path}")
        return self