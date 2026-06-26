"""
LeNet-5 优化版卷积神经网络 — PyTorch 实现，支持 GPU 加速 (混合精度)

相对于原始版本的主要优化:
  1. ReLU + BatchNorm → 更快收敛，缓解梯度消失
  2. Dropout(0.5) → 正则化，防止过拟合
  3. ReduceLROnPlateau → 自适应学习率衰减
  4. EarlyStopping → 当验证集精度不再提升时提前终止
  5. 数据增强 (随机仿射变换) → 提升泛化能力
  6. 混合精度训练 (torch.cuda.amp) → 充分利用 GPU Tensor Cores，加速训练
"""

import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import contextlib

# AMP: 使用 torch.amp API (PyTorch >= 2.0, 兼容 2.6+) 避免弃用警告
import torch
from torch.amp import autocast as _autocast
from torch.amp import GradScaler as _GradScaler

def autocast(enabled=True):
    return _autocast(device_type='cuda', enabled=enabled)

def GradScalerFn(enabled=True):
    try:
        return _GradScaler('cuda', enabled=enabled)
    except (TypeError, RuntimeError):
        # fallback for older PyTorch
        return torch.cuda.amp.GradScaler(enabled=enabled)
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


class LeNet5(nn.Module):
    """
    LeNet-5 优化版网络结构

    输入: (N, 1, 28, 28)  灰度 MNIST 图像
    输出: (N, 10)         10 类 logits
    """

    def __init__(self, num_classes=10, dropout_rate=0.5):
        super(LeNet5, self).__init__()

        # C1: Conv 6@5×5 → BN → ReLU → 6@28×28 (padding=2 保持尺寸)
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=6, kernel_size=5, padding=2)
        self.bn1 = nn.BatchNorm2d(6)
        # S2: AvgPool 2×2 → 6@14×14
        self.pool1 = nn.AvgPool2d(kernel_size=2, stride=2)

        # C3: Conv 16@5×5 → BN → ReLU → 16@10×10
        self.conv2 = nn.Conv2d(in_channels=6, out_channels=16, kernel_size=5)
        self.bn2 = nn.BatchNorm2d(16)
        # S4: AvgPool 2×2 → 16@5×5
        self.pool2 = nn.AvgPool2d(kernel_size=2, stride=2)

        # C5: Conv 120@5×5 → BN → ReLU → 120@1×1
        self.conv3 = nn.Conv2d(in_channels=16, out_channels=120, kernel_size=5)
        self.bn3 = nn.BatchNorm2d(120)

        # F6: FC 120 → 84 → ReLU → Dropout
        self.fc1 = nn.Linear(in_features=120, out_features=84)
        self.dropout = nn.Dropout(p=dropout_rate)

        # Output: FC 84 → 10
        self.fc2 = nn.Linear(in_features=84, out_features=num_classes)

        # 权重初始化
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        # x: (N, 1, 28, 28)
        x = F.relu(self.bn1(self.conv1(x)))   # C1+BN+ReLU → (N, 6, 28, 28)
        x = self.pool1(x)                      # S2 → (N, 6, 14, 14)
        x = F.relu(self.bn2(self.conv2(x)))   # C3+BN+ReLU → (N, 16, 10, 10)
        x = self.pool2(x)                      # S4 → (N, 16, 5, 5)
        x = F.relu(self.bn3(self.conv3(x)))   # C5+BN+ReLU → (N, 120, 1, 1)
        x = x.view(x.size(0), -1)             # flatten → (N, 120)
        x = F.relu(self.fc1(x))               # F6+ReLU → (N, 84)
        x = self.dropout(x)                    # Dropout (仅训练时生效)
        x = self.fc2(x)                        # Output → (N, 10)
        return x


class EarlyStopping:
    """
    早停机制：当验证指标连续 patience 轮不再提升时停止训练
    """
    def __init__(self, patience=5, min_delta=1e-4, mode='max'):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.best_score = None
        self.counter = 0
        self.early_stop = False
        self.best_state = None

    def step(self, score, model):
        if self.best_score is None:
            self.best_score = score
            self.best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            return False

        if self.mode == 'max':
            improved = score > self.best_score + self.min_delta
        else:
            improved = score < self.best_score - self.min_delta

        if improved:
            self.best_score = score
            self.best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True

        return self.early_stop

    def restore_best(self, model):
        """恢复最佳权重"""
        model.load_state_dict(self.best_state)
        print(f"  已恢复最佳模型权重 (score={self.best_score:.4f})")


class PyTorchCNNModel:
    """
    LeNet-5 优化版 CNN 封装器
    支持 GPU 混合精度训练、数据增强、LR Scheduler、Early Stopping
    """

    def __init__(
        self,
        learning_rate=1e-3,
        batch_size=64,
        epochs=20,
        device=None,
        random_state=42,
        weight_decay=1e-4,
        lr_scheduler_factor=0.5,
        lr_scheduler_patience=3,
        early_stopping_patience=5,
        use_augmentation=True,
        use_mixed_precision=True,
    ):
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.epochs = epochs
        self.random_state = random_state
        self.weight_decay = weight_decay
        self.lr_scheduler_factor = lr_scheduler_factor
        self.lr_scheduler_patience = lr_scheduler_patience
        self.early_stopping_patience = early_stopping_patience
        self.use_augmentation = use_augmentation
        self.use_mixed_precision = use_mixed_precision

        # 自动选择设备 (GPU > CPU)
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        # 是否启用混合精度 (仅在 CUDA 下生效)
        self.amp_enabled = self.use_mixed_precision and (self.device.type == 'cuda')

        self.model = None
        self.optimizer = None
        self.scheduler = None
        self.scaler = None
        self.criterion = nn.CrossEntropyLoss()
        self.training_time = None
        self.train_losses = []
        self.val_accuracies = []
        self.stopped_epoch = None

        if self.amp_enabled:
            print(f"[AMP] 混合精度训练已启用")
        print(f"Using device: {self.device}")

    def _build_model(self):
        """构建 LeNet-5 模型并移至目标设备"""
        torch.manual_seed(self.random_state)
        model = LeNet5(num_classes=10, dropout_rate=0.5).to(self.device)
        optimizer = optim.Adam(
            model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='max',
            factor=self.lr_scheduler_factor,
            patience=self.lr_scheduler_patience,
            min_lr=1e-6,
        )
        # GradScaler: amp_enabled=True 时启用混合精度缩放，False 时为 no-op
        # GradScaler: amp_enabled=True 时启用混合精度缩放，False 时为 no-op
        scaler = GradScalerFn(enabled=self.amp_enabled)
        return model, optimizer, scheduler, scaler

    def _apply_augmentation(self, x):
        """
        数据增强：随机平移 (±2 pixel)

        Args:
            x: Tensor shape (N, 1, 28, 28), 值域 [0,1]

        Returns:
            增强后的 Tensor
        """
        if not self.use_augmentation:
            return x

        # 使用 torchvision 的随机仿射变换
        # 为了避免引入 torchvision 依赖，手动实现简单的随机平移/旋转
        # 这里使用 affline_grid + grid_sample
        theta = torch.zeros(x.size(0), 2, 3, device=x.device)
        theta[:, 0, 0] = 1.0
        theta[:, 1, 1] = 1.0

        # 随机平移 [-2, 2] pixels
        dx = torch.empty(x.size(0), 1, device=x.device).uniform_(-2.0, 2.0) / 14.0
        dy = torch.empty(x.size(0), 1, device=x.device).uniform_(-2.0, 2.0) / 14.0
        theta[:, 0, 2] = dx.squeeze()
        theta[:, 1, 2] = dy.squeeze()

        grid = F.affine_grid(theta, x.size(), align_corners=False)
        x_aug = F.grid_sample(x, grid, align_corners=False)

        # 混合原图和增强图 (50% 概率)
        mask = torch.rand(x.size(0), 1, 1, 1, device=x.device) < 0.5
        x = torch.where(mask, x_aug, x)

        return x

    def train(self, X_train, y_train, X_val=None, y_val=None):
        """
        训练 LeNet-5 优化版模型

        Args:
            X_train: shape (N, 784) 训练特征
            y_train: shape (N,)     训练标签
            X_val:   shape (M, 784) 验证特征
            y_val:   shape (M,)     验证标签
        """
        # 构建模型
        self.model, self.optimizer, self.scheduler, self.scaler = self._build_model()
        self.train_losses = []
        self.val_accuracies = []
        self.stopped_epoch = None

        # 将数据 reshape 为 (N, 1, 28, 28) 并转为 Tensor
        X_train_tensor = torch.tensor(
            X_train.reshape(-1, 1, 28, 28), dtype=torch.float32
        )
        y_train_tensor = torch.tensor(y_train, dtype=torch.long)

        train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
        train_loader = DataLoader(
            train_dataset, batch_size=self.batch_size, shuffle=True,
            num_workers=2, pin_memory=True
        )

        # 验证集 (可选)
        val_loader = None
        if X_val is not None and y_val is not None:
            X_val_tensor = torch.tensor(
                X_val.reshape(-1, 1, 28, 28), dtype=torch.float32
            )
            y_val_tensor = torch.tensor(y_val, dtype=torch.long)
            val_dataset = TensorDataset(X_val_tensor, y_val_tensor)
            val_loader = DataLoader(
                val_dataset, batch_size=self.batch_size, shuffle=False,
                num_workers=2, pin_memory=True
            )

        print(f"Training LeNet-5 (optimized) on {self.device} ...")
        print(f"  Epochs: {self.epochs}, Batch size: {self.batch_size}, LR: {self.learning_rate}")
        print(f"  Weight decay: {self.weight_decay}")
        print(f"  Data augmentation: {self.use_augmentation}")
        print(f"  Mixed precision: {self.amp_enabled}")
        print(f"  Early stopping patience: {self.early_stopping_patience}")
        print(f"  Train samples: {len(X_train)}")
        if X_val is not None:
            print(f"  Val samples:   {len(X_val)}")
        print()

        # 早停
        early_stopper = EarlyStopping(
            patience=self.early_stopping_patience,
            mode='max'
        )

        start = time.time()

        for epoch in range(1, self.epochs + 1):
            # --- 训练阶段 ---
            self.model.train()
            epoch_loss = 0.0
            num_batches = 0

            for batch_X, batch_y in train_loader:
                batch_X = batch_X.to(self.device, non_blocking=True)
                batch_y = batch_y.to(self.device, non_blocking=True)

                # 数据增强
                if self.use_augmentation:
                    batch_X = self._apply_augmentation(batch_X)

                self.optimizer.zero_grad()

                # 混合精度前向 + 反向
                with autocast(enabled=self.amp_enabled):
                    outputs = self.model(batch_X)
                    loss = self.criterion(outputs, batch_y)

                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()

                epoch_loss += loss.item()
                num_batches += 1

            avg_loss = epoch_loss / num_batches
            self.train_losses.append(avg_loss)

            # --- 验证阶段 ---
            val_acc = 0.0
            if val_loader is not None:
                self.model.eval()
                correct = 0
                total = 0
                with torch.no_grad(), autocast(enabled=self.amp_enabled):
                    for batch_X, batch_y in val_loader:
                        batch_X = batch_X.to(self.device, non_blocking=True)
                        batch_y = batch_y.to(self.device, non_blocking=True)
                        outputs = self.model(batch_X)
                        _, predicted = torch.max(outputs, 1)
                        total += batch_y.size(0)
                        correct += (predicted == batch_y).sum().item()
                val_acc = 100.0 * correct / total
                self.val_accuracies.append(val_acc)

                # LR Scheduler (基于验证准确率)
                self.scheduler.step(val_acc / 100.0)

                print(
                    f"  Epoch {epoch:2d}/{self.epochs}  |  "
                    f"Loss: {avg_loss:.4f}  |  "
                    f"Val Acc: {val_acc:.2f}%"
                )

                # Early Stopping
                if early_stopper.step(val_acc / 100.0, self.model):
                    self.stopped_epoch = epoch
                    print(f"  ⏹ Early stopping triggered at epoch {epoch}")
                    early_stopper.restore_best(self.model)
                    break
            else:
                print(
                    f"  Epoch {epoch:2d}/{self.epochs}  |  "
                    f"Loss: {avg_loss:.4f}"
                )

        if self.stopped_epoch is None:
            self.stopped_epoch = self.epochs

        self.training_time = time.time() - start
        print(f"\nTraining completed in {self.training_time:.2f}s")
        print(f"  Total epochs trained: {self.stopped_epoch}")
        if val_loader is not None and len(self.val_accuracies) > 0:
            print(f"  Best validation accuracy: {max(self.val_accuracies):.2f}%")
        return self

    def predict(self, X, batch_size=None):
        """
        预测

        Args:
            X: shape (N, 784) 特征
            batch_size: 预测时的批大小 (默认使用训练时的 batch_size)

        Returns:
            numpy array of predicted labels
        """
        self.model.eval()
        batch_size = batch_size or self.batch_size

        X_tensor = torch.tensor(
            X.reshape(-1, 1, 28, 28), dtype=torch.float32
        )

        dataset = TensorDataset(X_tensor)
        loader = DataLoader(
            dataset, batch_size=batch_size, shuffle=False,
            num_workers=2, pin_memory=True
        )

        all_preds = []
        with torch.no_grad(), autocast(enabled=self.amp_enabled):
            for (batch_X,) in loader:
                batch_X = batch_X.to(self.device, non_blocking=True)
                outputs = self.model(batch_X)
                _, predicted = torch.max(outputs, 1)
                all_preds.append(predicted.cpu().numpy())

        return np.concatenate(all_preds)

    def predict_proba(self, X, batch_size=None):
        """
        预测类别概率

        Args:
            X: shape (N, 784) 特征
            batch_size: 预测时的批大小

        Returns:
            numpy array of shape (N, 10) with class probabilities
        """
        self.model.eval()
        batch_size = batch_size or self.batch_size

        X_tensor = torch.tensor(
            X.reshape(-1, 1, 28, 28), dtype=torch.float32
        )

        dataset = TensorDataset(X_tensor)
        loader = DataLoader(
            dataset, batch_size=batch_size, shuffle=False,
            num_workers=2, pin_memory=True
        )

        all_probs = []
        with torch.no_grad(), autocast(enabled=self.amp_enabled):
            for (batch_X,) in loader:
                batch_X = batch_X.to(self.device, non_blocking=True)
                outputs = self.model(batch_X)
                probs = F.softmax(outputs, dim=1)
                all_probs.append(probs.cpu().numpy())

        return np.concatenate(all_probs)

    def evaluate(self, X_val, y_val):
        """
        评估模型

        Args:
            X_val: shape (M, 784)
            y_val: shape (M,)

        Returns:
            dict with accuracy, classification_report, confusion_matrix
        """
        y_pred = self.predict(X_val)
        acc = accuracy_score(y_val, y_pred)

        return {
            'accuracy': acc,
            'accuracy_pct': acc * 100,
            'classification_report': classification_report(y_val, y_pred, digits=4),
            'confusion_matrix': confusion_matrix(y_val, y_pred),
            'n_samples': len(y_val),
        }