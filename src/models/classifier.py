"""分类器模型 — 支持 RandomForest (baseline) 和 CNN (GPU 加速)"""

import os
import time
import pickle
import contextlib
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


# ====================================================================
# Random Forest Baseline (保持不变)
# ====================================================================

class RandomForestClassifierModel:
    """随机森林分类器 (baseline)"""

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


# ====================================================================
# CNN 模型 (基于 PyTorch + GPU 加速)
# ====================================================================

class CNNMnist(nn.Module):
    """
    轻量级 CNN 用于 MNIST 手写数字识别

    结构:
      Conv1(1→32, 3×3) → BN → ReLU → MaxPool(2×2)
      Conv2(32→64, 3×3) → BN → ReLU → MaxPool(2×2)
      Dropout(0.25)
      FC1(64×7×7 → 384) → BN → ReLU → Dropout(0.5)
      FC2(384 → 10)

    参数量: ~1.23M
    """

    def __init__(self, num_classes=10):
        super(CNNMnist, self).__init__()

        self.features = nn.Sequential(
            # Conv1: 1 → 32, 3×3, padding=1
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),   # 28→14

            # Conv2: 32 → 64, 3×3, padding=1
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),   # 14→7

            nn.Dropout2d(0.25),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 384),
            nn.BatchNorm1d(384),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(384, num_classes),
        )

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
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


class CNNMnistModel:
    """
    CNN 分类器封装，支持 GPU (CUDA) 加速训练与推理

    超参数:
        lr: 学习率 (默认 0.001)
        batch_size: 批次大小 (默认 128)
        epochs: 训练轮数 (默认 20)
        weight_decay: L2 正则化系数 (默认 1e-4)
        use_amp: 是否使用自动混合精度训练 (默认 True)
        use_compile: 是否使用 torch.compile 编译模型 (默认 True)
        gradient_clip: 梯度裁剪最大值 (默认 5.0)
        early_stopping_patience: 早停耐心值 (默认 5)，None 表示不启用
    """

    def __init__(self, lr=0.001, batch_size=128, epochs=20,
                 weight_decay=1e-4, device=None,
                 use_amp=True, use_compile=True,
                 gradient_clip=5.0,
                 early_stopping_patience=5):
        self.lr = lr
        self.batch_size = batch_size
        self.epochs = epochs
        self.weight_decay = weight_decay
        self.use_amp = use_amp and torch.cuda.is_available()
        self.use_compile = use_compile
        self.gradient_clip = gradient_clip
        self.early_stopping_patience = early_stopping_patience
        self.best_model_path = None

        # 设备选择: CUDA > MPS > CPU
        if device is None:
            if torch.cuda.is_available():
                self.device = torch.device('cuda')
            elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                self.device = torch.device('mps')
            else:
                self.device = torch.device('cpu')
        else:
            self.device = torch.device(device)

        self.model = CNNMnist(num_classes=10).to(self.device)

        # torch.compile 优化模型执行
        if self.use_compile and hasattr(torch, 'compile'):
            try:
                self.model = torch.compile(self.model)
                print(f"  [INFO] Model compiled with torch.compile")
            except Exception as e:
                print(f"  [WARN] torch.compile failed: {e}")
                self.use_compile = False

        self.criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
        self.optimizer = None

        # 兼容的 AMP 设置（适用于新旧 PyTorch 版本）
        if self.use_amp and torch.cuda.is_available():
            self._amp_autocast = torch.amp.autocast(device_type='cuda')
            try:
                self.scaler = torch.amp.GradScaler('cuda', enabled=True)
            except TypeError:
                self.scaler = torch.cuda.amp.GradScaler(enabled=True)
        else:
            self._amp_autocast = contextlib.nullcontext()
            self.scaler = None

        self.training_time = None
        self.history = {'train_loss': [], 'train_acc': [], 'val_acc': []}

    def _training_autocast(self):
        """获取 AMP autocast 上下文管理器"""
        if self.use_amp and torch.cuda.is_available():
            return torch.amp.autocast(device_type='cuda')
        return contextlib.nullcontext()

    def _count_parameters(self):
        """统计可训练参数量"""
        return sum(p.numel() for p in self.model.parameters() if p.requires_grad)

    def save_checkpoint(self, path):
        """保存模型检查点"""
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else '.', exist_ok=True)
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict() if self.optimizer else None,
            'history': self.history,
            'config': {
                'lr': self.lr,
                'batch_size': self.batch_size,
                'epochs': self.epochs,
                'weight_decay': self.weight_decay,
            }
        }, path)
        self.best_model_path = path

    def load_checkpoint(self, path):
        """加载模型检查点"""
        checkpoint = torch.load(path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.history = checkpoint.get('history', self.history)
        print(f"  [INFO] Loaded checkpoint from {path}")
        return self

    def train(self, train_loader, val_loader=None):
        """
        训练 CNN 模型（支持 AMP + 梯度裁剪 + 早停）

        Args:
            train_loader: PyTorch DataLoader (训练集)
            val_loader: PyTorch DataLoader (验证集，可选)
        """
        device = self.device
        model = self.model
        model.train()

        self.optimizer = optim.AdamW(
            model.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay
        )

        # 余弦退火学习率调度（带 warmup）
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=self.epochs
        )

        amp_status = "ON" if self.use_amp else "OFF"
        compile_status = "ON" if self.use_compile else "OFF"

        print(f"\n{'='*50}")
        print(f"CNN Training (PyTorch + {device})")
        print(f"{'='*50}")
        print(f"Model params: {self._count_parameters():,}")
        print(f"Device: {device}")
        print(f"AMP: {amp_status}, Compile: {compile_status}")
        print(f"Epochs: {self.epochs}, Batch: {self.batch_size}, LR: {self.lr}")
        if self.early_stopping_patience:
            print(f"Early stopping patience: {self.early_stopping_patience}")
        print(f"{'='*50}\n")

        start = time.time()
        best_val_acc = 0.0
        best_epoch = 0
        patience_counter = 0

        for epoch in range(1, self.epochs + 1):
            # ---- 训练阶段 ----
            model.train()
            running_loss = 0.0
            correct = 0
            total = 0

            for images, labels in train_loader:
                images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)

                self.optimizer.zero_grad()

                # 混合精度前向传播
                with self._training_autocast():
                    outputs = model(images)
                    loss = self.criterion(outputs, labels)

                # 反向传播（支持 AMP 梯度缩放）
                if self.scaler is not None:
                    self.scaler.scale(loss).backward()
                else:
                    loss.backward()

                # 梯度裁剪（防止梯度爆炸）
                if self.gradient_clip is not None:
                    if self.scaler is not None:
                        self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), self.gradient_clip
                    )

                # 优化器更新
                if self.scaler is not None:
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    self.optimizer.step()

                running_loss += loss.item() * images.size(0)
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()

            train_loss = running_loss / total
            train_acc = correct / total
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)

            # ---- 验证阶段 ----
            if val_loader is not None:
                val_acc = self._validate(val_loader)
                self.history['val_acc'].append(val_acc)

                # 保存最佳模型
                if val_acc > best_val_acc:
                    best_val_acc = val_acc
                    best_epoch = epoch
                    patience_counter = 0
                    # 保存检查点
                    checkpoint_dir = os.path.join(
                        os.path.dirname(os.path.dirname(__file__)), 'checkpoints'
                    )
                    os.makedirs(checkpoint_dir, exist_ok=True)
                    checkpoint_path = os.path.join(checkpoint_dir, 'best_model.pth')
                    self.save_checkpoint(checkpoint_path)
                else:
                    patience_counter += 1

                print(f"Epoch [{epoch:2d}/{self.epochs}] "
                      f"Loss: {train_loss:.4f} | "
                      f"Train Acc: {train_acc:.4f} | "
                      f"Val Acc: {val_acc:.4f} | "
                      f"LR: {scheduler.get_last_lr()[0]:.2e}")

                # 早停检查
                if (self.early_stopping_patience is not None
                        and patience_counter >= self.early_stopping_patience):
                    print(f"\n  [Early stopping] Val acc did not improve for "
                          f"{self.early_stopping_patience} epochs. "
                          f"Best: {best_val_acc:.4f} @ epoch {best_epoch}")
                    break
            else:
                print(f"Epoch [{epoch:2d}/{self.epochs}] "
                      f"Loss: {train_loss:.4f} | "
                      f"Train Acc: {train_acc:.4f} | "
                      f"LR: {scheduler.get_last_lr()[0]:.2e}")

            scheduler.step()

        # 加载最佳模型权重
        if self.best_model_path and os.path.exists(self.best_model_path):
            self.load_checkpoint(self.best_model_path)

        self.training_time = time.time() - start
        print(f"\nTraining completed in {self.training_time:.2f}s")
        if val_loader is not None:
            print(f"Best validation accuracy: {best_val_acc:.4f} ({best_val_acc*100:.2f}%)"
                  f" @ epoch {best_epoch}")

        return self

    def _validate(self, val_loader):
        """验证集评估（支持 AMP 推理）"""
        model = self.model
        model.eval()
        correct = 0
        total = 0

        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(self.device, non_blocking=True), labels.to(self.device, non_blocking=True)
                with self._training_autocast():
                    outputs = model(images)
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()

        return correct / total

    def predict(self, X):
        """
        对 numpy 数组进行预测

        Args:
            X: numpy array, shape (N, 784) 或 (N, 1, 28, 28)

        Returns:
            y_pred: numpy array, shape (N,)
        """
        model = self.model
        model.eval()

        # 自动 reshape
        if X.ndim == 2:
            X = X.reshape(-1, 1, 28, 28)

        X_tensor = torch.from_numpy(X.astype(np.float32)).to(self.device)

        with torch.no_grad(), self._training_autocast():
            outputs = model(X_tensor)
            _, predicted = outputs.max(1)

        return predicted.cpu().numpy()

    def evaluate(self, X_val, y_val):
        """
        评估模型 (兼容 sklearn 接口)

        Args:
            X_val: numpy array, shape (N, 784)
            y_val: numpy array, shape (N,)

        Returns:
            dict: 包含 accuracy, classification_report, confusion_matrix 等
        """
        y_pred = self.predict(X_val)
        acc = accuracy_score(y_val, y_pred)

        return {
            'accuracy': acc,
            'accuracy_pct': acc * 100,
            'classification_report': classification_report(y_val, y_pred),
            'confusion_matrix': confusion_matrix(y_val, y_pred),
            'n_samples': len(y_val)
        }


__all__ = ['RandomForestClassifierModel', 'CNNMnistModel', 'CNNMnist']