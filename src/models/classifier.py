"""
CNN classifier for MNIST digit recognition with ResNet + SE blocks.
Architecture: ResNet-style backbone with Squeeze-and-Excitation
channel attention, label smoothing, Mixup, TTA, and warmup scheduler.

Key improvements over LeNet-5 baseline:
  - Residual connections (solve vanishing gradients in deep nets)
  - SE channel attention (adaptively recalibrate channel-wise features)
  - Label smoothing (reduce overfitting)
  - Mixup regularization (virtual feature augmentation)
  - Test-Time Augmentation (TTA) for more robust inference
  - Learning rate warmup + cosine annealing
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.transforms.functional import rotate as tf_rotate
import time
import numpy as np
import math
from torch.optim.lr_scheduler import _LRScheduler


# ============================================================================
# Squeeze-and-Excitation (SE) block
# ============================================================================
class SELayer(nn.Module):
    """
    Squeeze-and-Excitation channel attention block.
    Adaptively recalibrates channel-wise feature responses by explicitly
    modelling interdependencies between channels.

    Args:
        channels: Number of input/output channels.
        reduction: Channel reduction ratio (default: 4).
    """
    def __init__(self, channels, reduction=4):
        super().__init__()
        reduced = max(channels // reduction, 4)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, reduced, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(reduced, channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        scale = self.fc(x)
        return x * scale


# ============================================================================
# Basic ResNet block with SE
# ============================================================================
class BasicBlockSE(nn.Module):
    """
    ResNet basic building block with SE attention.

    Architecture:
        Input
          ├─ Conv3×3 → BN → ReLU → Conv3×3 → BN → SE → + ──→ ReLU
          └─ (shortcut: identity or 1×1 conv) ──────────┘

    Args:
        in_channels: Number of input channels.
        out_channels: Number of output channels.
        stride: Stride of the first convolution (default: 1).
        se_ratio: SE reduction ratio (default: 4).
        dropout_rate: Dropout after SE (default: 0.0).
    """
    def __init__(self, in_channels, out_channels, stride=1, se_ratio=4,
                 dropout_rate=0.0):
        super().__init__()

        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3,
                               stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3,
                               stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.se = SELayer(out_channels, reduction=se_ratio)
        self.dropout = nn.Dropout2d(dropout_rate) if dropout_rate > 0 else None

        # Shortcut connection
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1,
                          stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x):
        residual = self.shortcut(x)

        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        out = self.se(out)

        if self.dropout is not None:
            out = self.dropout(out)

        out += residual
        out = F.relu(out, inplace=True)
        return out


# ============================================================================
# ResNet-SE backbone for MNIST
# ============================================================================
class ResNetSEMNIST(nn.Module):
    """
    ResNet with Squeeze-and-Excitation for MNIST (28×28 grayscale).

    Architecture (parameter count ~1.5M):
        Input (1×28×28)
        ↓
        Conv1: 1→C, 3×3, stride=1, BN, ReLU
        ↓
        Layer1: [BasicBlockSE(C→C)] × N1, stride=1
        ↓
        Layer2: [BasicBlockSE(C→2C)] × N2, stride=2
        ↓
        Layer3: [BasicBlockSE(2C→4C)] × N3, stride=2
        ↓
        AdaptiveAvgPool2d(1) → Flatten → Dropout → FC(4C, 10)

    Args:
        base_channels: Initial feature channels (C).
        block_counts: Number of blocks in each layer [N1, N2, N3].
        se_ratio: SE reduction ratio.
        dropout_rate: Dropout rate before the final FC layer.
    """
    def __init__(self, base_channels=32, block_counts=(4, 4, 4),
                 se_ratio=4, dropout_rate=0.3):
        super().__init__()

        self.base_channels = base_channels
        curr_channels = base_channels

        # Initial convolution
        self.conv1 = nn.Conv2d(1, curr_channels, kernel_size=3,
                               stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(curr_channels)

        # Residual layers with SE
        self.layer1 = self._make_layer(curr_channels, curr_channels,
                                       block_counts[0], stride=1,
                                       se_ratio=se_ratio)
        curr_channels *= 2

        self.layer2 = self._make_layer(curr_channels // 2, curr_channels,
                                       block_counts[1], stride=2,
                                       se_ratio=se_ratio)
        curr_channels *= 2

        self.layer3 = self._make_layer(curr_channels // 2, curr_channels,
                                       block_counts[2], stride=2,
                                       se_ratio=se_ratio)

        # Global pooling + classifier
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout_rate)
        self.fc = nn.Linear(curr_channels, 10)

        self._init_weights()

    def _make_layer(self, in_channels, out_channels, num_blocks, stride,
                    se_ratio=4):
        layers = []
        # First block may downsample
        layers.append(
            BasicBlockSE(in_channels, out_channels, stride=stride,
                         se_ratio=se_ratio)
        )
        # Remaining blocks maintain spatial size
        for _ in range(1, num_blocks):
            layers.append(
                BasicBlockSE(out_channels, out_channels, stride=1,
                             se_ratio=se_ratio)
            )
        return nn.Sequential(*layers)

    def _init_weights(self):
        """Initialize weights using He/Kaiming initialization."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out',
                                        nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out',
                                        nonlinearity='relu')
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        # Initial conv
        x = F.relu(self.bn1(self.conv1(x)), inplace=True)

        # Residual stages
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)

        # Global pooling + classifier
        x = self.gap(x)
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        x = self.fc(x)
        return x


# ============================================================================
# Label Smoothing Loss
# ============================================================================
class LabelSmoothingLoss(nn.Module):
    """
    Cross-entropy loss with label smoothing.

    Instead of one-hot targets, we use smoothed targets:
        target_smoothed = (1 - smoothing) * one_hot + smoothing / num_classes

    This reduces overfitting and improves calibration.

    Args:
        num_classes: Number of output classes (default: 10).
        smoothing: Smoothing coefficient (default: 0.1). 0 = standard CE.
    """
    def __init__(self, num_classes=10, smoothing=0.1):
        super().__init__()
        self.num_classes = num_classes
        self.smoothing = smoothing
        self.confidence = 1.0 - smoothing

    def forward(self, pred, target):
        # pred: (N, num_classes) logits
        # target: (N,) class indices
        log_probs = F.log_softmax(pred, dim=-1)

        # Create smoothed targets
        with torch.no_grad():
            smooth_target = torch.zeros_like(log_probs)
            smooth_target.fill_(self.smoothing / (self.num_classes - 1))
            smooth_target.scatter_(1, target.unsqueeze(1), self.confidence)

        loss = (-smooth_target * log_probs).sum(dim=-1).mean()
        return loss


# ============================================================================
# Mixup Utilities
# ============================================================================
def mixup_data(x, y, alpha=0.2):
    """
    Mixup augmentation: creates virtual training examples by linearly
    interpolating pairs of samples and their labels.

    Args:
        x: Input batch (N, C, H, W).
        y: Labels (N,).
        alpha: Beta distribution parameter.

    Returns:
        mixed_x, y_a, y_b, lam
    """
    if alpha <= 0:
        return x, y, y, torch.ones(x.size(0), device=x.device)

    lam = np.random.beta(alpha, alpha)
    batch_size = x.size(0)
    index = torch.randperm(batch_size, device=x.device)

    mixed_x = lam * x + (1 - lam) * x[index]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam


def mixup_criterion(criterion, pred, y_a, y_b, lam):
    """
    Mixup loss: weighted combination of losses from both original and
    permuted labels.
    """
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


# ============================================================================
# Warmup + Cosine Annealing LR Scheduler
# ============================================================================
class WarmupCosineLR(_LRScheduler):
    """
    Linear warmup followed by cosine annealing.

    Learning rate schedule:
        0 → warmup_lr  (linear)     for step < warmup_steps
        warmup_lr → min_lr (cosine)  for step >= warmup_steps

    Args:
        optimizer: Wrapped optimizer.
        warmup_epochs: Number of warmup epochs.
        total_epochs: Total training epochs.
        min_lr: Minimum learning rate after cosine decay.
        steps_per_epoch: Number of batches per epoch.
    """
    def __init__(self, optimizer, warmup_epochs=5, total_epochs=80,
                 min_lr=1e-6, steps_per_epoch=1):
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.min_lr = min_lr
        self.steps_per_epoch = steps_per_epoch
        self.warmup_steps = warmup_epochs * steps_per_epoch
        self.total_steps = total_epochs * steps_per_epoch
        super().__init__(optimizer)

    def get_lr(self):
        step = self.last_epoch

        if step < self.warmup_steps:
            # Linear warmup: 0 → base_lr
            scale = step / max(1, self.warmup_steps)
            return [base_lr * scale for base_lr in self.base_lrs]
        else:
            # Cosine annealing: base_lr → min_lr
            progress = (step - self.warmup_steps) / max(
                1, self.total_steps - self.warmup_steps
            )
            cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
            return [
                self.min_lr + (base_lr - self.min_lr) * cosine_decay
                for base_lr in self.base_lrs
            ]


# ============================================================================
# CNN Classifier (Wrapper)
# ============================================================================
class CNNClassifier:
    """
    CNN classifier wrapper with training, evaluation, and prediction utilities.

    Features:
      - ResNet-SE backbone
      - Mixed precision training (AMP)
      - Multi-GPU DataParallel
      - Label smoothing loss
      - Mixup regularization
      - LR warmup + cosine annealing
      - Early stopping
      - Test-Time Augmentation (TTA)
    """

    def __init__(self, device=None, lr=1e-3, weight_decay=1e-4,
                 dropout_rate=0.3, base_channels=32, block_counts=(4, 4, 4),
                 se_ratio=4, label_smoothing=0.1, mixup_alpha=0.2,
                 warmup_epochs=5, min_lr=1e-6, tta_enabled=True,
                 tta_translate_pixels=(0, 2), tta_rotation_degrees=(0, 5),
                 gradient_clip_norm=1.0):
        self.device = device if device else (
            torch.device('cuda') if torch.cuda.is_available()
            else torch.device('cpu')
        )
        self.lr = lr
        self.weight_decay = weight_decay
        self.mixup_alpha = mixup_alpha
        self.tta_enabled = tta_enabled
        self.tta_translate = tta_translate_pixels
        self.tta_rotations = tta_rotation_degrees
        self.gradient_clip_norm = gradient_clip_norm

        # Build model
        self.model = ResNetSEMNIST(
            base_channels=base_channels,
            block_counts=block_counts,
            se_ratio=se_ratio,
            dropout_rate=dropout_rate,
        ).to(self.device)

        # Loss function (Label Smoothing)
        num_classes = 10
        if label_smoothing > 0:
            self.criterion = LabelSmoothingLoss(
                num_classes=num_classes, smoothing=label_smoothing
            )
        else:
            self.criterion = nn.CrossEntropyLoss()

        # Optimizer
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay,
        )

        # Scheduler will be set during training (needs steps_per_epoch)
        self.scheduler = None
        self.warmup_epochs = warmup_epochs
        self.min_lr = min_lr

        self.training_time = None
        self.best_acc = 0.0
        self.best_state_dict = None

        # Mixed precision
        self.use_amp = self.device.type == 'cuda'
        self.scaler = torch.amp.GradScaler('cuda') \
            if self.use_amp else None

        # Multi-GPU: use DataParallel for devices with 2+ GPUs
        if self.device.type == 'cuda' and torch.cuda.device_count() > 1:
            print(f"Using {torch.cuda.device_count()} GPUs with DataParallel")
            self.model = torch.nn.DataParallel(self.model)

    def _get_lr_scheduler(self, steps_per_epoch):
        """Create warmup + cosine annealing scheduler."""
        return WarmupCosineLR(
            self.optimizer,
            warmup_epochs=self.warmup_epochs,
            total_epochs=self._total_epochs,
            min_lr=self.min_lr,
            steps_per_epoch=steps_per_epoch,
        )

    def train_epoch(self, train_loader):
        """Train for one epoch, return average loss and accuracy."""
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            # Mixup
            if self.mixup_alpha > 0:
                images, labels_a, labels_b, lam = mixup_data(
                    images, labels, alpha=self.mixup_alpha
                )

            self.optimizer.zero_grad()

            if self.use_amp:
                with torch.amp.autocast('cuda'):
                    outputs = self.model(images)
                    if self.mixup_alpha > 0:
                        loss = mixup_criterion(
                            self.criterion, outputs, labels_a, labels_b, lam
                        )
                    else:
                        loss = self.criterion(outputs, labels)
                self.scaler.scale(loss).backward()
                # Gradient clipping for stable training
                if self.gradient_clip_norm > 0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.gradient_clip_norm
                    )
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                outputs = self.model(images)
                if self.mixup_alpha > 0:
                    loss = mixup_criterion(
                        self.criterion, outputs, labels_a, labels_b, lam
                    )
                else:
                    loss = self.criterion(outputs, labels)
                loss.backward()
                # Gradient clipping for stable training
                if self.gradient_clip_norm > 0:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.gradient_clip_norm
                    )
                self.optimizer.step()

            # Step scheduler AFTER optimizer.step() for correct LR schedule
            if self.scheduler is not None:
                self.scheduler.step()

            total_loss += loss.item() * images.size(0)
            if self.mixup_alpha > 0:
                # For accuracy tracking, use the mixed prediction
                _, predicted = outputs.max(1)
                # Compare with label_a (the "original" label)
                correct += (lam * predicted.eq(labels_a).float() +
                           (1 - lam) * predicted.eq(labels_b).float()).sum().item()
            else:
                _, predicted = outputs.max(1)
                correct += predicted.eq(labels).sum().item()
            total += labels.size(0)

        avg_loss = total_loss / total
        accuracy = 100.0 * correct / total
        return avg_loss, accuracy

    @torch.no_grad()
    def evaluate(self, val_loader):
        """
        Evaluate on validation set.

        If TTA is enabled, applies test-time augmentations (small rotations
        and translations) and averages predictions.
        """
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        all_preds = []
        all_labels = []

        for images, labels in val_loader:
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            if self.tta_enabled and self.device.type == 'cuda':
                # TTA: average predictions over multiple augmented views
                outputs = self._tta_forward(images)
            else:
                if self.use_amp:
                    with torch.amp.autocast('cuda'):
                        outputs = self.model(images)
                else:
                    outputs = self.model(images)

            loss = self.criterion(outputs, labels)

            total_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

        avg_loss = total_loss / total
        accuracy = 100.0 * correct / total

        return {
            'loss': avg_loss,
            'accuracy': accuracy / 100.0,
            'accuracy_pct': accuracy,
            'predictions': np.array(all_preds),
            'labels': np.array(all_labels),
            'n_samples': total,
        }

    @torch.no_grad()
    def _tta_forward(self, images):
        """
        Test-Time Augmentation forward pass.
        Generates multiple augmented views and averages logits.
        All views are batched together for better GPU utilization.

        Augmentations:
          - Original
          - Small translations (±2 pixels)
          - Small rotations (±5 degrees)
        """
        batch_size = images.size(0)
        device = images.device

        # Collect all augmented views into a single batch
        views = [images]

        # Translation views
        for dx in self.tta_translate:
            if dx != 0:
                if dx > 0:
                    shifted = F.pad(images[:, :, :, :-dx], (dx, 0, 0, 0),
                                    mode='replicate')
                else:
                    shifted = F.pad(images[:, :, :, -dx:], (0, -dx, 0, 0),
                                    mode='replicate')
                views.append(shifted)

        # Rotation views
        for angle in self.tta_rotations:
            if angle != 0:
                rotated = tf_rotate(images, angle, fill=0)
                views.append(rotated)

        # Concatenate all views into one batch for a single forward pass
        num_views = len(views)
        all_images = torch.cat(views, dim=0)  # (num_views * B, C, H, W)

        if self.use_amp:
            with torch.amp.autocast('cuda'):
                all_logits = self.model(all_images)
        else:
            all_logits = self.model(all_images)

        # Reshape and average: (num_views, B, num_classes) -> (B, num_classes)
        all_logits = all_logits.view(num_views, batch_size, -1)
        avg_logits = all_logits.mean(dim=0)

        return avg_logits

    def train(self, train_loader, val_loader, epochs=80, patience=15,
              verbose=True):
        """
        Full training loop with early stopping, warmup, cosine annealing,
        label smoothing, and Mixup.

        Args:
            train_loader: DataLoader for training.
            val_loader: DataLoader for validation.
            epochs: Maximum number of epochs.
            patience: Early stopping patience (epochs without improvement).
            verbose: Print progress.

        Returns:
            self
        """
        self._total_epochs = epochs
        self.scheduler = self._get_lr_scheduler(
            steps_per_epoch=len(train_loader)
        )

        n_params = sum(p.numel() for p in self.model.parameters())
        print(f"Using device: {self.device}")
        print(f"Model parameters: {n_params:,}")
        print(f"Training ResNet-SE for up to {epochs} epochs "
              f"(early stopping patience={patience})...")
        print(f"  Mixup alpha:     {self.mixup_alpha}")
        print(f"  Warmup epochs:   {self.warmup_epochs}")
        print(f"  Label smoothing: "
              f"{getattr(self.criterion, 'smoothing', 0.0)}")
        print(f"  TTA enabled:     {self.tta_enabled}")
        print()

        start_time = time.time()
        best_epoch = 0
        epochs_no_improve = 0

        for epoch in range(1, epochs + 1):
            train_loss, train_acc = self.train_epoch(train_loader)
            val_results = self.evaluate(val_loader)
            val_acc = val_results['accuracy_pct']

            current_lr = self.optimizer.param_groups[0]['lr']

            # Track best model
            is_best = val_acc > self.best_acc
            if is_best:
                self.best_acc = val_acc
                # Handle DataParallel: strip 'module.' prefix from keys
                raw_state = self.model.state_dict()
                self.best_state_dict = {
                    k.replace('module.', ''): v.cpu().clone()
                    for k, v in raw_state.items()
                }
                best_epoch = epoch
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1

            if verbose:
                marker = ' *' if is_best else ''
                print(f"Epoch {epoch:3d}/{epochs} | "
                      f"Train Loss: {train_loss:.4f} | "
                      f"Train Acc: {train_acc:.2f}% | "
                      f"Val Loss: {val_results['loss']:.4f} | "
                      f"Val Acc: {val_acc:.2f}% | "
                      f"LR: {current_lr:.2e} | "
                      f"Best: {self.best_acc:.2f}%{marker}")

            # Early stopping
            if epochs_no_improve >= patience:
                print(f"\nEarly stopping triggered after {epoch} epochs "
                      f"(no improvement for {patience} epochs)")
                break

        self.training_time = time.time() - start_time

        # Restore best model
        if self.best_state_dict is not None:
            load_dict = self.best_state_dict
            if isinstance(self.model, torch.nn.DataParallel):
                load_dict = {
                    f'module.{k}': v.to(self.device)
                    for k, v in self.best_state_dict.items()
                }
            else:
                load_dict = {
                    k: v.to(self.device) for k, v in self.best_state_dict.items()
                }
            self.model.load_state_dict(load_dict)

        print(f"\nTraining completed in {self.training_time:.2f}s")
        print(f"Best validation accuracy: {self.best_acc:.2f}% "
              f"(epoch {best_epoch})")

        return self

    @torch.no_grad()
    def predict(self, X):
        """
        Predict on raw numpy array (legacy interface).
        X: shape (n_samples, 784) or (n_samples, 1, 28, 28).
        Returns: numpy array of predictions.
        """
        self.model.eval()
        if X.ndim == 2:
            X_tensor = torch.from_numpy(
                X.reshape(-1, 1, 28, 28).astype(np.float32) / 255.0
            )
        elif X.ndim == 4:
            X_tensor = torch.from_numpy(X.astype(np.float32))
            if X_tensor.max() > 1.0:
                X_tensor = X_tensor / 255.0
        else:
            raise ValueError(f"Unexpected input shape: {X.shape}")

        # Normalize
        X_tensor = (X_tensor - 0.1307) / 0.3081

        loader = torch.utils.data.DataLoader(
            X_tensor, batch_size=256, shuffle=False
        )
        all_preds = []
        for batch in loader:
            batch = batch.to(self.device, non_blocking=True)
            outputs = self.model(batch)
            _, preds = outputs.max(1)
            all_preds.append(preds.cpu().numpy())

        return np.concatenate(all_preds)

    def save(self, path):
        """Save model checkpoint. Strips DataParallel wrapper for portability."""
        raw_state = self.model.state_dict()
        clean_state = {
            k.replace('module.', ''): v.cpu().clone()
            for k, v in raw_state.items()
        }
        torch.save({
            'model_state_dict': clean_state,
            'best_acc': self.best_acc,
            'optimizer_state_dict': self.optimizer.state_dict(),
        }, path)
        print(f"Model saved to {path}   (best acc: {self.best_acc:.2f}%)")

    def load(self, path):
        """Load model checkpoint. Compatible with DataParallel and single GPU."""
        checkpoint = torch.load(path, map_location=self.device, weights_only=True)
        state_dict = checkpoint['model_state_dict']
        if isinstance(self.model, torch.nn.DataParallel) and not any(
            k.startswith('module.') for k in state_dict
        ):
            state_dict = {f'module.{k}': v for k, v in state_dict.items()}
        elif not isinstance(self.model, torch.nn.DataParallel) and any(
            k.startswith('module.') for k in state_dict
        ):
            state_dict = {
                k.replace('module.', ''): v for k, v in state_dict.items()
            }
        self.model.load_state_dict(state_dict)
        self.best_acc = checkpoint.get('best_acc', 0.0)
        print(f"Model loaded from {path}   (best acc: {self.best_acc:.2f}%)")
        return self