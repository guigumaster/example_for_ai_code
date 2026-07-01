"""
CNN-based classifier for MNIST digit recognition.
Architecture: LeNet-5 inspired with 3 convolutional layers + dropout.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import time
import numpy as np


class MNISTCNN(nn.Module):
    """
    Lightweight CNN for MNIST (LeNet-5 style).

    Architecture:
        Conv1(1→32, 5x5) → ReLU → MaxPool(2x2)
        Conv2(32→64, 5x5) → ReLU → MaxPool(2x2)
        Conv3(64→128, 3x3) → ReLU → MaxPool(2x2)
        FC(1152→256) → ReLU → Dropout(0.5)
        FC(256→10)
    """

    def __init__(self, dropout_rate=0.5):
        super().__init__()
        # 3 convolutional layers
        self.conv1 = nn.Conv2d(1, 32, kernel_size=5, padding=2)   # 28→28→14
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=5, padding=2)  # 14→14→7
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1) # 7→7→3
        self.bn3 = nn.BatchNorm2d(128)

        self.pool = nn.MaxPool2d(2, 2)

        # Fully connected layers
        # After 3 pools: 28→14→7→3 => feature map 3x3x128 = 1152
        self.fc1 = nn.Linear(128 * 3 * 3, 256)
        self.fc2 = nn.Linear(256, 10)
        self.dropout = nn.Dropout(dropout_rate)

        self._init_weights()

    def _init_weights(self):
        """Initialize weights using He/Kaiming initialization."""
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight, mode='fan_out',
                                        nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        # Conv block 1
        x = self.pool(F.relu(self.bn1(self.conv1(x))))   # 28→14
        # Conv block 2
        x = self.pool(F.relu(self.bn2(self.conv2(x))))   # 14→7
        # Conv block 3
        x = self.pool(F.relu(self.bn3(self.conv3(x))))   # 7→3

        # Flatten
        x = x.view(x.size(0), -1)

        # FC layers
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)

        return x


class CNNClassifier:
    """
    CNN classifier wrapper with training, evaluation, and prediction utilities.
    Supports GPU, mixed precision, early stopping, and learning rate scheduling.
    """

    def __init__(self, device=None, lr=1e-3, weight_decay=1e-4,
                 dropout_rate=0.5):
        self.device = device if device else (
            torch.device('cuda') if torch.cuda.is_available()
            else torch.device('cpu')
        )
        self.lr = lr
        self.weight_decay = weight_decay

        self.model = MNISTCNN(dropout_rate=dropout_rate).to(self.device)
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay,
        )
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=50, eta_min=1e-6
        )

        self.training_time = None
        self.best_acc = 0.0
        self.best_state_dict = None

        # Enable mixed precision scaler if CUDA available
        self.scaler = torch.amp.GradScaler('cuda') if self.device.type == 'cuda' else None
        self.use_amp = self.device.type == 'cuda'

        # Wrap model with DataParallel for multi-GPU
        if self.device.type == 'cuda' and torch.cuda.device_count() > 1:
            print(f"Using {torch.cuda.device_count()} GPUs with DataParallel")
            self.model = torch.nn.DataParallel(self.model)

    def train_epoch(self, train_loader):
        """Train for one epoch, return average loss and accuracy."""
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            self.optimizer.zero_grad()

            if self.use_amp:
                with torch.amp.autocast('cuda'):
                    outputs = self.model(images)
                    loss = self.criterion(outputs, labels)
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                loss.backward()
                self.optimizer.step()

            total_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

        avg_loss = total_loss / total
        accuracy = 100.0 * correct / total
        return avg_loss, accuracy

    @torch.no_grad()
    def evaluate(self, val_loader):
        """Evaluate on validation set, return loss, accuracy, and predictions."""
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        all_preds = []
        all_labels = []

        for images, labels in val_loader:
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            if self.use_amp:
                with torch.amp.autocast('cuda'):
                    outputs = self.model(images)
                    loss = self.criterion(outputs, labels)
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

    def train(self, train_loader, val_loader, epochs=50, patience=10,
              verbose=True):
        """
        Full training loop with early stopping and learning rate scheduling.

        Args:
            train_loader: DataLoader for training.
            val_loader: DataLoader for validation.
            epochs: Maximum number of epochs.
            patience: Early stopping patience (epochs without improvement).
            verbose: Print progress.

        Returns:
            self
        """
        print(f"Using device: {self.device}")
        print(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
        print(f"Training CNN for up to {epochs} epochs (early stopping "
              f"patience={patience})...\n")

        start_time = time.time()
        best_epoch = 0
        epochs_no_improve = 0

        for epoch in range(1, epochs + 1):
            train_loss, train_acc = self.train_epoch(train_loader)
            val_results = self.evaluate(val_loader)
            val_acc = val_results['accuracy_pct']

            # Step scheduler
            self.scheduler.step()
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
                      f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | "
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
            # If using DataParallel, need to wrap keys back with 'module.'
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
        print(f"Best validation accuracy: {self.best_acc:.2f}% (epoch {best_epoch})")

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
            # (n, 784) -> (n, 1, 28, 28)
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
        # Strip 'module.' prefix if DataParallel
        clean_state = {
            k.replace('module.', ''): v.cpu().clone()
            for k, v in raw_state.items()
        }
        torch.save({
            'model_state_dict': clean_state,
            'best_acc': self.best_acc,
            'optimizer_state_dict': self.optimizer.state_dict(),
        }, path)
        print(f"Model saved to {path}")

    def load(self, path):
        """Load model checkpoint. Compatible with both DataParallel and single GPU."""
        checkpoint = torch.load(path, map_location=self.device, weights_only=True)
        state_dict = checkpoint['model_state_dict']
        # If current model is DataParallel but saved state doesn't have 'module.' prefix
        if isinstance(self.model, torch.nn.DataParallel) and not any(
            k.startswith('module.') for k in state_dict
        ):
            state_dict = {f'module.{k}': v for k, v in state_dict.items()}
        # If current model is not DataParallel but saved state has 'module.' prefix
        elif not isinstance(self.model, torch.nn.DataParallel) and any(
            k.startswith('module.') for k in state_dict
        ):
            state_dict = {
                k.replace('module.', ''): v for k, v in state_dict.items()
            }
        self.model.load_state_dict(state_dict)
        self.best_acc = checkpoint.get('best_acc', 0.0)
        print(f"Model loaded from {path} (best acc: {self.best_acc:.2f}%)")
        return self