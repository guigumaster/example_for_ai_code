"""
评估指标工具 — 支持 CNN GPU 训练和 Random Forest 基线评估
"""

import torch
import numpy as np


def print_evaluation_results(results):
    """打印评估结果 (通用接口, 兼容 CNN 和 RF)"""
    print("\n" + "="*50)
    print("Evaluation Results")
    print("="*50)
    print(f"\nAccuracy: {results['accuracy']:.4f} ({results['accuracy_pct']:.2f}%)")
    print(f"Samples: {results['n_samples']}")

    if 'loss' in results:
        print(f"Loss: {results['loss']:.4f}")

    print("\nClassification Report:")
    print(results['classification_report'])
    print("\nConfusion Matrix:")
    print(results['confusion_matrix'])
    print("="*50)


def print_gpu_info():
    """打印 GPU / CUDA 硬件信息"""
    print("\n" + "="*50)
    print("Hardware Acceleration Info")
    print("="*50)
    if torch.cuda.is_available():
        device_count = torch.cuda.device_count()
        for i in range(device_count):
            props = torch.cuda.get_device_properties(i)
            print(f"  GPU {i}: {props.name}")
            print(f"    Compute Capability: {props.major}.{props.minor}")
            print(f"    Memory: {props.total_memory / 1024**3:.1f} GiB")
        print(f"  Current device: {torch.cuda.current_device()}")
        print(f"  Device name: {torch.cuda.get_device_name()}")
    else:
        print("  CUDA not available. Running on CPU.")
    print("="*50 + "\n")


def count_parameters(model):
    """统计模型参数量"""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {'total': total, 'trainable': trainable}


def print_model_summary(model, input_size=(1, 1, 28, 28)):
    """打印模型摘要 (参数量 + 前向传播形状)"""
    print("\n" + "="*50)
    print("Model Summary")
    print("="*50)
    params = count_parameters(model)
    print(f"  Total parameters:     {params['total']:,}")
    print(f"  Trainable parameters: {params['trainable']:,}")

    # 测试前向传播
    try:
        dummy = torch.randn(input_size)
        device = next(model.parameters()).device
        dummy = dummy.to(device)
        model.eval()
        with torch.no_grad():
            output = model(dummy)
        print(f"  Input shape:  {input_size}")
        print(f"  Output shape: {tuple(output.shape)}")
    except Exception as e:
        print(f"  Forward pass test failed: {e}")
    print("="*50 + "\n")