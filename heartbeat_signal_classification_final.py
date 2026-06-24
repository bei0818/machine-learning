# -*- coding: utf-8 -*-
"""
实验一：心跳信号分类预测
运行环境：和鲸社区
兼容：PyTorch 1.1.0 / CPU
数据路径：/home/mw/input/test16587/train.csv

运行后自动完成：
1. 读取并解析 heartbeat_signals
2. 按 8:2 划分 TrainSet/TestSet，并从 TrainSet 内划分验证集
3. 生成数据分析图
4. 训练轻量级 1D-CNN
5. 保存最佳模型
6. 在 TestSet 上输出 Accuracy、Precision、Recall、F1
7. 保存分类报告、混淆矩阵、训练曲线、模型结构图
8. 保存数据划分索引，便于提交和复现实验
"""

import os
import sys
import time
import random
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib

# 和鲸无图形界面环境下使用非交互式后端
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support
)

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


# ============================================================
# 0. 全局配置
# ============================================================
DATA_PATH = "/home/mw/input/test16587/train.csv"
OUTPUT_DIR = "/home/mw/project/ecg_outputs"

RANDOM_SEED = 42
TEST_SIZE = 0.20                 # 原始数据按 8:2 划分 TrainSet/TestSet
VALID_SIZE_IN_TRAIN = 0.10       # 从 TrainSet 内再取 10% 作为验证集
BATCH_SIZE = 256
EPOCHS = 15
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
EARLY_STOPPING_PATIENCE = 5

CLASS_NAMES = ["Class 0", "Class 1", "Class 2", "Class 3"]


# ============================================================
# 1. 工具函数
# ============================================================
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    # 兼容旧版 PyTorch
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)


def save_figure(filename):
    path = os.path.join(OUTPUT_DIR, filename)
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print("已保存图像：{}".format(path))


def write_text(filename, content):
    path = os.path.join(OUTPUT_DIR, filename)
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    print("已保存文件：{}".format(path))


# ============================================================
# 2. 读取与解析数据
# ============================================================
def load_data():
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            "未找到数据文件：{}\n请确认和鲸数据集已经挂载。".format(DATA_PATH)
        )

    print("\n[1/8] 正在读取数据：{}".format(DATA_PATH))
    df = pd.read_csv(DATA_PATH)

    required_columns = {"id", "heartbeat_signals", "label"}
    missing_columns = required_columns.difference(set(df.columns))
    if missing_columns:
        raise ValueError(
            "数据缺少必要字段：{}".format(", ".join(sorted(missing_columns)))
        )

    print("原始数据形状：{}".format(df.shape))
    print("字段：{}".format(df.columns.tolist()))

    # 将逗号分隔的一维心跳信号展开为数值矩阵
    signal_df = df["heartbeat_signals"].str.split(",", expand=True)
    signal_df = signal_df.astype(np.float32)

    labels = df["label"].astype(np.int64).values
    sample_ids = df["id"].values

    signals = signal_df.values.astype(np.float32)

    print("信号矩阵形状：{}".format(signals.shape))
    print("类别标签：{}".format(sorted(np.unique(labels).tolist())))
    print("缺失值总数：{}".format(int(np.isnan(signals).sum())))

    if np.isnan(signals).sum() > 0:
        # 若存在极少量缺失值，用各特征中位数填充
        col_median = np.nanmedian(signals, axis=0)
        inds = np.where(np.isnan(signals))
        signals[inds] = np.take(col_median, inds[1])
        print("已使用特征中位数填充缺失值。")

    return df, signals, labels, sample_ids


# ============================================================
# 3. 数据分析与可视化
# ============================================================
def plot_data_analysis(signals, labels):
    print("\n[2/8] 正在生成数据分析图...")

    # 图1：类别分布
    unique_labels, counts = np.unique(labels, return_counts=True)

    plt.figure(figsize=(7, 5))
    bars = plt.bar(unique_labels.astype(str), counts)
    plt.title("Label Distribution")
    plt.xlabel("Class")
    plt.ylabel("Number of Samples")

    for bar, count in zip(bars, counts):
        plt.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height(),
            str(int(count)),
            ha="center",
            va="bottom",
            fontsize=9
        )

    save_figure("01_label_distribution.png")

    # 图2-5：每一类前5条心跳波形
    for class_id in range(4):
        indices = np.where(labels == class_id)[0][:5]

        plt.figure(figsize=(10, 5))
        for sample_no, idx in enumerate(indices):
            plt.plot(
                np.arange(signals.shape[1]),
                signals[idx],
                linewidth=1.0,
                label="Sample {}".format(sample_no + 1)
            )

        plt.title("Heartbeat Signals of Class {}".format(class_id))
        plt.xlabel("Time Point")
        plt.ylabel("Amplitude")
        plt.legend(loc="best", fontsize=8)
        plt.grid(alpha=0.25)

        save_figure("0{}_class_{}_waveforms.png".format(class_id + 2, class_id))

    # 图6：四类平均波形
    plt.figure(figsize=(11, 6))

    for class_id in range(4):
        class_mean = signals[labels == class_id].mean(axis=0)
        plt.plot(
            np.arange(signals.shape[1]),
            class_mean,
            linewidth=1.8,
            label="Class {}".format(class_id)
        )

    plt.title("Mean Heartbeat Signal of Each Class")
    plt.xlabel("Time Point")
    plt.ylabel("Mean Amplitude")
    plt.legend(loc="best")
    plt.grid(alpha=0.25)

    save_figure("06_class_mean_waveforms.png")


# ============================================================
# 4. 数据划分
# ============================================================
def split_data(signals, labels, sample_ids):
    print("\n[3/8] 正在按 8:2 划分 TrainSet/TestSet...")

    all_indices = np.arange(len(labels))

    train_full_idx, test_idx = train_test_split(
        all_indices,
        test_size=TEST_SIZE,
        random_state=RANDOM_SEED,
        stratify=labels
    )

    # 仅从 TrainSet 内部划分验证集，不改变最终 8:2 测试集比例
    train_idx, val_idx = train_test_split(
        train_full_idx,
        test_size=VALID_SIZE_IN_TRAIN,
        random_state=RANDOM_SEED,
        stratify=labels[train_full_idx]
    )

    print("TrainSet 总数：{}".format(len(train_full_idx)))
    print("  ├─ 实际训练子集：{}".format(len(train_idx)))
    print("  └─ 内部验证子集：{}".format(len(val_idx)))
    print("TestSet 总数：{}".format(len(test_idx)))

    # 保存划分结果
    split_df = pd.DataFrame({
        "row_index": np.concatenate([train_idx, val_idx, test_idx]),
        "id": np.concatenate([
            sample_ids[train_idx],
            sample_ids[val_idx],
            sample_ids[test_idx]
        ]),
        "label": np.concatenate([
            labels[train_idx],
            labels[val_idx],
            labels[test_idx]
        ]),
        "split": (
            ["train"] * len(train_idx)
            + ["validation"] * len(val_idx)
            + ["test"] * len(test_idx)
        )
    })

    split_path = os.path.join(OUTPUT_DIR, "data_split_8_2.csv")
    split_df.to_csv(split_path, index=False, encoding="utf-8-sig")
    print("已保存数据划分：{}".format(split_path))

    X_train = signals[train_idx]
    y_train = labels[train_idx]

    X_val = signals[val_idx]
    y_val = labels[val_idx]

    X_test = signals[test_idx]
    y_test = labels[test_idx]

    return X_train, y_train, X_val, y_val, X_test, y_test


# ============================================================
# 5. PyTorch Dataset
# ============================================================
class ECGDataset(Dataset):
    def __init__(self, features, labels):
        # Conv1d 输入格式：(样本数, 通道数, 序列长度)
        self.features = torch.from_numpy(
            features[:, np.newaxis, :].astype(np.float32)
        )
        self.labels = torch.from_numpy(labels.astype(np.int64))

    def __len__(self):
        return self.features.size(0)

    def __getitem__(self, index):
        return self.features[index], self.labels[index]


# ============================================================
# 6. 轻量级一维卷积神经网络
# ============================================================
class ECG1DCNN(nn.Module):
    def __init__(self, num_classes=4):
        super(ECG1DCNN, self).__init__()

        self.features = nn.Sequential(
            nn.Conv1d(
                in_channels=1,
                out_channels=32,
                kernel_size=7,
                stride=1,
                padding=3
            ),
            nn.BatchNorm1d(32),
            nn.ReLU(),

            nn.Conv1d(
                in_channels=32,
                out_channels=64,
                kernel_size=5,
                stride=1,
                padding=2
            ),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
            nn.Dropout(p=0.10),

            nn.Conv1d(
                in_channels=64,
                out_channels=128,
                kernel_size=5,
                stride=1,
                padding=2
            ),
            nn.BatchNorm1d(128),
            nn.ReLU(),

            nn.Conv1d(
                in_channels=128,
                out_channels=128,
                kernel_size=3,
                stride=1,
                padding=1
            ),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1)
        )

        self.classifier = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(p=0.30),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        x = self.features(x)

        # 手动展平，兼容 PyTorch 1.1.0，不使用 nn.Flatten()
        x = x.view(x.size(0), -1)

        x = self.classifier(x)
        return x


# ============================================================
# 7. 训练与验证
# ============================================================
def run_one_epoch(model, loader, criterion, device, optimizer=None):
    is_training = optimizer is not None

    if is_training:
        model.train()
    else:
        model.eval()

    running_loss = 0.0
    running_correct = 0
    running_total = 0

    if is_training:
        context_manager = _NullContext()
    else:
        context_manager = torch.no_grad()

    with context_manager:
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)

            if is_training:
                optimizer.zero_grad()

            logits = model(batch_x)
            loss = criterion(logits, batch_y)

            if is_training:
                loss.backward()
                optimizer.step()

            batch_size = batch_y.size(0)
            running_loss += loss.item() * batch_size

            _, predicted = torch.max(logits.data, 1)
            running_correct += int((predicted == batch_y).sum().item())
            running_total += int(batch_size)

    epoch_loss = running_loss / float(running_total)
    epoch_acc = running_correct / float(running_total)

    return epoch_loss, epoch_acc


class _NullContext(object):
    """兼容旧版 Python 的空上下文管理器。"""
    def __enter__(self):
        return None

    def __exit__(self, exc_type, exc_value, traceback):
        return False


def train_model(model, train_loader, val_loader, class_weights, device):
    print("\n[5/8] 开始训练模型...")

    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    history = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": []
    }

    best_val_acc = -1.0
    best_epoch = 0
    no_improvement = 0

    best_model_path = os.path.join(OUTPUT_DIR, "best_ecg_1dcnn.pth")

    start_time = time.time()

    for epoch in range(EPOCHS):
        # 手动学习率衰减，兼容 PyTorch 1.1.0
        if epoch == 8:
            for group in optimizer.param_groups:
                group["lr"] = LEARNING_RATE * 0.3
        elif epoch == 12:
            for group in optimizer.param_groups:
                group["lr"] = LEARNING_RATE * 0.1

        train_loss, train_acc = run_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            device=device,
            optimizer=optimizer
        )

        val_loss, val_acc = run_one_epoch(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            optimizer=None
        )

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        current_lr = optimizer.param_groups[0]["lr"]

        print(
            "Epoch [{:02d}/{:02d}] "
            "lr={:.6f} | "
            "train_loss={:.6f}, train_acc={:.4f} | "
            "val_loss={:.6f}, val_acc={:.4f}".format(
                epoch + 1,
                EPOCHS,
                current_lr,
                train_loss,
                train_acc,
                val_loss,
                val_acc
            )
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch + 1
            no_improvement = 0

            torch.save(model.state_dict(), best_model_path)
        else:
            no_improvement += 1

        if no_improvement >= EARLY_STOPPING_PATIENCE:
            print(
                "验证准确率连续 {} 轮未提升，提前停止训练。".format(
                    EARLY_STOPPING_PATIENCE
                )
            )
            break

    elapsed = time.time() - start_time

    print("训练完成，用时：{:.2f} 秒".format(elapsed))
    print("最佳验证准确率：{:.6f}，对应 Epoch：{}".format(
        best_val_acc,
        best_epoch
    ))

    # 加载最佳模型
    model.load_state_dict(
        torch.load(best_model_path, map_location=device)
    )

    history_df = pd.DataFrame(history)
    history_df.index = np.arange(1, len(history_df) + 1)
    history_df.index.name = "epoch"

    history_path = os.path.join(OUTPUT_DIR, "training_history.csv")
    history_df.to_csv(history_path, encoding="utf-8-sig")

    return model, history, best_epoch, best_val_acc, elapsed


# ============================================================
# 8. 测试评估
# ============================================================
def evaluate_test(model, test_loader, device):
    print("\n[6/8] 正在 TestSet 上评估最佳模型...")

    model.eval()

    all_true = []
    all_pred = []
    all_prob = []

    softmax = nn.Softmax(dim=1)

    with torch.no_grad():
        for batch_x, batch_y in test_loader:
            batch_x = batch_x.to(device)

            logits = model(batch_x)
            probabilities = softmax(logits)
            _, predicted = torch.max(probabilities.data, 1)

            all_true.extend(batch_y.numpy().tolist())
            all_pred.extend(predicted.cpu().numpy().tolist())
            all_prob.extend(probabilities.cpu().numpy().tolist())

    y_true = np.asarray(all_true, dtype=np.int64)
    y_pred = np.asarray(all_pred, dtype=np.int64)
    y_prob = np.asarray(all_prob, dtype=np.float32)

    accuracy = accuracy_score(y_true, y_pred)

    precision_macro, recall_macro, f1_macro, _ = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            average="macro"
        )
    )

    precision_weighted, recall_weighted, f1_weighted, _ = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            average="weighted"
        )
    )

    report_text = classification_report(
        y_true,
        y_pred,
        labels=[0, 1, 2, 3],
        target_names=CLASS_NAMES,
        digits=6
    )

    print("\nTest Accuracy：{:.6f}".format(accuracy))
    print("Macro Precision：{:.6f}".format(precision_macro))
    print("Macro Recall：{:.6f}".format(recall_macro))
    print("Macro F1：{:.6f}".format(f1_macro))
    print("Weighted F1：{:.6f}".format(f1_weighted))
    print("\nClassification Report：\n")
    print(report_text)

    report_content = (
        "Test Accuracy: {:.6f}\n"
        "Macro Precision: {:.6f}\n"
        "Macro Recall: {:.6f}\n"
        "Macro F1: {:.6f}\n"
        "Weighted Precision: {:.6f}\n"
        "Weighted Recall: {:.6f}\n"
        "Weighted F1: {:.6f}\n\n"
        "Classification Report:\n{}"
    ).format(
        accuracy,
        precision_macro,
        recall_macro,
        f1_macro,
        precision_weighted,
        recall_weighted,
        f1_weighted,
        report_text
    )

    write_text("test_metrics.txt", report_content)

    prediction_df = pd.DataFrame({
        "true_label": y_true,
        "predicted_label": y_pred
    })

    for class_id in range(4):
        prediction_df[
            "prob_class_{}".format(class_id)
        ] = y_prob[:, class_id]

    prediction_path = os.path.join(
        OUTPUT_DIR,
        "test_predictions.csv"
    )
    prediction_df.to_csv(
        prediction_path,
        index=False,
        encoding="utf-8-sig"
    )

    return y_true, y_pred, {
        "accuracy": accuracy,
        "precision_macro": precision_macro,
        "recall_macro": recall_macro,
        "f1_macro": f1_macro,
        "precision_weighted": precision_weighted,
        "recall_weighted": recall_weighted,
        "f1_weighted": f1_weighted
    }


# ============================================================
# 9. 结果图
# ============================================================
def plot_training_curves(history):
    print("\n[7/8] 正在生成训练结果图...")

    epochs = np.arange(1, len(history["train_loss"]) + 1)

    # 图7：训练与验证损失、准确率
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(
        epochs,
        history["train_loss"],
        marker="o",
        linewidth=1.8,
        label="Training Loss"
    )
    plt.plot(
        epochs,
        history["val_loss"],
        marker="s",
        linewidth=1.8,
        label="Validation Loss"
    )
    plt.title("Training and Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.xticks(epochs)
    plt.grid(alpha=0.25)
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(
        epochs,
        history["train_acc"],
        marker="o",
        linewidth=1.8,
        label="Training Accuracy"
    )
    plt.plot(
        epochs,
        history["val_acc"],
        marker="s",
        linewidth=1.8,
        label="Validation Accuracy"
    )
    plt.title("Training and Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.xticks(epochs)
    plt.ylim(0.0, 1.02)
    plt.grid(alpha=0.25)
    plt.legend()

    save_figure("07_training_validation_curves.png")


def plot_confusion_matrices(y_true, y_pred):
    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1, 2, 3]
    )

    row_sums = cm.sum(axis=1, keepdims=True).astype(np.float64)
    row_sums[row_sums == 0] = 1.0
    cm_normalized = cm.astype(np.float64) / row_sums

    # 图8：原始混淆矩阵和归一化混淆矩阵
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.title("Confusion Matrix (Counts)")
    plt.colorbar()
    plt.xticks(np.arange(4), [0, 1, 2, 3])
    plt.yticks(np.arange(4), [0, 1, 2, 3])
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")

    threshold = cm.max() / 2.0
    for i in range(4):
        for j in range(4):
            plt.text(
                j,
                i,
                str(int(cm[i, j])),
                ha="center",
                va="center",
                color="white" if cm[i, j] > threshold else "black",
                fontsize=9
            )

    plt.subplot(1, 2, 2)
    plt.imshow(
        cm_normalized,
        interpolation="nearest",
        cmap=plt.cm.Blues,
        vmin=0.0,
        vmax=1.0
    )
    plt.title("Confusion Matrix (Normalized)")
    plt.colorbar()
    plt.xticks(np.arange(4), [0, 1, 2, 3])
    plt.yticks(np.arange(4), [0, 1, 2, 3])
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")

    for i in range(4):
        for j in range(4):
            value = cm_normalized[i, j]
            plt.text(
                j,
                i,
                "{:.2%}".format(value),
                ha="center",
                va="center",
                color="white" if value > 0.5 else "black",
                fontsize=9
            )

    save_figure("08_confusion_matrices.png")

    cm_df = pd.DataFrame(
        cm,
        index=["true_0", "true_1", "true_2", "true_3"],
        columns=["pred_0", "pred_1", "pred_2", "pred_3"]
    )
    cm_df.to_csv(
        os.path.join(OUTPUT_DIR, "confusion_matrix_counts.csv"),
        encoding="utf-8-sig"
    )


def plot_model_structure():
    # 图9：模型结构示意图，供实验报告直接使用
    plt.figure(figsize=(14, 3))
    ax = plt.gca()
    ax.axis("off")

    blocks = [
        ("Input", "(1, 205)"),
        ("Conv Block 1", "Conv1D 1→32\nBN + ReLU"),
        ("Conv Block 2", "Conv1D 32→64\nBN + ReLU\nMaxPool"),
        ("Conv Block 3", "Conv1D 64→128\nBN + ReLU"),
        ("Conv Block 4", "Conv1D 128→128\nBN + ReLU"),
        ("Global Pool", "AdaptiveAvgPool1D"),
        ("Classifier", "FC 128→64→4"),
        ("Output", "4 Classes")
    ]

    x_positions = np.linspace(0.04, 0.96, len(blocks))

    for i, (title, detail) in enumerate(blocks):
        x = x_positions[i]

        ax.text(
            x,
            0.55,
            "{}\n{}".format(title, detail),
            ha="center",
            va="center",
            fontsize=9,
            bbox=dict(
                boxstyle="round,pad=0.45",
                facecolor="white",
                edgecolor="black"
            ),
            transform=ax.transAxes
        )

        if i < len(blocks) - 1:
            ax.annotate(
                "",
                xy=(x_positions[i + 1] - 0.055, 0.55),
                xytext=(x + 0.055, 0.55),
                arrowprops=dict(
                    arrowstyle="->",
                    linewidth=1.2
                ),
                xycoords=ax.transAxes
            )

    plt.title("Architecture of the 1D-CNN for Heartbeat Classification")
    save_figure("09_model_structure.png")


# ============================================================
# 10. 主程序
# ============================================================
def main():
    set_seed(RANDOM_SEED)
    ensure_dir(OUTPUT_DIR)

    print("=" * 72)
    print("心跳信号分类预测：和鲸社区一键运行最终版")
    print("Python：{}".format(sys.version.split()[0]))
    print("PyTorch：{}".format(torch.__version__))
    print("CUDA 可用：{}".format(torch.cuda.is_available()))
    print("输出目录：{}".format(OUTPUT_DIR))
    print("=" * 72)

    df, signals, labels, sample_ids = load_data()

    plot_data_analysis(signals, labels)

    X_train, y_train, X_val, y_val, X_test, y_test = split_data(
        signals,
        labels,
        sample_ids
    )

    print("\n[4/8] 正在构建 DataLoader 与模型...")

    train_dataset = ECGDataset(X_train, y_train)
    val_dataset = ECGDataset(X_val, y_val)
    test_dataset = ECGDataset(X_test, y_test)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    # 根据实际训练子集计算类别权重，采用平方根反频率，降低类别不平衡影响
    class_counts = np.bincount(y_train, minlength=4).astype(np.float32)
    class_weights_np = np.sqrt(class_counts.sum() / class_counts)
    class_weights_np = class_weights_np / class_weights_np.mean()

    class_weights = torch.from_numpy(
        class_weights_np.astype(np.float32)
    )

    print("训练类别数量：{}".format(class_counts.astype(int).tolist()))
    print("交叉熵类别权重：{}".format(
        np.round(class_weights_np, 4).tolist()
    ))

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print("运行设备：{}".format(device))

    model = ECG1DCNN(num_classes=4).to(device)

    model_text = (
        "Model:\n{}\n\n"
        "Input shape: (batch_size, 1, 205)\n"
        "Output classes: 4\n"
    ).format(model)
    write_text("model_summary.txt", model_text)

    plot_model_structure()

    model, history, best_epoch, best_val_acc, train_seconds = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        class_weights=class_weights,
        device=device
    )

    y_true, y_pred, metrics = evaluate_test(
        model=model,
        test_loader=test_loader,
        device=device
    )

    plot_training_curves(history)
    plot_confusion_matrices(y_true, y_pred)

    final_summary = (
        "Experiment: Heartbeat Signal Classification\n"
        "Environment: Heywhale Community\n"
        "Python: {}\n"
        "PyTorch: {}\n"
        "Device: {}\n"
        "Random Seed: {}\n"
        "TrainSet/TestSet: 80%/20%\n"
        "Best Epoch: {}\n"
        "Best Validation Accuracy: {:.6f}\n"
        "Test Accuracy: {:.6f}\n"
        "Macro Precision: {:.6f}\n"
        "Macro Recall: {:.6f}\n"
        "Macro F1: {:.6f}\n"
        "Weighted F1: {:.6f}\n"
        "Training Time (seconds): {:.2f}\n"
    ).format(
        sys.version.split()[0],
        torch.__version__,
        str(device),
        RANDOM_SEED,
        best_epoch,
        best_val_acc,
        metrics["accuracy"],
        metrics["precision_macro"],
        metrics["recall_macro"],
        metrics["f1_macro"],
        metrics["f1_weighted"],
        train_seconds
    )

    write_text("final_summary.txt", final_summary)

    print("\n[8/8] 全部完成。")
    print("=" * 72)
    print(final_summary)
    print("所有结果已保存到：{}".format(OUTPUT_DIR))
    print("=" * 72)


if __name__ == "__main__":
    main()
