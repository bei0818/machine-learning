# -*- coding: utf-8 -*-
"""
实验二：新闻文本分类
运行环境：和鲸社区
兼容：Python 3.6 / PyTorch 1.1.0 / CPU 或 GPU

数据要求：
天池新闻文本分类 train_set.csv，通常包含两列：
    label    text
并使用制表符分隔；text 为以空格分隔的匿名字符编号序列。

程序运行后自动完成：
1. 自动查找 /home/mw/input 下的 train_set.csv
2. 解析匿名字符序列
3. 按 8:2 划分 TrainSet/TestSet，并从 TrainSet 内划分验证集
4. 生成数据分析图
5. 构建 Embedding + BiLSTM + Attention 分类模型
6. 采用带类别权重的交叉熵损失训练模型
7. 保存最佳模型并在 TestSet 上评估
8. 保存训练曲线、混淆矩阵、注意力示例、分类报告和数据划分
"""

import os
import sys
import time
import math
import random
import warnings
from collections import Counter

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib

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
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


# ============================================================
# 0. 全局配置
# ============================================================
OUTPUT_DIR = "/home/mw/project/news_outputs"

RANDOM_SEED = 42
TEST_SIZE = 0.20
VALID_SIZE_IN_TRAIN = 0.10

NUM_CLASSES = 14
MAX_LEN = 256
EMBEDDING_DIM = 128
HIDDEN_SIZE = 64
BATCH_SIZE = 256
EPOCHS = 8
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
EARLY_STOPPING_PATIENCE = 3

# 默认使用全部数据。调试时可改为 20000，但正式实验请保持 None。
MAX_SAMPLES = None

# 仅抽取部分文本统计高频匿名字符，避免统计过程耗时过长。
TOKEN_FREQ_SAMPLE_SIZE = 20000

CLASS_NAMES = ["Class {}".format(i) for i in range(NUM_CLASSES)]


# ============================================================
# 1. 通用工具
# ============================================================
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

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


def find_dataset():
    """自动在 /home/mw/input 下查找新闻分类训练集。"""
    candidates = []

    for root, dirs, files in os.walk("/home/mw/input"):
        for filename in files:
            lower = filename.lower()
            if lower in ("train_set.csv", "train.csv"):
                candidates.append(os.path.join(root, filename))

    if not candidates:
        raise FileNotFoundError(
            "未在 /home/mw/input 下找到 train_set.csv 或 train.csv。\n"
            "请先将天池新闻文本分类数据集挂载到和鲸项目。"
        )

    # 优先选择 train_set.csv
    candidates.sort(
        key=lambda x: (
            0 if os.path.basename(x).lower() == "train_set.csv" else 1,
            len(x)
        )
    )

    return candidates[0]


# ============================================================
# 2. 读取数据
# ============================================================
def load_news_dataframe():
    data_path = find_dataset()

    print("\n[1/9] 正在读取数据：{}".format(data_path))

    # 天池原始文件通常使用制表符分隔
    try:
        df = pd.read_csv(data_path, sep="\t")
    except Exception:
        df = pd.read_csv(data_path)

    # 若误读为单列，尝试逗号分隔
    if len(df.columns) == 1:
        df = pd.read_csv(data_path)

    required = {"label", "text"}
    missing = required.difference(set(df.columns))

    if missing:
        raise ValueError(
            "数据必须包含 label 和 text 两列，当前字段为：{}".format(
                df.columns.tolist()
            )
        )

    df = df[["label", "text"]].copy()
    df["label"] = df["label"].astype(np.int64)
    df["text"] = df["text"].fillna("").astype(str)

    if MAX_SAMPLES is not None and len(df) > MAX_SAMPLES:
        df = df.sample(
            n=MAX_SAMPLES,
            random_state=RANDOM_SEED,
            stratify=df["label"] if hasattr(df, "sample") else None
        ).reset_index(drop=True)

    print("原始数据形状：{}".format(df.shape))
    print("类别标签：{}".format(sorted(df["label"].unique().tolist())))

    return data_path, df


# ============================================================
# 3. 文本解析
# ============================================================
def parse_texts(df):
    """
    将空格分隔的匿名字符编号序列转换为定长整数矩阵。

    原始匿名字符编号可能包含 0，因此统一加 1：
        0 作为 PAD
        原始 token k 映射为 k+1
    """
    print("\n[2/9] 正在解析匿名字符序列...")

    n_samples = len(df)
    sequences = np.zeros((n_samples, MAX_LEN), dtype=np.int32)
    lengths = np.zeros(n_samples, dtype=np.int32)
    raw_lengths = np.zeros(n_samples, dtype=np.int32)
    labels = df["label"].values.astype(np.int64)

    rng = np.random.RandomState(RANDOM_SEED)
    sample_count = min(TOKEN_FREQ_SAMPLE_SIZE, n_samples)
    freq_sample_indices = set(
        rng.choice(n_samples, size=sample_count, replace=False).tolist()
    )
    token_counter = Counter()

    max_token_id = 0

    text_values = df["text"].values

    for i, text in enumerate(text_values):
        tokens = np.fromstring(text, dtype=np.int32, sep=" ")

        if tokens.size == 0:
            tokens = np.asarray([0], dtype=np.int32)

        raw_lengths[i] = int(tokens.size)

        current_max = int(tokens.max())
        if current_max > max_token_id:
            max_token_id = current_max

        if i in freq_sample_indices:
            token_counter.update(tokens.tolist())

        truncated = tokens[:MAX_LEN]
        seq_len = max(1, int(truncated.size))

        # 加 1，避免与 PAD=0 冲突
        sequences[i, :seq_len] = truncated[:seq_len] + 1
        lengths[i] = seq_len

        if (i + 1) % 20000 == 0 or (i + 1) == n_samples:
            print(
                "解析进度：{}/{} ({:.1f}%)".format(
                    i + 1,
                    n_samples,
                    100.0 * (i + 1) / n_samples
                )
            )

    vocab_size = max_token_id + 2

    print("定长序列矩阵：{}".format(sequences.shape))
    print("原始文本平均长度：{:.2f}".format(raw_lengths.mean()))
    print("原始文本最大长度：{}".format(raw_lengths.max()))
    print("词表大小（含 PAD）：{}".format(vocab_size))

    return sequences, lengths, raw_lengths, labels, vocab_size, token_counter


# ============================================================
# 4. 数据分析图
# ============================================================
def plot_data_analysis(labels, raw_lengths, token_counter):
    print("\n[3/9] 正在生成数据分析图...")

    unique_labels, counts = np.unique(labels, return_counts=True)

    # 图1：类别分布
    plt.figure(figsize=(10, 5))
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
            fontsize=8
        )

    save_figure("01_label_distribution.png")

    # 图2：文本长度分布
    upper = int(np.percentile(raw_lengths, 99))
    clipped = np.minimum(raw_lengths, upper)

    plt.figure(figsize=(9, 5))
    plt.hist(clipped, bins=60)
    plt.title("Text Length Distribution (Clipped at 99th Percentile)")
    plt.xlabel("Number of Anonymous Tokens")
    plt.ylabel("Number of Samples")
    plt.grid(alpha=0.2)

    save_figure("02_text_length_distribution.png")

    # 图3：各类别平均文本长度
    mean_lengths = []
    median_lengths = []

    for class_id in range(NUM_CLASSES):
        class_lengths = raw_lengths[labels == class_id]
        mean_lengths.append(float(class_lengths.mean()))
        median_lengths.append(float(np.median(class_lengths)))

    x = np.arange(NUM_CLASSES)
    width = 0.38

    plt.figure(figsize=(11, 5))
    plt.bar(x - width / 2.0, mean_lengths, width=width, label="Mean")
    plt.bar(x + width / 2.0, median_lengths, width=width, label="Median")
    plt.title("Text Length Statistics by Class")
    plt.xlabel("Class")
    plt.ylabel("Text Length")
    plt.xticks(x)
    plt.legend()

    save_figure("03_class_text_length_statistics.png")

    # 图4：高频匿名字符
    top_tokens = token_counter.most_common(20)

    token_ids = [str(item[0]) for item in top_tokens]
    token_counts = [item[1] for item in top_tokens]

    plt.figure(figsize=(12, 5))
    plt.bar(token_ids, token_counts)
    plt.title("Top 20 Anonymous Tokens")
    plt.xlabel("Anonymous Token ID")
    plt.ylabel("Frequency in Sampled Texts")
    plt.xticks(rotation=45)

    save_figure("04_top_tokens.png")


# ============================================================
# 5. 数据划分
# ============================================================
def split_indices(labels):
    print("\n[4/9] 正在按 8:2 划分 TrainSet/TestSet...")

    all_indices = np.arange(len(labels))

    train_full_idx, test_idx = train_test_split(
        all_indices,
        test_size=TEST_SIZE,
        random_state=RANDOM_SEED,
        stratify=labels
    )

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

    split_df = pd.DataFrame({
        "row_index": np.concatenate([train_idx, val_idx, test_idx]),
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

    return train_idx, val_idx, test_idx


# ============================================================
# 6. Dataset
# ============================================================
class NewsDataset(Dataset):
    def __init__(self, sequences, lengths, labels, indices):
        self.sequences = sequences
        self.lengths = lengths
        self.labels = labels
        self.indices = np.asarray(indices, dtype=np.int64)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item):
        idx = int(self.indices[item])

        sequence = torch.from_numpy(
            self.sequences[idx].astype(np.int64)
        )
        length = int(self.lengths[idx])
        label = int(self.labels[idx])

        return sequence, length, label, idx


def sorted_collate_fn(batch):
    """
    按长度降序排列，满足旧版 pack_padded_sequence 的要求。
    """
    batch = sorted(batch, key=lambda x: x[1], reverse=True)

    sequences = torch.stack([item[0] for item in batch], dim=0)
    lengths = torch.LongTensor([item[1] for item in batch])
    labels = torch.LongTensor([item[2] for item in batch])
    indices = torch.LongTensor([item[3] for item in batch])

    return sequences, lengths, labels, indices


# ============================================================
# 7. Embedding + BiLSTM + Attention
# ============================================================
class BiLSTMAttention(nn.Module):
    def __init__(
        self,
        vocab_size,
        embedding_dim,
        hidden_size,
        num_classes
    ):
        super(BiLSTMAttention, self).__init__()

        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim,
            padding_idx=0
        )

        self.embedding_dropout = nn.Dropout(p=0.20)

        self.bilstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
            bidirectional=True
        )

        self.attention = nn.Linear(hidden_size * 2, 1)

        self.classifier = nn.Sequential(
            nn.Linear(hidden_size * 2, 64),
            nn.ReLU(),
            nn.Dropout(p=0.35),
            nn.Linear(64, num_classes)
        )

    def forward(self, x, lengths, return_attention=False):
        # x: (batch, max_len)
        embedded = self.embedding(x)
        embedded = self.embedding_dropout(embedded)

        packed = pack_padded_sequence(
            embedded,
            lengths.cpu(),
            batch_first=True
        )

        packed_output, _ = self.bilstm(packed)

        lstm_output, _ = pad_packed_sequence(
            packed_output,
            batch_first=True
        )

        # lstm_output: (batch, actual_max_len, hidden*2)
        attention_scores = self.attention(lstm_output).squeeze(2)

        max_time = lstm_output.size(1)
        positions = torch.arange(0, max_time).long().to(
            lstm_output.device
        )
        mask = positions.unsqueeze(0) < lengths.to(
            lstm_output.device
        ).unsqueeze(1)

        attention_scores = attention_scores.masked_fill(
            mask == 0,
            -1e9
        )

        attention_weights = torch.softmax(attention_scores, dim=1)

        context = torch.sum(
            lstm_output * attention_weights.unsqueeze(2),
            dim=1
        )

        logits = self.classifier(context)

        if return_attention:
            return logits, attention_weights, context

        return logits


# ============================================================
# 8. 模型结构图
# ============================================================
def plot_model_structure():
    plt.figure(figsize=(15, 3))
    ax = plt.gca()
    ax.axis("off")

    blocks = [
        ("Input", "Anonymous token IDs\n(batch, 256)"),
        ("Embedding", "Vocabulary → 128D"),
        ("BiLSTM", "64 forward + 64 backward"),
        ("Attention", "Weighted sequence pooling"),
        ("Context", "128D document vector"),
        ("Classifier", "FC 128→64→14"),
        ("Softmax", "14 class probabilities")
    ]

    x_positions = np.linspace(0.05, 0.95, len(blocks))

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
                xy=(x_positions[i + 1] - 0.065, 0.55),
                xytext=(x + 0.065, 0.55),
                arrowprops=dict(
                    arrowstyle="->",
                    linewidth=1.2
                ),
                xycoords=ax.transAxes
            )

    plt.title("Architecture of Embedding-BiLSTM-Attention")
    save_figure("05_model_structure.png")


# ============================================================
# 9. 训练与验证
# ============================================================
class _NullContext(object):
    def __enter__(self):
        return None

    def __exit__(self, exc_type, exc_value, traceback):
        return False


def run_one_epoch(model, loader, criterion, device, optimizer=None):
    is_training = optimizer is not None

    if is_training:
        model.train()
        context = _NullContext()
    else:
        model.eval()
        context = torch.no_grad()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    with context:
        for sequences, lengths, labels, _ in loader:
            sequences = sequences.to(device)
            labels = labels.to(device)

            if is_training:
                optimizer.zero_grad()

            logits = model(sequences, lengths)
            loss = criterion(logits, labels)

            if is_training:
                loss.backward()

                # 防止 LSTM 梯度爆炸
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=5.0
                )

                optimizer.step()

            batch_size = labels.size(0)
            total_loss += float(loss.item()) * batch_size

            _, predicted = torch.max(logits.data, 1)
            total_correct += int((predicted == labels).sum().item())
            total_samples += int(batch_size)

    return (
        total_loss / float(total_samples),
        total_correct / float(total_samples)
    )


def train_model(
    model,
    train_loader,
    val_loader,
    class_weights,
    device
):
    print("\n[6/9] 开始训练模型...")

    criterion = nn.CrossEntropyLoss(
        weight=class_weights.to(device)
    )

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

    best_model_path = os.path.join(
        OUTPUT_DIR,
        "best_news_bilstm_attention.pth"
    )

    start_time = time.time()

    for epoch in range(EPOCHS):
        # 手动学习率衰减，兼容 PyTorch 1.1.0
        if epoch == 4:
            for group in optimizer.param_groups:
                group["lr"] = LEARNING_RATE * 0.3
        elif epoch == 6:
            for group in optimizer.param_groups:
                group["lr"] = LEARNING_RATE * 0.1

        train_loss, train_acc = run_one_epoch(
            model,
            train_loader,
            criterion,
            device,
            optimizer
        )

        val_loss, val_acc = run_one_epoch(
            model,
            val_loader,
            criterion,
            device,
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

    model.load_state_dict(
        torch.load(best_model_path, map_location=device)
    )

    history_df = pd.DataFrame(history)
    history_df.index = np.arange(1, len(history_df) + 1)
    history_df.index.name = "epoch"
    history_df.to_csv(
        os.path.join(OUTPUT_DIR, "training_history.csv"),
        encoding="utf-8-sig"
    )

    print("训练完成，用时：{:.2f} 秒".format(elapsed))
    print("最佳验证准确率：{:.6f}，对应 Epoch：{}".format(
        best_val_acc,
        best_epoch
    ))

    return model, history, best_epoch, best_val_acc, elapsed


# ============================================================
# 10. 测试与单样本损失示例
# ============================================================
def evaluate_test(model, test_loader, device):
    print("\n[7/9] 正在 TestSet 上评估最佳模型...")

    model.eval()
    softmax = nn.Softmax(dim=1)
    criterion_single = nn.CrossEntropyLoss(reduction="none")

    all_true = []
    all_pred = []
    all_indices = []
    all_prob = []

    first_example = None

    with torch.no_grad():
        for sequences, lengths, labels, indices in test_loader:
            sequences_device = sequences.to(device)
            labels_device = labels.to(device)

            logits, attention_weights, context = model(
                sequences_device,
                lengths,
                return_attention=True
            )

            probabilities = softmax(logits)
            _, predicted = torch.max(probabilities.data, 1)

            all_true.extend(labels.numpy().tolist())
            all_pred.extend(predicted.cpu().numpy().tolist())
            all_indices.extend(indices.numpy().tolist())
            all_prob.extend(probabilities.cpu().numpy().tolist())

            if first_example is None:
                sample_loss = criterion_single(
                    logits[:1],
                    labels_device[:1]
                )[0].item()

                length0 = int(lengths[0].item())

                first_example = {
                    "row_index": int(indices[0].item()),
                    "tokens": (
                        sequences[0, :length0].numpy() - 1
                    ).astype(np.int32),
                    "true_label": int(labels[0].item()),
                    "predicted_label": int(predicted[0].item()),
                    "logits": logits[0].cpu().numpy(),
                    "probabilities": probabilities[0].cpu().numpy(),
                    "attention": attention_weights[
                        0, :length0
                    ].cpu().numpy(),
                    "loss": float(sample_loss)
                }

    y_true = np.asarray(all_true, dtype=np.int64)
    y_pred = np.asarray(all_pred, dtype=np.int64)
    y_prob = np.asarray(all_prob, dtype=np.float32)
    row_indices = np.asarray(all_indices, dtype=np.int64)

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
        labels=list(range(NUM_CLASSES)),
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
        "row_index": row_indices,
        "true_label": y_true,
        "predicted_label": y_pred
    })

    for class_id in range(NUM_CLASSES):
        prediction_df[
            "prob_class_{}".format(class_id)
        ] = y_prob[:, class_id]

    prediction_df.to_csv(
        os.path.join(OUTPUT_DIR, "test_predictions.csv"),
        index=False,
        encoding="utf-8-sig"
    )

    save_single_sample_flow(first_example)

    return y_true, y_pred, first_example, {
        "accuracy": accuracy,
        "precision_macro": precision_macro,
        "recall_macro": recall_macro,
        "f1_macro": f1_macro,
        "precision_weighted": precision_weighted,
        "recall_weighted": recall_weighted,
        "f1_weighted": f1_weighted
    }


def save_single_sample_flow(example):
    true_class = example["true_label"]
    true_probability = float(
        example["probabilities"][true_class]
    )

    # CrossEntropyLoss = -log(p_true)
    manual_loss = -math.log(max(true_probability, 1e-12))

    content = (
        "Single Sample Forward-Flow Example\n"
        "==================================\n"
        "Original row index: {}\n"
        "Sequence length used by model: {}\n"
        "First 30 anonymous token IDs: {}\n"
        "True label: {}\n"
        "Predicted label: {}\n"
        "Logits: {}\n"
        "Softmax probabilities: {}\n"
        "Probability assigned to true class: {:.10f}\n"
        "CrossEntropyLoss from PyTorch: {:.10f}\n"
        "Manual calculation -log(p_true): {:.10f}\n"
    ).format(
        example["row_index"],
        len(example["tokens"]),
        example["tokens"][:30].tolist(),
        example["true_label"],
        example["predicted_label"],
        np.round(example["logits"], 6).tolist(),
        np.round(example["probabilities"], 6).tolist(),
        true_probability,
        example["loss"],
        manual_loss
    )

    write_text("single_sample_flow.txt", content)


# ============================================================
# 11. 结果图
# ============================================================
def plot_training_curves(history):
    print("\n[8/9] 正在生成训练结果图...")

    epochs = np.arange(1, len(history["train_loss"]) + 1)

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(
        epochs,
        history["train_loss"],
        marker="o",
        label="Training Loss"
    )
    plt.plot(
        epochs,
        history["val_loss"],
        marker="s",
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
        label="Training Accuracy"
    )
    plt.plot(
        epochs,
        history["val_acc"],
        marker="s",
        label="Validation Accuracy"
    )
    plt.title("Training and Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.xticks(epochs)
    plt.ylim(0.0, 1.02)
    plt.grid(alpha=0.25)
    plt.legend()

    save_figure("06_training_validation_curves.png")


def plot_confusion_matrices(y_true, y_pred):
    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=list(range(NUM_CLASSES))
    )

    row_sums = cm.sum(axis=1, keepdims=True).astype(np.float64)
    row_sums[row_sums == 0] = 1.0
    cm_norm = cm.astype(np.float64) / row_sums

    plt.figure(figsize=(18, 8))

    plt.subplot(1, 2, 1)
    plt.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.title("Confusion Matrix (Counts)")
    plt.colorbar()
    plt.xticks(np.arange(NUM_CLASSES), np.arange(NUM_CLASSES))
    plt.yticks(np.arange(NUM_CLASSES), np.arange(NUM_CLASSES))
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")

    max_count = max(1, int(cm.max()))

    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            if cm[i, j] > 0:
                plt.text(
                    j,
                    i,
                    str(int(cm[i, j])),
                    ha="center",
                    va="center",
                    fontsize=5,
                    color=(
                        "white"
                        if cm[i, j] > max_count / 2.0
                        else "black"
                    )
                )

    plt.subplot(1, 2, 2)
    plt.imshow(
        cm_norm,
        interpolation="nearest",
        cmap=plt.cm.Blues,
        vmin=0.0,
        vmax=1.0
    )
    plt.title("Confusion Matrix (Normalized)")
    plt.colorbar()
    plt.xticks(np.arange(NUM_CLASSES), np.arange(NUM_CLASSES))
    plt.yticks(np.arange(NUM_CLASSES), np.arange(NUM_CLASSES))
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")

    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            value = cm_norm[i, j]
            if value >= 0.005:
                plt.text(
                    j,
                    i,
                    "{:.1%}".format(value),
                    ha="center",
                    va="center",
                    fontsize=5,
                    color="white" if value > 0.5 else "black"
                )

    save_figure("07_confusion_matrices.png")

    pd.DataFrame(
        cm,
        index=["true_{}".format(i) for i in range(NUM_CLASSES)],
        columns=["pred_{}".format(i) for i in range(NUM_CLASSES)]
    ).to_csv(
        os.path.join(OUTPUT_DIR, "confusion_matrix_counts.csv"),
        encoding="utf-8-sig"
    )


def plot_attention_example(example):
    attention = example["attention"]
    tokens = example["tokens"]

    positions = np.arange(len(attention))

    plt.figure(figsize=(13, 5))
    plt.plot(positions, attention, linewidth=1.5)
    plt.title(
        "Attention Weights of One Test Sample "
        "(True={}, Predicted={})".format(
            example["true_label"],
            example["predicted_label"]
        )
    )
    plt.xlabel("Token Position")
    plt.ylabel("Attention Weight")
    plt.grid(alpha=0.25)

    # 标记注意力最高的 10 个位置
    top_k = min(10, len(attention))
    top_positions = np.argsort(attention)[-top_k:]

    for pos in top_positions:
        plt.scatter(pos, attention[pos], s=28)
        plt.text(
            pos,
            attention[pos],
            " {}".format(int(tokens[pos])),
            fontsize=7
        )

    save_figure("08_attention_example.png")


# ============================================================
# 12. 主程序
# ============================================================
def main():
    set_seed(RANDOM_SEED)
    ensure_dir(OUTPUT_DIR)

    cpu_count = os.cpu_count() if hasattr(os, "cpu_count") else 1
    thread_count = max(1, min(8, cpu_count or 1))
    torch.set_num_threads(thread_count)

    print("=" * 78)
    print("新闻文本分类：和鲸社区一键运行最终版")
    print("Python：{}".format(sys.version.split()[0]))
    print("PyTorch：{}".format(torch.__version__))
    print("CUDA 可用：{}".format(torch.cuda.is_available()))
    print("CPU 线程数：{}".format(thread_count))
    print("输出目录：{}".format(OUTPUT_DIR))
    print("=" * 78)

    data_path, df = load_news_dataframe()

    sequences, lengths, raw_lengths, labels, vocab_size, token_counter = (
        parse_texts(df)
    )

    # 释放原始长文本占用的内存
    del df

    plot_data_analysis(labels, raw_lengths, token_counter)

    train_idx, val_idx, test_idx = split_indices(labels)

    print("\n[5/9] 正在构建 DataLoader 与模型...")

    train_dataset = NewsDataset(
        sequences,
        lengths,
        labels,
        train_idx
    )
    val_dataset = NewsDataset(
        sequences,
        lengths,
        labels,
        val_idx
    )
    test_dataset = NewsDataset(
        sequences,
        lengths,
        labels,
        test_idx
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        collate_fn=sorted_collate_fn
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        collate_fn=sorted_collate_fn
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        collate_fn=sorted_collate_fn
    )

    class_counts = np.bincount(
        labels[train_idx],
        minlength=NUM_CLASSES
    ).astype(np.float32)

    class_weights_np = np.sqrt(
        class_counts.sum() / np.maximum(class_counts, 1.0)
    )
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

    model = BiLSTMAttention(
        vocab_size=vocab_size,
        embedding_dim=EMBEDDING_DIM,
        hidden_size=HIDDEN_SIZE,
        num_classes=NUM_CLASSES
    ).to(device)

    model_text = (
        "Model:\n{}\n\n"
        "Input shape: (batch_size, {})\n"
        "Vocabulary size: {}\n"
        "Embedding dimension: {}\n"
        "BiLSTM hidden size per direction: {}\n"
        "Output classes: {}\n"
    ).format(
        model,
        MAX_LEN,
        vocab_size,
        EMBEDDING_DIM,
        HIDDEN_SIZE,
        NUM_CLASSES
    )

    write_text("model_summary.txt", model_text)
    plot_model_structure()

    model, history, best_epoch, best_val_acc, train_seconds = train_model(
        model,
        train_loader,
        val_loader,
        class_weights,
        device
    )

    y_true, y_pred, first_example, metrics = evaluate_test(
        model,
        test_loader,
        device
    )

    plot_training_curves(history)
    plot_confusion_matrices(y_true, y_pred)
    plot_attention_example(first_example)

    final_summary = (
        "Experiment: News Text Classification\n"
        "Environment: Heywhale Community\n"
        "Dataset: {}\n"
        "Python: {}\n"
        "PyTorch: {}\n"
        "Device: {}\n"
        "Random Seed: {}\n"
        "TrainSet/TestSet: 80%/20%\n"
        "Maximum Sequence Length: {}\n"
        "Vocabulary Size: {}\n"
        "Model: Embedding + BiLSTM + Attention\n"
        "Best Epoch: {}\n"
        "Best Validation Accuracy: {:.6f}\n"
        "Test Accuracy: {:.6f}\n"
        "Macro Precision: {:.6f}\n"
        "Macro Recall: {:.6f}\n"
        "Macro F1: {:.6f}\n"
        "Weighted F1: {:.6f}\n"
        "Training Time (seconds): {:.2f}\n"
    ).format(
        data_path,
        sys.version.split()[0],
        torch.__version__,
        str(device),
        RANDOM_SEED,
        MAX_LEN,
        vocab_size,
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

    print("\n[9/9] 全部完成。")
    print("=" * 78)
    print(final_summary)
    print("所有结果已保存到：{}".format(OUTPUT_DIR))
    print("=" * 78)


if __name__ == "__main__":
    main()
