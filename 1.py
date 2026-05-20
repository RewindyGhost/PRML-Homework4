import os
import sys
import random
import math
import glob
import argparse
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import matplotlib.pyplot as plt

# ======================== 全局常量定义 ========================
PAD_TOKEN = 0
START_TOKEN = 1
END_TOKEN = 2

# ======================== 基础工具函数 ========================
def fix_random_seed(random_seed):
    """固定随机种子，保证实验可复现"""
    random.seed(random_seed)
    np.random.seed(random_seed)
    torch.manual_seed(random_seed)
    torch.cuda.manual_seed_all(random_seed)

# ======================== 学习率调度函数 ========================
def transformer_learning_rate(step_cnt, dim_model, warmup_steps, scale_factor=1.0):
    """Transformer专用学习率计算，支持预热阶段"""
    if step_cnt == 0:
        step_cnt = 1
    return scale_factor * (dim_model ** -0.5) * min(step_cnt ** -0.5, step_cnt * warmup_steps ** -1.5)

# ======================== 掩码生成工具 ========================
def generate_subsequent_mask(seq_len, device):
    """生成解码器下三角掩码，防止看到未来信息"""
    mask = torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool, device=device))
    return mask.unsqueeze(0).unsqueeze(0)

def create_source_mask(source_seq):
    """生成源序列的填充掩码"""
    return (source_seq != PAD_TOKEN).unsqueeze(1).unsqueeze(2)

def create_target_mask(target_seq):
    """生成目标序列的填充+未来信息掩码"""
    padding_mask = (target_seq != PAD_TOKEN).unsqueeze(1).unsqueeze(2)
    sequence_mask = generate_subsequent_mask(target_seq.size(1), target_seq.device)
    return padding_mask & sequence_mask

# ======================== 多头注意力层 ========================
class MultiHeadAttentionLayer(nn.Module):
    def __init__(self, dim_model, head_count, drop_rate):
        super().__init__()
        assert dim_model % head_count == 0

        self.dim_k = dim_model // head_count
        self.head_count = head_count

        # 投影矩阵定义
        self.w_query = nn.Linear(dim_model, dim_model)
        self.w_key = nn.Linear(dim_model, dim_model)
        self.w_value = nn.Linear(dim_model, dim_model)
        self.w_out = nn.Linear(dim_model, dim_model)

        self.dropout = nn.Dropout(drop_rate)
        self.last_attention_weight = None

    def forward(self, query, key, value, mask=None):
        batch_num = query.size(0)

        # 线性变换 + 分头
        q = self.w_query(query).view(batch_num, -1, self.head_count, self.dim_k).transpose(1, 2)
        k = self.w_key(key).view(batch_num, -1, self.head_count, self.dim_k).transpose(1, 2)
        v = self.w_value(value).view(batch_num, -1, self.head_count, self.dim_k).transpose(1, 2)

        # 注意力分数计算
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.dim_k)

        # 掩码应用
        if mask is not None:
            attn_scores = attn_scores.masked_fill(~mask, -1e9)

        # softmax归一化
        attn_weights = torch.softmax(attn_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        self.last_attention_weight = attn_weights.detach()

        # 注意力输出拼接
        output = torch.matmul(attn_weights, v)
        output = output.transpose(1, 2).contiguous().view(batch_num, -1, self.head_count * self.dim_k)

        return self.w_out(output)

# ======================== 网络基础层 ========================
class FeedForwardNetwork(nn.Module):
    def __init__(self, dim_model, dim_ffn, drop_rate):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(dim_model, dim_ffn),
            nn.ReLU(),
            nn.Dropout(drop_rate),
            nn.Linear(dim_ffn, dim_model),
        )

    def forward(self, x):
        return self.network(x)

class ResidualNormLayer(nn.Module):
    def __init__(self, dim_model, drop_rate, residual_mode):
        super().__init__()
        self.layer_norm = nn.LayerNorm(dim_model)
        self.dropout = nn.Dropout(drop_rate)
        self.residual_mode = residual_mode

    def forward(self, x, sub_layer_func):
        # 多种残差+归一化组合模式
        if self.residual_mode == "standard":
            return self.layer_norm(x + self.dropout(sub_layer_func(x)))

        if self.residual_mode == "no_residual":
            return self.layer_norm(self.dropout(sub_layer_func(x)))

        if self.residual_mode == "no_layernorm":
            return x + self.dropout(sub_layer_func(x))

        if self.residual_mode == "no_residual_no_layernorm":
            return self.dropout(sub_layer_func(x))

        if self.residual_mode == "pre_norm":
            return x + self.dropout(sub_layer_func(self.layer_norm(x)))

        raise ValueError(f"不支持的残差模式: {self.residual_mode}")

class EncoderBlock(nn.Module):
    def __init__(self, dim_model, head_count, dim_ffn, drop_rate, residual_mode):
        super().__init__()
        self.self_attn = MultiHeadAttentionLayer(dim_model, head_count, drop_rate)
        self.ffn = FeedForwardNetwork(dim_model, dim_ffn, drop_rate)
        self.res_layer1 = ResidualNormLayer(dim_model, drop_rate, residual_mode)
        self.res_layer2 = ResidualNormLayer(dim_model, drop_rate, residual_mode)

    def forward(self, x, src_mask):
        x = self.res_layer1(x, lambda z: self.self_attn(z, z, z, src_mask))
        x = self.res_layer2(x, self.ffn)
        return x

class DecoderBlock(nn.Module):
    def __init__(self, dim_model, head_count, dim_ffn, drop_rate, residual_mode):
        super().__init__()
        self.self_attn = MultiHeadAttentionLayer(dim_model, head_count, drop_rate)
        self.cross_attn = MultiHeadAttentionLayer(dim_model, head_count, drop_rate)
        self.ffn = FeedForwardNetwork(dim_model, dim_ffn, drop_rate)

        self.res_layer1 = ResidualNormLayer(dim_model, drop_rate, residual_mode)
        self.res_layer2 = ResidualNormLayer(dim_model, drop_rate, residual_mode)
        self.res_layer3 = ResidualNormLayer(dim_model, drop_rate, residual_mode)

    def forward(self, x, memory, src_mask, tgt_mask):
        x = self.res_layer1(x, lambda z: self.self_attn(z, z, z, tgt_mask))
        x = self.res_layer2(x, lambda z: self.cross_attn(z, memory, memory, src_mask))
        x = self.res_layer3(x, self.ffn)
        return x

class StackedEncoder(nn.Module):
    def __init__(self, layer_num, dim_model, head_count, dim_ffn, drop_rate, residual_mode):
        super().__init__()
        self.layers = nn.ModuleList(
            [EncoderBlock(dim_model, head_count, dim_ffn, drop_rate, residual_mode) for _ in range(layer_num)]
        )

    def forward(self, x, src_mask):
        for layer in self.layers:
            x = layer(x, src_mask)
        return x

class StackedDecoder(nn.Module):
    def __init__(self, layer_num, dim_model, head_count, dim_ffn, drop_rate, residual_mode):
        super().__init__()
        self.layers = nn.ModuleList(
            [DecoderBlock(dim_model, head_count, dim_ffn, drop_rate, residual_mode) for _ in range(layer_num)]
        )

    def forward(self, x, memory, src_mask, tgt_mask):
        for layer in self.layers:
            x = layer(x, memory, src_mask, tgt_mask)
        return x

# ======================== 位置编码模块 ========================
class TokenEmbeddingLayer(nn.Module):
    def __init__(self, vocab_size, dim_model):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, dim_model, padding_idx=PAD_TOKEN)
        self.dim_model = dim_model

    def forward(self, x):
        return self.embedding(x) * math.sqrt(self.dim_model)

class EmptyPosEncoding(nn.Module):
    def __init__(self, dim_model, drop_rate, max_seq_len):
        super().__init__()
        self.dropout = nn.Dropout(drop_rate)

    def forward(self, x):
        return self.dropout(x)

class SimplePosEncoding(nn.Module):
    def __init__(self, dim_model, drop_rate, max_seq_len):
        super().__init__()
        self.linear = nn.Linear(1, dim_model)
        self.dropout = nn.Dropout(drop_rate)
        self.max_seq_len = max_seq_len

    def forward(self, x):
        pos = torch.arange(x.size(1), device=x.device).float()
        pos = (pos / max(1, self.max_seq_len)).view(1, -1, 1)
        return self.dropout(x + self.linear(pos))

class LearnablePosEncoding(nn.Module):
    def __init__(self, dim_model, drop_rate, max_seq_len):
        super().__init__()
        self.pos_emb = nn.Embedding(max_seq_len, dim_model)
        self.dropout = nn.Dropout(drop_rate)

    def forward(self, x):
        pos = torch.arange(x.size(1), device=x.device).unsqueeze(0)
        return self.dropout(x + self.pos_emb(pos))

class SinusoidalPosEncoding(nn.Module):
    def __init__(self, dim_model, drop_rate, max_seq_len):
        super().__init__()
        self.dropout = nn.Dropout(drop_rate)

        # 正弦位置编码公式实现
        pe = torch.zeros(max_seq_len, dim_model)
        position = torch.arange(0, max_seq_len).float().unsqueeze(1)
        div_term = torch.exp(torch.arange(0, dim_model, 2).float() * (-math.log(10000.0) / dim_model))

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term[: pe[:, 1::2].shape[1]])
        self.register_buffer("pos_enc", pe.unsqueeze(0))

    def forward(self, x):
        return self.dropout(x + self.pos_enc[:, : x.size(1)])

def build_pos_encoding(enc_type, dim_model, drop_rate, max_seq_len):
    """根据类型构建对应的位置编码"""
    if enc_type == "none":
        return EmptyPosEncoding(dim_model, drop_rate, max_seq_len)
    if enc_type == "simple":
        return SimplePosEncoding(dim_model, drop_rate, max_seq_len)
    if enc_type == "learned":
        return LearnablePosEncoding(dim_model, drop_rate, max_seq_len)
    if enc_type == "sinusoidal":
        return SinusoidalPosEncoding(dim_model, drop_rate, max_seq_len)
    raise ValueError(f"不支持的位置编码类型: {enc_type}")

# ======================== 数据集构建 ========================
class SequenceReverseDataset(Dataset):
    def __init__(self, sample_num, min_len, max_len, vocab_size, seed_val):
        self.data = []
        rng = np.random.default_rng(seed_val)

        for _ in range(sample_num):
            seq_len = int(rng.integers(min_len, max_len + 1))
            raw_seq = rng.integers(3, vocab_size, size=seq_len).tolist()

            # 源序列+填充
            src_seq = raw_seq + [PAD_TOKEN] * (max_len - seq_len)
            # 目标序列：开始符+反转序列+结束符+填充
            rev_seq = list(reversed(raw_seq))
            tgt_seq = [START_TOKEN] + rev_seq + [END_TOKEN] + [PAD_TOKEN] * (max_len - seq_len)

            self.data.append(
                (torch.tensor(src_seq, dtype=torch.long), torch.tensor(tgt_seq, dtype=torch.long))
            )

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]

def build_data_loaders(config):
    """构建训练/验证/测试数据集加载器"""
    train_dataset = SequenceReverseDataset(
        config.train_size, config.train_min_len, config.train_max_len, config.vocab_size, config.seed
    )
    val_dataset = SequenceReverseDataset(
        config.valid_size, config.train_min_len, config.train_max_len, config.vocab_size, config.seed + 1
    )
    test_id_dataset = SequenceReverseDataset(
        config.test_size, config.train_min_len, config.train_max_len, config.vocab_size, config.seed + 2
    )
    test_ood_dataset = SequenceReverseDataset(
        config.test_size, config.ood_min_len, config.ood_max_len, config.vocab_size, config.seed + 3
    )

    # 数据加载器
    train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config.batch_size, shuffle=False)
    test_id_loader = DataLoader(test_id_dataset, batch_size=config.batch_size, shuffle=False)
    test_ood_loader = DataLoader(test_ood_dataset, batch_size=config.batch_size, shuffle=False)

    return train_loader, val_loader, test_id_loader, test_ood_loader

# ======================== 训练与评估引擎 ========================
def train_single_epoch(model, data_loader, optimizer, lr_scheduler, loss_fn, device, grad_clip):
    """单轮训练逻辑"""
    model.train()
    total_loss = 0.0
    total_valid_tokens = 0
    grad_norm_list = []

    for src, tgt in tqdm(data_loader, leave=False):
        src = src.to(device)
        tgt = tgt.to(device)

        tgt_input = tgt[:, :-1]
        tgt_label = tgt[:, 1:]

        logits = model(src, tgt_input)
        valid_token_num = (tgt_label != PAD_TOKEN).sum()

        # 损失计算
        loss_sum = loss_fn(logits.reshape(-1, logits.size(-1)), tgt_label.reshape(-1))
        loss = loss_sum / valid_token_num

        if not torch.isfinite(loss):
            return float("nan"), float("nan")

        # 反向传播
        optimizer.zero_grad(set_to_none=True)
        loss.backward()

        # 梯度裁剪
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        lr_scheduler.step()

        total_loss += loss_sum.item()
        total_valid_tokens += valid_token_num.item()
        grad_norm_list.append(float(grad_norm))

    return total_loss / total_valid_tokens, float(np.mean(grad_norm_list))

@torch.no_grad()
def greedy_generate(model, src, max_seq_len, device):
    """贪心解码生成序列"""
    model.eval()
    src_mask = create_source_mask(src)
    memory = model.encode_features(src, src_mask)

    # 初始化生成序列
    gen_seq = torch.full((src.size(0), 1), START_TOKEN, dtype=torch.long, device=device)

    for _ in range(max_seq_len - 1):
        tgt_mask = create_target_mask(gen_seq)
        output = model.decode_features(gen_seq, memory, src_mask, tgt_mask)
        logits = model.classifier(output[:, -1])
        next_token = torch.argmax(logits, dim=-1, keepdim=True)
        gen_seq = torch.cat([gen_seq, next_token], dim=1)

    return gen_seq

@torch.no_grad()
def eval_model(model, data_loader, loss_fn, device):
    """模型评估，计算损失与准确率"""
    model.eval()
    total_loss = 0.0
    total_valid_tokens = 0

    teacher_correct = 0
    teacher_total = 0

    greedy_correct = 0
    greedy_total = 0
    seq_correct = 0
    seq_total = 0

    for src, tgt in data_loader:
        src = src.to(device)
        tgt = tgt.to(device)

        tgt_input = tgt[:, :-1]
        tgt_label = tgt[:, 1:]

        logits = model(src, tgt_input)
        valid_token_num = (tgt_label != PAD_TOKEN).sum()

        loss_sum = loss_fn(logits.reshape(-1, logits.size(-1)), tgt_label.reshape(-1))
        total_loss += loss_sum.item()
        total_valid_tokens += valid_token_num.item()

        # 教师强制准确率
        pred_teacher = torch.argmax(logits, dim=-1)
        mask = tgt_label != PAD_TOKEN
        teacher_correct += ((pred_teacher == tgt_label) & mask).sum().item()
        teacher_total += mask.sum().item()

        # 贪心解码准确率
        pred_greedy = greedy_generate(model, src, tgt.size(1), device)
        pred_label = pred_greedy[:, 1:]
        true_label = tgt[:, 1:]

        mask = true_label != PAD_TOKEN
        greedy_correct += ((pred_label == true_label) & mask).sum().item()
        greedy_total += mask.sum().item()

        # 序列完全匹配准确率
        seq_match = ((pred_label == true_label) | ~mask).all(dim=1)
        seq_correct += seq_match.sum().item()
        seq_total += src.size(0)

    return {
        "loss": total_loss / total_valid_tokens,
        "teacher_token_acc": teacher_correct / max(1, teacher_total),
        "greedy_token_acc": greedy_correct / max(1, greedy_total),
        "sequence_acc": seq_correct / max(1, seq_total),
    }

# ======================== Transformer模型定义 ========================
class TransformerSeq2SeqModel(nn.Module):
    def __init__(
        self, vocab_size, dim_model, head_count, layer_num, dim_ffn,
        drop_rate, pos_enc_type, residual_mode, max_seq_len
    ):
        super().__init__()

        # 词嵌入层
        self.src_emb = TokenEmbeddingLayer(vocab_size, dim_model)
        self.tgt_emb = TokenEmbeddingLayer(vocab_size, dim_model)

        # 位置编码
        self.src_pos_enc = build_pos_encoding(pos_enc_type, dim_model, drop_rate, max_seq_len)
        self.tgt_pos_enc = build_pos_encoding(pos_enc_type, dim_model, drop_rate, max_seq_len)

        # 编码器和解码器
        self.encoder = StackedEncoder(layer_num, dim_model, head_count, dim_ffn, drop_rate, residual_mode)
        self.decoder = StackedDecoder(layer_num, dim_model, head_count, dim_ffn, drop_rate, residual_mode)
        self.classifier = nn.Linear(dim_model, vocab_size)

        # 参数初始化
        self.init_model_weights()

    def init_model_weights(self):
        """Xavier均匀初始化权重"""
        for param in self.parameters():
            if param.dim() > 1:
                nn.init.xavier_uniform_(param)

    def encode_features(self, src, src_mask):
        """编码器前向传播"""
        x = self.src_pos_enc(self.src_emb(src))
        return self.encoder(x, src_mask)

    def decode_features(self, tgt, memory, src_mask, tgt_mask):
        """解码器前向传播"""
        x = self.tgt_pos_enc(self.tgt_emb(tgt))
        return self.decoder(x, memory, src_mask, tgt_mask)

    def forward(self, src, tgt_input):
        src_mask = create_source_mask(src)
        tgt_mask = create_target_mask(tgt_input)

        memory = self.encode_features(src, src_mask)
        output = self.decode_features(tgt_input, memory, src_mask, tgt_mask)

        return self.classifier(output)

# ======================== 实验管理 ========================
def build_transformer_model(config, pos_enc_type, residual_mode, device):
    """构建模型实例"""
    max_seq_len = config.ood_max_len + 2
    model = TransformerSeq2SeqModel(
        vocab_size=config.vocab_size,
        dim_model=config.d_model,
        head_count=config.num_heads,
        layer_num=config.num_layers,
        dim_ffn=config.d_ff,
        drop_rate=config.dropout,
        pos_enc_type=pos_enc_type,
        residual_mode=residual_mode,
        max_seq_len=max_seq_len,
    )
    return model.to(device)

def run_single_experiment(exp_name, pos_enc_type, residual_mode, config, loaders, device):
    """执行单组实验"""
    print(f"\n===== 实验：{exp_name} | 位置编码：{pos_enc_type} | 残差模式：{residual_mode} =====")
    train_loader, val_loader, test_id_loader, test_ood_loader = loaders

    fix_random_seed(config.seed)
    model = build_transformer_model(config, pos_enc_type, residual_mode, device)

    # 损失函数、优化器、学习率调度器
    loss_fn = nn.CrossEntropyLoss(ignore_index=PAD_TOKEN, reduction="sum")
    optimizer = torch.optim.Adam(
        model.parameters(), lr=1.0, betas=(0.9, 0.98), eps=1e-9
    )
    lr_scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda step: transformer_learning_rate(step, config.d_model, config.warmup, config.lr_factor),
    )

    train_history = []
    start_time = time.time()

    for epoch in range(1, config.epochs + 1):
        train_loss, grad_norm = train_single_epoch(
            model, train_loader, optimizer, lr_scheduler, loss_fn, device, config.clip_grad
        )
        val_stats = eval_model(model, val_loader, loss_fn, device)

        # 记录日志
        log_data = {
            "experiment": exp_name, "epoch": epoch, "train_loss": train_loss,
            "val_loss": val_stats["loss"], "val_teacher_acc": val_stats["teacher_token_acc"],
            "val_greedy_acc": val_stats["greedy_token_acc"], "val_seq_acc": val_stats["sequence_acc"],
            "grad_norm": grad_norm, "learning_rate": optimizer.param_groups[0]["lr"],
        }
        train_history.append(log_data)

        print(
            f"轮次 {epoch:02d} | 训练损失={train_loss:.4f} | 验证损失={val_stats['loss']:.4f} | "
            f"序列准确率={val_stats['sequence_acc']:.4f} | 梯度范数={grad_norm:.3f}"
        )

        if not np.isfinite(train_loss):
            break

    # 测试集评估
    test_id_res = eval_model(model, test_id_loader, loss_fn, device)
    test_ood_res = eval_model(model, test_ood_loader, loss_fn, device)
    total_time = time.time() - start_time

    # 实验总结
    summary = {
        "experiment": exp_name, "pos_encoding": pos_enc_type, "residual_mode": residual_mode,
        "total_epochs": len(train_history), "time_cost": total_time,
        "test_id_loss": test_id_res["loss"], "test_id_teacher_acc": test_id_res["teacher_token_acc"],
        "test_id_greedy_acc": test_id_res["greedy_token_acc"], "test_id_seq_acc": test_id_res["sequence_acc"],
        "test_ood_loss": test_ood_res["loss"], "test_ood_teacher_acc": test_ood_res["teacher_token_acc"],
        "test_ood_greedy_acc": test_ood_res["greedy_token_acc"], "test_ood_seq_acc": test_ood_res["sequence_acc"],
    }

    # 保存训练日志
    history_df = pd.DataFrame(train_history)
    history_path = os.path.join(config.output_dir, f"{exp_name}_train_log.csv")
    history_df.to_csv(history_path, index=False, encoding="utf-8-sig")

    return model, summary

def get_experiment_list(mode):
    """获取实验配置列表"""
    pos_exp_list = [
        ("pe_empty", "none", "standard"),
        ("pe_simple", "simple", "standard"),
        ("pe_learnable", "learned", "standard"),
        ("pe_sinusoidal", "sinusoidal", "standard"),
    ]

    residual_exp_list = [
        ("res_standard", "sinusoidal", "standard"),
        ("res_no_res", "sinusoidal", "no_residual"),
        ("res_no_norm", "sinusoidal", "no_layernorm"),
        ("res_no_res_norm", "sinusoidal", "no_residual_no_layernorm"),
    ]

    if mode == "base":
        return [("base_model", "sinusoidal", "standard")]
    if mode == "pe":
        return pos_exp_list
    if mode == "residual":
        return residual_exp_list
    if mode == "full":
        return pos_exp_list + residual_exp_list[1:]

    raise ValueError(f"不支持的实验模式: {mode}")

# ======================== 可视化工具 ========================
def plot_validation_loss(output_dir):
    """绘制验证损失曲线"""
    csv_files = glob.glob(os.path.join(output_dir, "*_train_log.csv"))
    if not csv_files:
        return

    plt.figure(figsize=(9, 5))
    for file in csv_files:
        df = pd.read_csv(file)
        if "val_loss" in df.columns:
            plt.plot(df["epoch"], df["val_loss"], label=df["experiment"].iloc[0])

    plt.xlabel("训练轮次")
    plt.ylabel("验证损失")
    plt.title("模型验证损失曲线")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "val_loss_curve.png"), dpi=200)
    plt.close()

# ======================== 主函数 ========================
def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp_mode", type=str, default="full", choices=["base", "pe", "residual", "full"])
    parser.add_argument("--output_dir", type=str, default="exp_results")

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--vocab_size", type=int, default=33)

    parser.add_argument("--train_size", type=int, default=12000)
    parser.add_argument("--valid_size", type=int, default=1000)
    parser.add_argument("--test_size", type=int, default=1000)

    parser.add_argument("--train_min_len", type=int, default=5)
    parser.add_argument("--train_max_len", type=int, default=20)
    parser.add_argument("--ood_min_len", type=int, default=21)
    parser.add_argument("--ood_max_len", type=int, default=40)

    parser.add_argument("--d_model", type=int, default=128)
    parser.add_argument("--num_heads", type=int, default=4)
    parser.add_argument("--num_layers", type=int, default=4)
    parser.add_argument("--d_ff", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.1)

    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=400)
    parser.add_argument("--lr_factor", type=float, default=1.0)
    parser.add_argument("--clip_grad", type=float, default=5.0)

    return parser.parse_args()

def main():
    config = parse_arguments()
    os.makedirs(config.output_dir, exist_ok=True)

    fix_random_seed(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("运行设备:", device)
    print("输出目录:", config.output_dir)

    data_loaders = build_data_loaders(config)
    experiment_list = get_experiment_list(config.exp_mode)

    result_summaries = []
    base_model = None

    for exp_name, pos_type, res_mode in experiment_list:
        model, summary = run_single_experiment(exp_name, pos_type, res_mode, config, data_loaders, device)
        result_summaries.append(summary)

        # 保存基线模型用于可视化
        if pos_type == "sinusoidal" and res_mode == "standard" and base_model is None:
            base_model = model

    # 保存实验总结果
    summary_df = pd.DataFrame(result_summaries)
    summary_path = os.path.join(config.output_dir, "experiment_summary.csv")
    summary_df.to_csv(summary_path, index=False, encoding="utf-8-sig")

    # 可视化
    plot_validation_loss(config.output_dir)
    if base_model is not None:
        _, _, test_id_loader, _ = data_loaders
        draw_attention_heatmap(
            base_model, test_id_loader, device,
            os.path.join(config.output_dir, "attention_heatmap.png")
        )

    print("\n实验总结已保存至:", summary_path)
    print(summary_df)

if __name__ == "__main__":
    main()