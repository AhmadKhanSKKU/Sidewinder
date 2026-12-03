# src/advGenerate/train_pandora_seq.py

import argparse
import os
import pickle
import random
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

try:
    from mamba_ssm import Mamba

    HAS_MAMBA_SSM = True
except ImportError:
    HAS_MAMBA_SSM = False


def set_all_seeds(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def append_markdown_report(
    report_md_path: str,
    dataset_name: str,
    model_name: str,
    attack_name: str,
    world_type: str,
    accuracy: float,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    target_names: list[str],
    labels: Optional[list[int]] = None,
    fpr_dict: Optional[dict] = None,
    agent_pov_accuracy: Optional[float] = None,
    calibrated_variance_threshold: Optional[float] = None,
):
    if not report_md_path:
        return
    os.makedirs(os.path.dirname(os.path.abspath(report_md_path)), exist_ok=True)
    file_exists = os.path.exists(report_md_path)

    report_dict = classification_report(
        y_true,
        y_pred,
        target_names=target_names,
        output_dict=True,
        labels=labels,
        zero_division=0,
    )

    with open(report_md_path, "a") as f:
        if not file_exists:
            f.write(f"# Training Classification Reports ({world_type.upper()})\n\n")

        f.write(
            f"### Dataset: `{dataset_name}` | World: `{world_type.upper()}` | Model: `{model_name}` | Attack: `{attack_name}`\n\n"
        )
        f.write(f"- **Test Accuracy**: `{accuracy * 100:.2f}%` (`{accuracy:.4f}`)\n")

        if calibrated_variance_threshold is not None:
            f.write(
                f"- **Calibrated Benign Variance Threshold**: `{calibrated_variance_threshold:.6f}`\n"
            )

        if agent_pov_accuracy is not None:
            f.write(
                f"- **Agent POV Accuracy (Unknown treated as Malicious)**: `{agent_pov_accuracy * 100:.2f}%` (`{agent_pov_accuracy:.4f}`)\n"
            )

        f.write("\n#### 1. Detailed Classification Report\n")
        f.write("| Class / Metric | Precision | Recall | F1-Score | FPR | Support |\n")
        f.write("| :--- | :--- | :--- | :--- | :--- | :--- |\n")

        for k, v in report_dict.items():
            if k in ["accuracy", "macro avg", "weighted avg"]:
                continue
            p = f"{v['precision']:.4f}"
            r = f"{v['recall']:.4f}"
            f1 = f"{v['f1-score']:.4f}"
            sup = f"{int(v['support'])}"
            fpr_str = f"{fpr_dict[k]:.4f}" if fpr_dict and k in fpr_dict else "-"
            f.write(f"| {k} | {p} | {r} | {f1} | {fpr_str} | {sup} |\n")

        f.write(
            f"| **Overall Accuracy** | | | **{accuracy:.4f}** | | **{len(y_true)}** |\n\n"
        )

        if world_type == "open_world":
            y_true_bin = np.where(y_true == 2, 1, y_true)
            y_pred_bin = np.where(y_pred == 2, 1, y_pred)

            agent_report = classification_report(
                y_true_bin,
                y_pred_bin,
                target_names=["Pass: Benign (0)", "Drop: Anomalous (1)"],
                output_dict=True,
                labels=[0, 1],
                zero_division=0,
            )

            cm_bin = confusion_matrix(y_true_bin, y_pred_bin, labels=[0, 1])
            tn, fp, fn, tp = cm_bin.ravel()
            # Benign misclassified & dropped (False Alarm Rate on Benign traffic)
            benign_drop_fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
            # Anomalous traffic falsely passed as Benign
            anom_pass_fpr = fn / (fn + tp) if (fn + tp) > 0 else 0.0

            # Known Malicious (1) recall specifically (excluding out-of-domain Unknowns)
            known_mal_mask = y_true == 1
            known_mal_recall = (
                float(np.mean(y_pred[known_mal_mask] != 0))
                if np.any(known_mal_mask)
                else 0.0
            )

            f.write(
                "#### 2. Agent Perspective Classification Report (Binary: Pass vs Drop)\n"
            )
            f.write(
                f"- **Benign Traffic Dropped (False Alarm Rate)**: `{benign_drop_fpr * 100:.2f}%` (`{fp}` / `{fp + tn}` flows)\n"
            )
            f.write(
                f"- **Known Malicious (`{attack_name}`) Stopped Rate**: `{known_mal_recall * 100:.2f}%`\n\n"
            )
            f.write(
                "| Class / Decision | Precision | Recall | F1-Score | FPR | Support |\n"
            )
            f.write("| :--- | :--- | :--- | :--- | :--- | :--- |\n")

            for k, v in agent_report.items():
                if k in ["accuracy", "macro avg", "weighted avg"]:
                    continue
                p = f"{v['precision']:.4f}"
                r = f"{v['recall']:.4f}"
                f1 = f"{v['f1-score']:.4f}"
                sup = f"{int(v['support'])}"
                # FPR for Pass: Benign (0) is anom_pass_fpr; FPR for Drop: Anomalous (1) is benign_drop_fpr
                fpr_val = (
                    f"{anom_pass_fpr:.4f}"
                    if "Benign" in k
                    else f"{benign_drop_fpr:.4f}"
                )
                f.write(f"| {k} | {p} | {r} | {f1} | {fpr_val} | {sup} |\n")

            f.write(
                f"| **Agent POV Accuracy** | | | **{agent_pov_accuracy:.4f}** | | **{len(y_true)}** |\n\n"
            )

        f.write("---\n\n")


def load_pandora_file(
    file_path: str, label: int, max_seq_len: int = 128
) -> Tuple[np.ndarray, np.ndarray]:
    if not os.path.exists(file_path):
        return np.empty((0, max_seq_len * 2), dtype=np.float32), np.empty(
            (0,), dtype=np.int64
        )

    X, y = [], []
    with open(file_path, "rb") as f:
        flows = pickle.load(f)
        for flow in flows:
            if isinstance(flow, tuple) and len(flow) == 2:
                seq_a = list(flow[0])
                seq_b = list(flow[1])
            elif isinstance(flow, dict):
                seq_a = list(flow.get("ipds", []))
                seq_b = list(flow.get("sizes", []))
            else:
                continue

            if len(seq_a) > 0 and len(seq_b) > 0:
                if np.mean(seq_a) > np.mean(seq_b):
                    sizes, ipds = seq_a, seq_b
                else:
                    ipds, sizes = seq_a, seq_b
            else:
                ipds, sizes = seq_a, seq_b

            feature_row = []
            for i in range(max_seq_len):
                ipd_val = float(ipds[i]) if i < len(ipds) else 0.0
                size_val = float(sizes[i]) if i < len(sizes) else 0.0
                feature_row.extend([ipd_val, size_val])

            X.append(feature_row)
            y.append(label)

    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int64)


def load_cross_dataset_unknowns_pandora(
    current_malicious_pkl: str,
    benign_pkl: str,
    assigned_label: int = 2,
    target_unknown_cap: int = 2000,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    current_dir = os.path.dirname(os.path.abspath(current_malicious_pkl))
    target_attack_file = os.path.basename(current_malicious_pkl)
    dataset_name = os.path.basename(current_dir).lower()
    parent_dir = os.path.dirname(current_dir)

    if "cic2023" in dataset_name:
        target_alt_names = ["cic2025", "TTDF"]
    elif "cic2025" in dataset_name:
        target_alt_names = ["TTDF", "cic2023"]
    else:
        target_alt_names = ["cic2023", "cic2025"]

    alt_dirs = [
        os.path.join(parent_dir, name)
        for name in target_alt_names
        if os.path.exists(os.path.join(parent_dir, name))
    ]

    attack_lower = target_attack_file.lower()
    excluded_patterns = [target_attack_file, os.path.basename(benign_pkl)]
    if "ddos" in attack_lower:
        excluded_patterns.append("dos.pkl")
    elif "dos" in attack_lower:
        excluded_patterns.append("ddos.pkl")
    elif "web" in attack_lower:
        excluded_patterns.append("spoofing.pkl")
    elif "spoofing" in attack_lower:
        excluded_patterns.append("web.pkl")

    unknown_X_list, unknown_y_list = [], []
    search_dirs = alt_dirs if alt_dirs else [current_dir]

    all_candidate_files = []
    for s_dir in search_dirs:
        for f in sorted(os.listdir(s_dir)):
            if f.endswith(".pkl") and not any(
                ex in f.lower() for ex in excluded_patterns
            ):
                all_candidate_files.append(os.path.join(s_dir, f))

    if all_candidate_files:
        per_file_cap = max(100, target_unknown_cap // len(all_candidate_files))
        for unk_path in all_candidate_files:
            X_u, _ = load_pandora_file(unk_path, label=assigned_label)
            if len(X_u) > 0:
                if len(X_u) > per_file_cap:
                    indices = rng.choice(len(X_u), per_file_cap, replace=False)
                    X_u = X_u[indices]
                unknown_X_list.append(X_u)
                unknown_y_list.extend([assigned_label] * len(X_u))

    if unknown_X_list:
        return np.vstack(unknown_X_list), np.array(unknown_y_list)
    return np.empty((0, 256), dtype=np.float32), np.empty((0,), dtype=np.int64)


class Expert(nn.Module):
    def __init__(self, d_model: int, dropout_rate: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, 2 * d_model),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(2 * d_model, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MoE(nn.Module):
    def __init__(self, d_model: int, num_experts: int = 4, dropout_rate: float = 0.1):
        super().__init__()
        self.experts = nn.ModuleList(
            [Expert(d_model, dropout_rate) for _ in range(num_experts)]
        )
        self.gate = nn.Linear(d_model, num_experts)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scores = torch.softmax(self.gate(x), dim=-1)
        outputs = torch.stack([e(x) for e in self.experts], dim=-1)
        return torch.einsum("bse,bsde->bsd", scores, outputs)


class MambaBlock(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        if HAS_MAMBA_SSM:
            self.mamba = Mamba(d_model=d_model, d_state=16, d_conv=4, expand=2)
        else:
            self.conv1d = nn.Conv1d(
                in_channels=d_model,
                out_channels=d_model,
                kernel_size=4,
                padding=3,
                groups=d_model,
            )
            self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if HAS_MAMBA_SSM:
            return self.mamba(x)
        else:
            x_t = x.transpose(1, 2)
            x_conv = self.conv1d(x_t)[:, :, : x.shape[1]]
            return self.out_proj(x_conv.transpose(1, 2))


class MambaMoEBlock(nn.Module):
    def __init__(self, d_model: int, num_experts: int = 4, dropout_rate: float = 0.1):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.mamba = MambaBlock(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.moe = MoE(d_model, num_experts, dropout_rate)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.mamba(self.ln1(x))
        x = x + self.moe(self.ln2(x))
        return x


class CrossAttentionFusion(nn.Module):
    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__()
        self.cross_attn_A = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.cross_attn_B = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(d_model * 2, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model * 2),
        )
        self.ln = nn.LayerNorm(d_model * 2)

    def forward(self, z_A: torch.Tensor, z_B: torch.Tensor) -> torch.Tensor:
        z_A_seq, z_B_seq = z_A.unsqueeze(1), z_B.unsqueeze(1)
        z_A_prime, _ = self.cross_attn_A(query=z_A_seq, key=z_B_seq, value=z_B_seq)
        z_B_prime, _ = self.cross_attn_B(query=z_B_seq, key=z_A_seq, value=z_A_seq)
        fused = torch.cat([z_A_prime.squeeze(1), z_B_prime.squeeze(1)], dim=1)
        return self.ln(fused + self.ffn(fused))


class ProbabilisticSequenceEncoder(nn.Module):
    def __init__(
        self,
        in_channels: int,
        d_model: int,
        num_blocks: int,
        num_experts: int,
        dropout_rate: float = 0.1,
    ):
        super().__init__()
        self.embedding = nn.Linear(in_channels, d_model)
        self.encoder_blocks = nn.Sequential(
            *[
                MambaMoEBlock(d_model, num_experts, dropout_rate)
                for _ in range(num_blocks)
            ]
        )
        self.dropout = nn.Dropout(dropout_rate)
        self.fc_mu = nn.Linear(d_model, d_model)
        self.fc_logvar = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x_embedded = self.embedding(x)
        x_encoded = self.encoder_blocks(x_embedded)
        x_encoded = x_encoded.mean(dim=1)
        x_encoded = self.dropout(x_encoded)

        mu = self.fc_mu(x_encoded)
        logvar = self.fc_logvar(x_encoded)
        return mu, logvar


class PandoraSeq(nn.Module):
    def __init__(
        self,
        d_model: int = 64,
        num_blocks: int = 2,
        num_experts: int = 4,
        dropout_rate: float = 0.1,
        n_heads: int = 4,
        num_classes: int = 2,
    ):
        super().__init__()
        self.d_model = d_model
        self.num_classes = num_classes

        self.temporal_encoder = ProbabilisticSequenceEncoder(
            1, d_model, num_blocks, num_experts, dropout_rate
        )
        self.volumetric_encoder = ProbabilisticSequenceEncoder(
            1, d_model, num_blocks, num_experts, dropout_rate
        )

        self.fusion = CrossAttentionFusion(d_model, n_heads)

        self.classifier = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.ReLU(),
            nn.Linear(d_model, num_classes),
        )

        nn.init.zeros_(self.temporal_encoder.fc_logvar.weight)
        nn.init.zeros_(self.temporal_encoder.fc_logvar.bias)
        nn.init.zeros_(self.volumetric_encoder.fc_logvar.weight)
        nn.init.zeros_(self.volumetric_encoder.fc_logvar.bias)

    def encode(self, x_temporal: torch.Tensor, x_volumetric: torch.Tensor):
        mu_temp, logvar_temp = self.temporal_encoder(x_temporal)
        mu_vol, logvar_vol = self.volumetric_encoder(x_volumetric)

        fused_mu_intermediate = self.fusion(mu_temp, mu_vol)
        fused_logvar = torch.cat([logvar_temp, logvar_vol], dim=1)
        fused_logvar = torch.clamp(fused_logvar, min=-10.0, max=10.0)

        return fused_mu_intermediate, fused_logvar

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor):
        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            return mu + eps * std
        return mu

    def forward(self, x: torch.Tensor):
        batch_size = x.size(0)
        x_reshaped = x.view(batch_size, 128, 2)
        x_temporal = x_reshaped[:, :, 0].unsqueeze(-1)
        x_volumetric = x_reshaped[:, :, 1].unsqueeze(-1)

        mu, logvar = self.encode(x_temporal, x_volumetric)
        z = self.reparameterize(mu, logvar)
        logits = self.classifier(z)

        return logits, mu, logvar

    def forward_with_uncertainty(
        self, x: torch.Tensor, mc_samples: int = 20, temperature: float = 1.0
    ):
        batch_size = x.size(0)
        x_reshaped = x.view(batch_size, 128, 2)
        x_temporal = x_reshaped[:, :, 0].unsqueeze(-1)
        x_volumetric = x_reshaped[:, :, 1].unsqueeze(-1)

        mu, logvar = self.encode(x_temporal, x_volumetric)
        std = torch.exp(0.5 * logvar)

        eps = torch.randn((mc_samples, *std.shape), device=std.device, dtype=std.dtype)
        z_samples = mu.unsqueeze(0) + eps * std.unsqueeze(0)
        logits = self.classifier(z_samples)
        probs_stack = torch.softmax(logits / temperature, dim=-1)

        mean_probs = probs_stack.mean(dim=0)
        total_variance = probs_stack.var(dim=0).mean(dim=-1)
        return mean_probs, total_variance


def train_pandora_seq(
    world_type: str,
    benign_pkl: str,
    malicious_pkl: str,
    model_out: str,
    mc_samples: int = 20,
    report_md: Optional[str] = None,
    target_benign_fpr: float = 0.05,
    seed: int = 42,
):
    set_all_seeds(seed)
    save_dir = os.path.dirname(model_out)
    os.makedirs(save_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    X_ben, y_ben = load_pandora_file(benign_pkl, label=0)
    X_mal, y_mal = load_pandora_file(malicious_pkl, label=1)

    min_samples = min(len(X_ben), len(X_mal))

    if len(X_ben) > min_samples:
        indices_ben = np.random.choice(len(X_ben), size=min_samples, replace=False)
        X_ben = X_ben[indices_ben]
        y_ben = y_ben[indices_ben]

    if len(X_mal) > min_samples:
        indices_mal = np.random.choice(len(X_mal), size=min_samples, replace=False)
        X_mal = X_mal[indices_mal]
        y_mal = y_mal[indices_mal]

    X = np.vstack((X_ben, X_mal))
    y = np.concatenate((y_ben, y_mal))

    # Exact 70% train / 10% val / 20% test split (0.125 * 0.80 = 0.10)
    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=0.2, random_state=seed, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full,
        y_train_full,
        test_size=0.125,
        random_state=seed,
        stratify=y_train_full,
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train).astype(np.float32)
    X_val_scaled = scaler.transform(X_val).astype(np.float32)
    X_test_scaled = scaler.transform(X_test).astype(np.float32)

    set_all_seeds(seed)
    g = torch.Generator()
    g.manual_seed(seed)

    train_dataset = TensorDataset(
        torch.FloatTensor(X_train_scaled), torch.LongTensor(y_train)
    )
    train_loader = DataLoader(train_dataset, batch_size=256, shuffle=True, generator=g)

    model = PandoraSeq(num_classes=2).to(device)
    ce_criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    print(
        f"\n[*] Training PANDORA-Seq IDS [{world_type.upper()} Mode | Seed={seed}]..."
    )

    for epoch in range(15):
        model.train()
        total_loss = 0.0

        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)

            optimizer.zero_grad()
            logits, mu, logvar = model(bx)
            loss_ce = ce_criterion(logits, by)

            loss_kl = (
                -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1).mean()
            )
            beta = 1e-4
            loss = loss_ce + (beta * loss_kl)

            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            total_loss += loss.item() * bx.size(0)

        print(
            f"    Epoch {epoch+1:02d} | Loss: {total_loss / len(train_loader.dataset):.4f}"
        )

    model.eval()
    temperature = 1.0

    # Calibrate Monte Carlo Predictive Variance on held-out benign validation flows
    benign_val_mask = y_val == 0
    X_benign_val = X_val_scaled[benign_val_mask]
    calib_loader = DataLoader(
        TensorDataset(torch.FloatTensor(X_benign_val)),
        batch_size=512,
        shuffle=False,
    )

    benign_variances = []
    with torch.no_grad():
        for batch in calib_loader:
            _, var = model.forward_with_uncertainty(
                batch[0].to(device), mc_samples=mc_samples, temperature=temperature
            )
            benign_variances.extend(var.cpu().numpy())

    variance_threshold = float(
        np.percentile(benign_variances, (1.0 - target_benign_fpr) * 100.0)
    )
    print(
        f"[+] Calibrated Max-Variance Threshold to {variance_threshold:.6f} (Target Benign FPR <= {target_benign_fpr * 100.0}%)"
    )

    if world_type == "open_world":
        target_cap = max(1000, len(X_test) // 2)
        X_unk, y_unk = load_cross_dataset_unknowns_pandora(
            current_malicious_pkl=malicious_pkl,
            benign_pkl=benign_pkl,
            assigned_label=2,
            target_unknown_cap=target_cap,
            seed=seed,
        )
        if len(X_unk) > 0:
            X_unk_scaled = scaler.transform(X_unk).astype(np.float32)
            X_test_scaled = np.vstack((X_test_scaled, X_unk_scaled))
            y_test = np.concatenate((y_test, y_unk))
            print(
                f"[+] Appended {len(X_unk)} Out-of-Domain UNK samples into Open-World Test Set."
            )

    # open_set_threshold=0.0 ensures rejection is governed strictly by var > variance_threshold
    checkpoint = {
        "model_state": model.state_dict(),
        "scaler": scaler,
        "num_classes": 2,
        "world_type": world_type,
        "open_set_threshold": 0.0,
        "variance_threshold": variance_threshold,
        "seed": seed,
    }
    torch.save(checkpoint, model_out)
    print(f"\n[+] PANDORA-Seq weights saved to {model_out}")

    test_dataset = TensorDataset(torch.FloatTensor(X_test_scaled))
    test_loader = DataLoader(test_dataset, batch_size=512, shuffle=False)

    target_names = (
        ["Benign (0)", "Malicious (1)", "Unknown (2)"]
        if world_type == "open_world"
        else ["Benign (0)", "Malicious (1)"]
    )
    class_labels = [0, 1, 2] if world_type == "open_world" else [0, 1]
    set_all_seeds(seed)
    all_preds = []
    with torch.no_grad():
        for batch in test_loader:
            probs, var = model.forward_with_uncertainty(
                batch[0].to(device), mc_samples=mc_samples, temperature=temperature
            )
            _, raw_preds = torch.max(probs, dim=1)

            if world_type == "open_world":
                final_preds = torch.where(
                    var > variance_threshold,
                    torch.tensor(2, device=device),
                    raw_preds,
                )
            else:
                final_preds = raw_preds

            all_preds.extend(final_preds.cpu().numpy())

    all_preds = np.array(all_preds)
    acc = accuracy_score(y_test, all_preds)
    cm = confusion_matrix(y_test, all_preds, labels=class_labels)

    fpr_dict = {}
    total_samples = np.sum(cm)
    for i, class_name in enumerate(target_names):
        tp = cm[i, i]
        fp = np.sum(cm[:, i]) - tp
        fn = np.sum(cm[i, :]) - tp
        tn = total_samples - (tp + fp + fn)
        fpr_dict[class_name] = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    print(f"\n[+] PANDORA-Seq Test Accuracy: {acc:.4f}")
    print("\n================ CLASSIFICATION REPORT ================")
    print(
        classification_report(
            y_test,
            all_preds,
            target_names=target_names,
            labels=class_labels,
            zero_division=0,
        )
    )

    agent_pov_acc = None
    if world_type == "open_world":
        y_test_bin = np.where(y_test == 2, 1, y_test)
        preds_bin = np.where(all_preds == 2, 1, all_preds)
        agent_pov_acc = accuracy_score(y_test_bin, preds_bin)

        print("\n================ AGENT POV REPORT (PASS VS DROP) ================")
        print(
            classification_report(
                y_test_bin,
                preds_bin,
                target_names=["Pass: Benign (0)", "Drop: Anomalous (1)"],
                labels=[0, 1],
                zero_division=0,
            )
        )

    attack_name = os.path.splitext(os.path.basename(malicious_pkl))[0]
    dataset_name = os.path.basename(os.path.dirname(os.path.abspath(malicious_pkl)))

    append_markdown_report(
        report_md_path=report_md,
        dataset_name=dataset_name,
        model_name="PandoraSeq",
        attack_name=attack_name,
        world_type=world_type,
        accuracy=acc,
        y_true=y_test,
        y_pred=all_preds,
        target_names=target_names,
        labels=class_labels,
        fpr_dict=fpr_dict,
        agent_pov_accuracy=agent_pov_acc,
        calibrated_variance_threshold=(
            variance_threshold if world_type == "open_world" else None
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--world_type",
        type=str,
        default="closed_world",
        choices=["closed_world", "open_world"],
    )
    parser.add_argument("--benign", type=str, required=True)
    parser.add_argument("--malicious", type=str, required=True)
    parser.add_argument("--model_out", type=str, required=True)
    parser.add_argument("--mc_samples", type=int, default=20)
    parser.add_argument("--report_md", type=str, default=None)
    parser.add_argument(
        "--target_benign_fpr",
        type=float,
        default=0.05,
        help="Target FPR cap for Benign traffic (default: 0.05)",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train_pandora_seq(
        world_type=args.world_type,
        benign_pkl=args.benign,
        malicious_pkl=args.malicious,
        model_out=args.model_out,
        mc_samples=args.mc_samples,
        report_md=args.report_md,
        target_benign_fpr=args.target_benign_fpr,
        seed=args.seed,
    )
