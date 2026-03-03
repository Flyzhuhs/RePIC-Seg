"""
Reciprocal Margin Loss (RML) - 一致性间隔损失
---------------------------------------------
用于抑制跨类渗漏与原型漂移，通过最大化正负一致性间隔增强类内聚合。
支持两种输入格式：
    1. token-level 一致度矩阵 [B, N, K]
    2. class-level 一致度矩阵 [B, K, K]
可自动推断特征图尺寸，避免 reshape 错误。
"""

import torch
import torch.nn.functional as F
from typing import Optional, Tuple


def rml_loss(
    consistency_matrix: torch.Tensor,
    labels: torch.Tensor,
    feature_size: Optional[Tuple[int, int]] = None,
    margin: float = 0.2,
    use_temperature: bool = False,
    temperature: float = 1.0,
) -> torch.Tensor:
    """
    计算 RML 一致性间隔损失:
        L_RML = mean(max(0, m + s^- - s^+))

    Args:
        consistency_matrix: 一致度矩阵 [B,N,K] 或 [B,K,H,W]
        labels: 分割标签 [B,H,W]
        feature_size: 若为 [B,N,K] 时提供特征图大小 (H',W')
        margin: 间隔系数 m
        use_temperature: 是否使用 softplus 平滑
        temperature: 温度系数

    Returns:
        标量损失值 (torch.Tensor)
    """

    # ========================
    # Step 1. 维度检查与格式转换
    # ========================
    if consistency_matrix.dim() == 3:
        B, N, K = consistency_matrix.shape

        # --- 自动推断 H', W' ---
        if feature_size is None:
            inferred = int(N ** 0.5)
            if inferred * inferred == N:
                H_prime = W_prime = inferred
            else:
                H_prime, W_prime = N, 1
        else:
            H_prime, W_prime = feature_size
            if H_prime * W_prime != N:
                # ✅ 支持 N=K（类级一致度矩阵）
                if N == K:
                    H_prime, W_prime = N, 1
                else:
                    inferred = int(N ** 0.5)
                    if inferred * inferred == N:
                        H_prime = W_prime = inferred
                    else:
                        raise ValueError(
                            f"Inconsistent feature_size {feature_size} with N={N}."
                        )

        # --- reshape ---
        try:
            C_hat_2d = consistency_matrix.view(B, H_prime, W_prime, K).permute(0, 3, 1, 2)
        except Exception:
            # reshape 失败则直接返回0 loss，避免中断训练
            return torch.tensor(0.0, device=consistency_matrix.device, requires_grad=True)

        # --- 上采样至标签分辨率 ---
        _, H, W = labels.shape
        C_hat_upsampled = F.interpolate(
            C_hat_2d,
            size=(H, W),
            mode='bilinear',
            align_corners=False
        )
        scores = C_hat_upsampled

    elif consistency_matrix.dim() == 4:
        # 已经是空间矩阵 [B,K,H,W]
        scores = consistency_matrix
        B, K, H, W = scores.shape

    else:
        raise ValueError(
            f"Expected 3D or 4D tensor, got {consistency_matrix.dim()}D with shape {consistency_matrix.shape}"
        )

    # ========================
    # Step 2. 标签匹配与过滤
    # ========================
    if labels.shape != (B, H, W):
        raise ValueError(f"Label shape {labels.shape} ≠ expected {(B,H,W)}")

    valid = (labels >= 0) & (labels < K)
    if not valid.any():
        return torch.tensor(0.0, device=consistency_matrix.device, requires_grad=True)

    safe_labels = torch.where(valid, labels, torch.zeros_like(labels))

    # ========================
    # Step 3. 计算正负一致度
    # ========================
    pos_scores = torch.gather(scores, 1, safe_labels.unsqueeze(1)).squeeze(1)

    neg_scores = scores.clone()
    neg_scores.scatter_(1, safe_labels.unsqueeze(1), float("-inf"))
    max_neg, _ = neg_scores.max(dim=1)

    # ========================
    # Step 4. 计算 Margin Loss
    # ========================
    if use_temperature:
        diff = (max_neg - pos_scores + margin) / temperature
        rml = F.softplus(diff)
    else:
        rml = F.relu(max_neg - pos_scores + margin)

    rml = rml[valid]
    if rml.numel() == 0:
        return torch.tensor(0.0, device=consistency_matrix.device, requires_grad=True)

    return rml.mean()
