import math
from typing import Tuple, Literal
import torch
import torch.nn as nn
import torch.nn.functional as F

class ReLICProjector(nn.Module):
    """
    多头投影层：为 tokens(X) 与 prototypes(D) 学习多头 q/k/v。
    """
    def __init__(self, embedding_dim: int, downsample_rate: int = 1, num_heads: int = 4):  # ✅ 新增 num_heads
        super().__init__()
        self.num_heads = num_heads  # ✅ 多头数
        self.head_dim = (embedding_dim // downsample_rate) // num_heads
        self.d_int = self.head_dim * num_heads

        # token-side
        self.q_t = nn.Linear(embedding_dim, self.d_int)
        self.k_t = nn.Linear(embedding_dim, self.d_int)
        self.v_t = nn.Linear(embedding_dim, self.d_int)

        # proto-side
        self.q_p = nn.Linear(embedding_dim, self.d_int)
        self.k_p = nn.Linear(embedding_dim, self.d_int)
        self.v_p = nn.Linear(embedding_dim, self.d_int)

    def forward(self, X: torch.Tensor, D: torch.Tensor):
        B, N, _ = X.shape
        _, K, _ = D.shape

        # ✅ 将输出 reshape 成多头形式 (B, N, H, d)
        def split_heads(t):
            return t.view(B, -1, self.num_heads, self.head_dim)

        q_t = F.normalize(split_heads(self.q_t(X)), p=2, dim=-1)
        k_t = F.normalize(split_heads(self.k_t(X)), p=2, dim=-1)
        v_t = split_heads(self.v_t(X))

        q_p = F.normalize(split_heads(self.q_p(D)), p=2, dim=-1)
        k_p = F.normalize(split_heads(self.k_p(D)), p=2, dim=-1)
        v_p = split_heads(self.v_p(D))

        return q_t, k_t, v_t, q_p, k_p, v_p



class ReLICBiAttn(nn.Module):
    def __init__(self, head_dim: int, num_heads: int = 4, norm: str = "softmax", temperature: float = 1.0):  # ✅ 新增 num_heads
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scale = math.sqrt(head_dim)
        self.norm = norm
        self.tau = temperature

    def forward(self, q_t, k_p, q_p, k_t):
        # q_t, k_p: (B, N/K, H, d)
        B, N, H, d = q_t.shape
        K = k_p.shape[1]

        # ✅ 多头注意力计算
        logits_tp = torch.einsum('bnhd,bkhd->bhnk', q_t, k_p) / self.scale
        logits_pt = torch.einsum('bkhd,bnhd->bhkn', q_p, k_t) / self.scale

        A_tp = torch.softmax(logits_tp / self.tau, dim=-1)
        A_pt = torch.softmax(logits_pt / self.tau, dim=-1)

        # ✅ 多头结果融合（平均）
        A_tp = A_tp.mean(dim=1)
        A_pt = A_pt.mean(dim=1)
        return A_tp, A_pt



class ReLICAgreement(nn.Module):
    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, A_tp: torch.Tensor, A_pt: torch.Tensor) -> torch.Tensor:
        C = A_tp * A_pt.transpose(1, 2)
        denom = C.sum(dim=-1, keepdim=True) + self.eps
        return C / denom



class ReLICEMAUpdater(nn.Module):
    def __init__(self, momentum: float = 0.99, eps: float = 1e-6, track_global: bool = False):
        super().__init__()
        self.m = momentum
        self.eps = eps
        self.track_global = track_global
        self.register_buffer("global_D", None, persistent=track_global)

    @torch.no_grad()
    def forward(self, D: torch.Tensor, X: torch.Tensor, A_pt: torch.Tensor) -> torch.Tensor:
        B, K, N = A_pt.shape
        _, _, C = D.shape
        weight_sum = A_pt.sum(dim=-1, keepdim=True) + self.eps
        D_obs = (A_pt @ X) / weight_sum
        D_obs_mean = D_obs.mean(dim=0, keepdim=True)
        if self.track_global:
            if self.global_D is None:
                self.global_D = D_obs_mean.clone()
            else:
                self.global_D.mul_(self.m).add_(D_obs_mean * (1 - self.m))
            return self.global_D.expand(B, -1, -1)
        D_new = self.m * D + (1 - self.m) * D_obs_mean
        return D_new



class ReLICTopRInjector(nn.Module):
    def __init__(
        self,
        alpha: float = 0.5,
        residual_mode: Literal["delta", "add"] = "delta",
        top_ratio: float = 0.2,  # topr% - 可配置参数
        eps: float = 1e-6,
    ):
        super().__init__()
        self.top_ratio = top_ratio  # 从参数传入，不再硬编码
        self.register_buffer("alpha", torch.tensor(alpha))
        self.residual_mode = residual_mode
        self.eps = eps

    def forward(self, X: torch.Tensor, V_p: torch.Tensor, C_hat: torch.Tensor) -> torch.Tensor:
        B, N, K = C_hat.shape

        # ✅ 计算按比例选取的数量（至少取 1 个）
        r = max(1, int(K * self.top_ratio))
        vals, idx = torch.topk(C_hat, k=r, dim=-1)

        # ✅ 构造掩码
        mask = torch.zeros_like(C_hat)
        mask.scatter_(dim=-1, index=idx, src=torch.ones_like(vals))

        # ✅ 归一化权重
        masked = C_hat * mask
        denom = masked.sum(dim=-1, keepdim=True) + self.eps
        masked = masked / denom

        # ✅ 残差注入
        M = masked @ V_p
        if self.residual_mode == "delta":
            X_ref = X + self.alpha * (M - X)
        else:
            X_ref = X + self.alpha * M
        return X_ref



class ReLIC42_46(nn.Module):
    def __init__(
        self,
        embedding_dim: int,
        num_heads: int = 8,  # ✅ 新增多头数参数
        downsample_rate: int = 1,
        attn_norm: str = "softmax",
        temperature: float = 1.0,
        ema_momentum: float = 0.99,
        top_r: int = 4,
        top_ratio: float = 0.2,  # ✅ 新增：Top-r 比例参数
        alpha: float = 0.5,
        residual_mode: Literal["delta", "add"] = "delta",
        ema_track_global: bool = False,
        eps: float = 1e-6,
    ):
        super().__init__()
        head_dim = (embedding_dim // downsample_rate) // num_heads
        self.d_int = head_dim * num_heads   # ✅ 改成 self.d_int，才能在 forward() 里访问                   # ✅ 定义 d_int（内部维度总数）

        self.proj = ReLICProjector(embedding_dim, downsample_rate, num_heads=num_heads)  # ✅ 支持多头
        self.biattn = ReLICBiAttn(head_dim, num_heads=num_heads, norm=attn_norm, temperature=temperature)  # ✅ 支持多头
        self.agree = ReLICAgreement(eps=eps)
        self.ema = ReLICEMAUpdater(momentum=ema_momentum, eps=eps, track_global=ema_track_global)
        self.topr = ReLICTopRInjector(alpha=alpha, residual_mode=residual_mode, top_ratio=top_ratio, eps=eps)
        # 新增：内部/外部维度转换层（d_int ↔ embedding_dim）
        self.pre_tok  = nn.Linear(embedding_dim, self.d_int)      # C -> d_int
        self.post_tok = nn.Linear(self.d_int, embedding_dim)      # d_int -> C

    def forward(self, tokens: torch.Tensor, prototypes: torch.Tensor):
        q_t, k_t, v_t, q_p, k_p, v_p = self.proj(tokens, prototypes)
        A_tp, A_pt = self.biattn(q_t, k_p, q_p, k_t)
        C_hat = self.agree(A_tp, A_pt)
        D_updated = self.ema(prototypes, tokens.detach(), A_pt.detach())

        # ====== 多头尺寸准备 ======
        B, N, H, d_h = q_t.shape
        K = k_p.shape[1]
        d_int = self.d_int   # ✅ 从成员变量读取

        # ===== 关键修改：在内部维度做注入，再投回外部维度 =====
        # 合并多头： (B,*,H,d_h) -> (B,*,d_int)
        V_p_int = v_p.reshape(B, K, d_int)             # ✅ (B,K,d_int)

        # 把外部 token 投到内部维度
        X_int = self.pre_tok(tokens)                    # ✅ (B,N,d_int)

        # 在 d_int 上做 Top-r 注入
        X_ref_int = self.topr(X_int, V_p_int, C_hat)    # ✅ (B,N,d_int)

        # 再投回外部维度
        X_refined = self.post_tok(X_ref_int)            # ✅ (B,N,C)
        # ======================================================
        return X_refined, D_updated, {"A_tp": A_tp, "A_pt": A_pt, "C_hat": C_hat}
