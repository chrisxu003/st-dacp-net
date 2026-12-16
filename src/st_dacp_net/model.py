"""Directional adaptive graph smoothing with a temporal convolution and LSTM decoder."""

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------- 生成未来时间特征 ----------
def _roll_future_time_feats(last_time_feats: torch.Tensor, pred_len: int) -> torch.Tensor:
    """
    last_time_feats: [B, N, 4] -> (day_sin, day_cos, tod_sin, tod_cos)
    间隔5分钟，构造未来 pred_len 步的时间特征。
    """
    day_angle = torch.atan2(last_time_feats[..., 0], last_time_feats[..., 1])
    tod_angle = torch.atan2(last_time_feats[..., 2], last_time_feats[..., 3])

    if pred_len < 1:
        raise ValueError("pred_len must be positive")
    # Match the discrete weekday encoding used by the data loader.
    slot = torch.remainder(torch.round(tod_angle * (288.0 / (2 * math.pi))), 288)
    steps = torch.arange(1, pred_len + 1, device=last_time_feats.device)
    future_slot = slot.unsqueeze(-1) + steps
    da = day_angle.unsqueeze(-1) + torch.floor(future_slot / 288) * (2 * math.pi / 7)
    ta = torch.remainder(future_slot, 288) * (2 * math.pi / 288)
    return torch.stack([torch.sin(da), torch.cos(da), torch.sin(ta), torch.cos(ta)], dim=-1)


# ---------- 评估器 ----------
class TrafficModelEvaluator:
    def safe_mape(self, pred: torch.Tensor, target: torch.Tensor, epsilon: float = 1e-3) -> float:
        denominator = target.abs().clamp_min(epsilon)
        mape = torch.mean(torch.abs((pred - target) / denominator)) * 100
        return mape.item()

    def evaluate(self, predictions: torch.Tensor, targets: torch.Tensor):
        predictions, targets = predictions.float(), targets.float()
        if len(targets.shape) == 4:
            targets = targets[..., :1]
        mae = F.l1_loss(predictions, targets).item()
        mse = F.mse_loss(predictions, targets).item()
        rmse = math.sqrt(mse)
        mape = self.safe_mape(predictions, targets)
        target_var = torch.var(targets, unbiased=False)
        r2 = (1 - (mse / target_var)).item() if target_var > 1e-8 else 0.0
        pred_flat = predictions.flatten()
        target_flat = targets.flatten()
        if len(pred_flat) > 1:
            corr = torch.corrcoef(torch.stack([pred_flat, target_flat]))[0, 1].item()
            corr = 0.0 if math.isnan(corr) else corr
        else:
            corr = 0.0
        return {"mae": mae, "mse": mse, "rmse": rmse, "mape": mape, "r2": r2, "correlation": corr}


# ---------- TCN ----------
class EnhancedTCNBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dilation):
        super().__init__()
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size,
            padding=(kernel_size - 1) * dilation,
            dilation=dilation,
        )
        self.norm = nn.LayerNorm(out_channels)
        self.relu = nn.ReLU()

    def forward(self, x):
        out = self.conv(x)[..., : x.size(-1)]  # causal, length-preserving
        out = self.norm(out.transpose(1, 2)).transpose(1, 2)
        return self.relu(out)


# ---------- TADAGS-Dir：方向性自适应图平滑 ----------
class TADAGSDir(nn.Module):
    """
    Traffic-Aware Directional Adaptive Graph Smoothing (Directional)
    - 有向扩散：x_up = A_up @ x, x_down = A_down @ x
      A_up = row-normalized(A+I), A_down = row-normalized((A+I)^T)
    - 权重：w = softmax(MLP([mean(x), time(4), degree, congestion])) ∈ Δ^2
      x_fused = w_up * x_up + w_down * x_down + w_self * x
    - 正则：λ_g [w_up ||x - x_up||^2 + w_down ||x - x_down||^2] + λ_s ||w_t - w_{t-1}||^2
    """

    def __init__(
        self,
        hidden_dim: int,
        gate_hidden: int = 32,
        reg_lambda: float = 1e-4,
        stability_lambda: float = 1e-3,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.reg_lambda = reg_lambda
        self.stability_lambda = stability_lambda

        # 门控输入： [mean(x_proj) (1)] + [time feats (4)] + [degree (1)] + [congestion (1)] = 7
        self.weight_mlp = nn.Sequential(
            nn.Linear(7, gate_hidden),
            nn.ReLU(),
            nn.Linear(gate_hidden, 3),  # up, down, self
        )

        self.last_w: Optional[torch.Tensor] = None  # [B,N,T,3]
        self.last_reg: Optional[torch.Tensor] = None

    @staticmethod
    def _batched_spatial(x_proj: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
        # x_proj: [B,N,T,Dh], A: [N,N]
        B, N, T, Dh = x_proj.shape
        x_flat = x_proj.permute(0, 2, 1, 3).reshape(B * T, N, Dh)  # [B*T, N, Dh]
        A_exp = A.unsqueeze(0).expand(B * T, -1, -1)  # [B*T, N, N]
        x_sp = torch.bmm(A_exp, x_flat).reshape(B, T, N, Dh).permute(0, 2, 1, 3)
        return x_sp

    def _compute_congestion(self, x_proj: torch.Tensor) -> torch.Tensor:
        # 简洁实现：用隐藏表示的当前/历史比值做状态指示（如需更强解释性，可改用原始观测通道）
        cur = x_proj.mean(dim=-1, keepdim=True)  # [B,N,T,1]
        hist = cur.mean(dim=2, keepdim=True)  # [B,N,1,1]
        ratio = torch.clamp(cur / (hist + 1e-6), 0.1, 3.0)
        return torch.tanh((ratio - 1.0) * 2.0)  # [-1,1]

    def _stability_loss(self, w: torch.Tensor) -> torch.Tensor:
        if w.size(2) <= 1:
            return torch.tensor(0.0, device=w.device)
        dw = w[:, :, 1:] - w[:, :, :-1]  # [B,N,T-1,3]
        return self.stability_lambda * torch.mean(dw**2)

    def forward(
        self,
        x_proj: torch.Tensor,  # [B,N,T,Dh]
        A_up: torch.Tensor,  # [N,N]
        A_down: torch.Tensor,  # [N,N]
        time_feats: torch.Tensor,  # [B,N,T,4]
        deg: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:

        B, N, T, Dh = x_proj.shape

        # 有向扩散
        x_up = self._batched_spatial(x_proj, A_up)  # [B,N,T,Dh]
        x_down = self._batched_spatial(x_proj, A_down)  # [B,N,T,Dh]

        # 门控输入
        mean_feat = x_proj.mean(dim=-1, keepdim=True)  # [B,N,T,1]
        deg_norm = (deg / (deg.max() + 1e-6)).view(1, N, 1, 1).expand(B, N, T, 1)
        congestion = self._compute_congestion(x_proj)  # [B,N,T,1]
        gate_in = torch.cat([mean_feat, time_feats, deg_norm, congestion], dim=-1)  # [B,N,T,7]

        # 方向权重（softmax 到单纯形）
        logits = self.weight_mlp(gate_in)  # [B,N,T,3]
        w = torch.softmax(logits, dim=-1)  # [B,N,T,3]
        w_up, w_down, w_self = w[..., 0:1], w[..., 1:2], w[..., 2:3]

        # 融合
        fused = w_up * x_up + w_down * x_down + w_self * x_proj

        # 方向感知图域正则 + 时间稳定正则
        reg_graph = self.reg_lambda * torch.mean(
            w_up * (x_proj - x_up).pow(2) + w_down * (x_proj - x_down).pow(2)
        )
        reg_stab = self._stability_loss(w)
        reg_total = reg_graph + reg_stab

        # 诊断
        self.last_w = w.detach()
        self.last_reg = reg_total.detach()

        return fused, w, reg_total

    def get_alpha_interpretation(self) -> Optional[Dict[str, float]]:
        """
        为了兼容原 validate() 的打印，这里返回：
        - mean_alpha / adaptive_range -> 使用 w_self 的均值/标准差
        另外补充方向性统计：mean_w_up / mean_w_down / dir_bias
        """
        if self.last_w is None:
            return None
        w = self.last_w
        w_self = w[..., 2]
        info = {
            "mean_alpha": w_self.mean().item(),
            "adaptive_range": w_self.std().item(),
            "mean_w_up": w[..., 0].mean().item(),
            "mean_w_down": w[..., 1].mean().item(),
            "dir_bias": (w[..., 0].mean() - w[..., 1].mean()).item(),
        }
        return info


# ---------- 时间预测器（TCN + LSTM + 共享头 + 步长嵌入） ----------
class TemporalPredictor(nn.Module):
    def __init__(self, hidden_dim: int, pred_len: int, T_in: int, num_nodes: int = 307):
        super().__init__()
        self.pred_len = pred_len
        self.hidden_dim = hidden_dim
        self.num_nodes = num_nodes
        self.history_len = 4

        # TCN 3层（瘦身）
        self.tcn_layers = nn.ModuleList(
            [
                EnhancedTCNBlock(hidden_dim, hidden_dim, kernel_size=3, dilation=1),
                EnhancedTCNBlock(hidden_dim, hidden_dim, kernel_size=3, dilation=2),
                EnhancedTCNBlock(hidden_dim, hidden_dim, kernel_size=3, dilation=4),
            ]
        )

        # 解码端：双层 LSTM（保留循环记忆，去掉注意力）
        self.time_lstm = nn.LSTM(hidden_dim, hidden_dim, batch_first=True, num_layers=2)

        # 步长嵌入 + 共享预测头（替代逐步独立 head）
        self.step_emb = nn.Embedding(pred_len, 16)
        self.node_embedding = nn.Embedding(num_nodes, 32)

        fused_in = (
            hidden_dim  # step_out
            + hidden_dim  # enc_ctx (池化的编码表示)
            + 32  # node_emb
            + 4  # future time
            + 1  # last value
            + 3  # hist stats
            + 16
        )  # step embedding

        self.shared_head = nn.Sequential(
            nn.Linear(fused_in, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

        # 输出端平滑门（抑制过冲）
        self.smooth_gate = nn.Linear(hidden_dim, 1)
        nn.init.xavier_uniform_(self.smooth_gate.weight, gain=0.1)
        nn.init.constant_(self.smooth_gate.bias, 0.85)

        # 初始化
        for m in self.shared_head:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.5)
                nn.init.zeros_(m.bias)

    def forward(
        self,
        x_proj: torch.Tensor,
        future_time_feats: torch.Tensor,
        last_observed_flow: torch.Tensor,
        y_gt: torch.Tensor = None,
        teacher_forcing_ratio: float = 0.0,
    ) -> torch.Tensor:
        """
        返回绝对值预测 [B,N,T_pred,1]
        """
        B, N, T, Dh = x_proj.shape

        # 编码：TCN
        x_tcn = x_proj.permute(0, 1, 3, 2).contiguous().view(B * N, Dh, T)
        for tcn in self.tcn_layers:
            x_tcn = tcn(x_tcn)
        T_out = x_tcn.shape[2]
        enc_seq = x_tcn.transpose(1, 2).view(B, N, T_out, Dh)
        enc_ctx = enc_seq.mean(dim=2)  # 池化的编码上下文 [B,N,Dh]（替代 cross-attn）

        # 初始化 LSTM
        lstm_in = enc_seq.view(B * N, T_out, Dh)
        _, (hidden, cell) = self.time_lstm(lstm_in)
        current_hidden, current_cell = hidden, cell

        # 节点嵌入
        node_ids = torch.arange(N, device=x_proj.device)
        node_emb = self.node_embedding(node_ids).unsqueeze(0).expand(B, -1, -1)

        # last_observed_flow 维度对齐
        if last_observed_flow.dim() == 4:
            last_val = last_observed_flow.squeeze(-1)
        elif last_observed_flow.dim() == 3:
            last_val = last_observed_flow
        elif last_observed_flow.dim() == 2:
            last_val = last_observed_flow.unsqueeze(-1)
        else:
            raise ValueError(f"Unexpected last_observed_flow shape: {last_observed_flow.shape}")

        # 历史窗口（输出域）
        hist_win = last_val.unsqueeze(2).repeat(1, 1, self.history_len, 1)

        preds_abs = []
        for t in range(self.pred_len):
            # 递推一步
            step_input = current_hidden[-1].unsqueeze(1)
            step_out, (current_hidden, current_cell) = self.time_lstm(
                step_input, (current_hidden, current_cell)
            )
            step_out = step_out.view(B, N, Dh)

            # 未来时间特征 + 历史统计
            ft = future_time_feats[:, :, t, :]
            if ft.dim() == 4:
                ft = ft.squeeze(2)

            hist_mean = hist_win.mean(dim=2)
            hist_std = hist_win.std(dim=2, unbiased=False) + 1e-6
            hist_trend = (
                (last_val - hist_win[:, :, -2, :])
                if self.history_len >= 2
                else torch.zeros_like(last_val)
            )
            hist_feat = torch.cat([hist_mean, hist_std, hist_trend], dim=-1)

            # 步长嵌入
            step_e = self.step_emb.weight[t].view(1, 1, -1).expand(B, N, -1)

            # 共享头
            fused = torch.cat(
                [step_out, enc_ctx, node_emb, ft, last_val, hist_feat, step_e], dim=-1
            )
            step_pred_abs = self.shared_head(fused)

            # 输出平滑门
            gate = torch.sigmoid(self.smooth_gate(step_out))
            step_pred_abs = gate * step_pred_abs + (1 - gate) * last_val
            preds_abs.append(step_pred_abs)

            # Teacher Forcing（绝对值空间）
            if self.training and y_gt is not None and teacher_forcing_ratio > 0.0:
                use_gt = (torch.rand(B, N, 1, device=x_proj.device) < teacher_forcing_ratio).float()
                if t < y_gt.shape[2]:
                    gt_abs = y_gt[:, :, t : t + 1, :1].squeeze(-1)
                    new_abs = use_gt * gt_abs + (1 - use_gt) * step_pred_abs
                else:
                    new_abs = step_pred_abs
            else:
                new_abs = step_pred_abs

            last_val = new_abs
            hist_win = torch.cat([hist_win[:, :, 1:], new_abs.unsqueeze(2)], dim=2)

        return torch.stack(preds_abs, dim=2)  # [B,N,T_pred,1]


# ---------- 总体模型 ----------
class SpatioTemporalGNN(nn.Module):
    def __init__(self, metadata: Dict, hidden_dim: int):
        super().__init__()
        node_features = metadata.get("num_enhanced_features", 7)
        seq_len = metadata.get("sequence_length", 12)
        pred_len = metadata.get("prediction_length", 12)
        num_nodes = metadata.get("num_nodes", 307)
        if min(seq_len, pred_len, num_nodes) < 1 or node_features < 5 or hidden_dim < 2:
            raise ValueError(
                "Invalid dimensions; input must include traffic and four time features"
            )

        self.input_projection = nn.Sequential(
            nn.Linear(node_features, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
        )

        self.temporal_predictor = TemporalPredictor(hidden_dim, pred_len, seq_len, num_nodes)

        # Directional 平滑
        self.tadags_dir = TADAGSDir(
            hidden_dim=hidden_dim,
            gate_hidden=metadata.get("gate_hidden", 32),
            reg_lambda=metadata.get("dir_reg_lambda", 1e-4),
            stability_lambda=metadata.get("dir_stability_lambda", 1e-3),
        )
        self._graph_source = None
        self._graph_version = None
        for name in ("_cached_up", "_cached_down", "_cached_degree"):
            self.register_buffer(name, None, persistent=False)

        self.last_dir_w: Optional[torch.Tensor] = None
        self.last_reg: Optional[torch.Tensor] = None

        self.seq_len, self.pred_len = seq_len, pred_len

    # 与训练脚本兼容的接口
    def get_tadags_reg(self) -> Optional[torch.Tensor]:
        return self.last_reg

    def get_alpha_interpretation(self) -> Optional[Dict[str, float]]:
        return self.tadags_dir.get_alpha_interpretation()

    def graph_supports(self, adj):
        """Cache fixed supports; invalidate on replacement, mutation or device changes.

        A[i,j] denotes the weight used by receiver i for sender j. The reverse
        branch reverses this relation. Physical upstream labels depend on data.
        """
        if adj.ndim != 2 or adj.size(0) != adj.size(1):
            raise ValueError("Adjacency must be square")
        try:
            version = adj._version
        except RuntimeError:
            version = None  # inference tensors do not have mutation counters
        reusable = version is not None and not adj.requires_grad
        if (
            reusable
            and self._graph_source is adj
            and self._graph_version == version
            and self._cached_up is not None
            and self._cached_up.device == adj.device
            and self._cached_up.dtype == adj.dtype
        ):
            return self._cached_up, self._cached_down, self._cached_degree
        if not torch.isfinite(adj).all() or (adj < 0).any():
            raise ValueError("Adjacency must contain finite nonnegative weights")
        A = adj + torch.eye(adj.size(0), device=adj.device, dtype=adj.dtype)
        degree = A.sum(-1).clamp_min(1e-6)
        up = A / degree.unsqueeze(1)
        reverse = A.t()
        down = reverse / reverse.sum(-1, keepdim=True).clamp_min(1e-6)
        if reusable:
            self._graph_source, self._graph_version = adj, version
            self._cached_up, self._cached_down, self._cached_degree = up, down, degree
        return up, down, degree

    def forward(
        self,
        x: torch.Tensor,
        adj_matrix: torch.Tensor,
        y: torch.Tensor = None,
        teacher_forcing_ratio: float = 0.0,
        alpha_override: Optional[float] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        返回绝对值预测 [B,N,T_pred,1]
        """
        # 未来时间特征与最后观测
        if alpha_override is not None:
            raise ValueError("alpha_override is not supported by the directional model")
        if x.ndim != 4 or x.size(1) != adj_matrix.size(0):
            raise ValueError("Expected x [B,N,T,F] matching adjacency")
        last_time_feats = x[:, :, -1, -4:]
        last_flow = x[:, :, -1:, :1]
        future_time_feats = _roll_future_time_feats(last_time_feats, self.pred_len)

        # 输入投影
        x_proj = self.input_projection(x)  # [B,N,T,Dh]

        # 构造方向性转移矩阵（行归一化）
        A_up, A_down, deg = self.graph_supports(adj_matrix)

        # Directional 平滑融合
        x_fused, w_dir, reg = self.tadags_dir(
            x_proj=x_proj,
            A_up=A_up,
            A_down=A_down,
            time_feats=x[:, :, :, -4:],  # [B,N,T,4]
            deg=deg,
        )
        self.last_dir_w = w_dir.detach()
        self.last_reg = reg

        # 时间预测（绝对值）
        predictions_abs = self.temporal_predictor(
            x_fused,
            future_time_feats,
            last_flow.squeeze(-1),
            y_gt=y,
            teacher_forcing_ratio=teacher_forcing_ratio,
        )
        return predictions_abs, adj_matrix


# ---------- 可选的改良时间损失 ----------
def improved_temporal_loss(
    pred: torch.Tensor, tgt: torch.Tensor, temporal_weight: float = 0.05
) -> torch.Tensor:
    T = pred.size(2)
    w = torch.linspace(1.0, 2.0, T, device=pred.device).view(1, 1, T, 1)
    l1 = torch.mean(torch.abs(pred - tgt) * w)
    if T > 1:
        d1p, d1t = pred[:, :, 1:] - pred[:, :, :-1], tgt[:, :, 1:] - tgt[:, :, :-1]
        l1_diff = F.l1_loss(d1p, d1t)
        if T > 2:
            d2p, d2t = d1p[:, :, 1:] - d1p[:, :, :-1], d1t[:, :, 1:] - d1t[:, :, :-1]
            l1_diff2 = F.l1_loss(d2p, d2t)
        else:
            l1_diff2 = 0.0
        return l1 + temporal_weight * (l1_diff + 0.5 * l1_diff2)
    return l1


def create_spatio_temporal_gnn(metadata: Dict, hidden_dim: int = 64) -> SpatioTemporalGNN:

    model = SpatioTemporalGNN(metadata=metadata, hidden_dim=hidden_dim)

    return model
