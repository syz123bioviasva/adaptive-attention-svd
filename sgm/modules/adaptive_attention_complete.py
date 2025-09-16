"""
完整的自适应注意力机制实现
========================================

实现论文计划中的核心创新：
1. 自适应门控机制 - 根据输入复杂度选择注意力类型
2. 分层优化策略 - 不同层使用不同的注意力机制
3. 时间一致性增强 - 显式的时间依赖建模

核心技术创新：
- AdaptiveGate: 学习性的注意力选择机制
- LayerAdaptiveAttention: 针对不同层的专门优化
- TemporalConsistencyAttention: 时间感知注意力
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Dict, Any
import math
from einops import rearrange, repeat
import logging

try:
    import xformers
    import xformers.ops
    XFORMERS_AVAILABLE = True
except ImportError:
    XFORMERS_AVAILABLE = False

logger = logging.getLogger(__name__)


class AdaptiveGate(nn.Module):
    """
    自适应门控机制
    根据输入特征的复杂度动态选择最优的注意力策略
    """
    
    def __init__(self, dim: int, num_strategies: int = 3, hidden_dim: int = None):
        super().__init__()
        self.dim = dim
        self.num_strategies = num_strategies
        self.hidden_dim = hidden_dim or dim // 4
        
        # 复杂度分析网络
        self.complexity_analyzer = nn.Sequential(
            nn.Linear(dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(self.hidden_dim // 2, 1)
        )
        
        # 策略选择网络
        self.strategy_selector = nn.Sequential(
            nn.Linear(dim + 1, self.hidden_dim),  # +1 for complexity score
            nn.ReLU(),
            nn.Linear(self.hidden_dim, num_strategies),
            nn.Softmax(dim=-1)
        )
        
        # 学习性的温度参数
        self.temperature = nn.Parameter(torch.ones(1) * 2.0)
        
    def forward(self, x: torch.Tensor, return_complexity: bool = False) -> torch.Tensor:
        """
        Args:
            x: Input tensor [B, L, D]
            return_complexity: Whether to return complexity scores
            
        Returns:
            strategy_weights: [B, L, num_strategies] or [B, num_strategies]
        """
        B, L, D = x.shape
        
        # 计算输入复杂度
        # 使用方差、熵等统计量评估复杂度
        x_flat = x.view(B * L, D)
        complexity_score = self.complexity_analyzer(x_flat)  # [B*L, 1]
        complexity_score = complexity_score.view(B, L, 1)
        
        # 全局复杂度特征
        global_features = torch.mean(x, dim=1, keepdim=True)  # [B, 1, D]
        global_complexity = torch.mean(complexity_score, dim=1, keepdim=True)  # [B, 1, 1]
        
        # 策略选择
        gate_input = torch.cat([
            global_features.expand(-1, L, -1), 
            complexity_score
        ], dim=-1)
        
        gate_input_flat = gate_input.view(B * L, -1)
        strategy_weights = self.strategy_selector(gate_input_flat)  # [B*L, num_strategies]
        strategy_weights = strategy_weights.view(B, L, self.num_strategies)
        
        # 应用温度缩放
        strategy_weights = F.softmax(strategy_weights / self.temperature, dim=-1)
        
        if return_complexity:
            return strategy_weights, complexity_score
        return strategy_weights


class EfficientLinearAttention(nn.Module):
    """
    高效线性注意力 - 用于浅层和复杂度低的情况
    基于RFA (Random Feature Attention) 的线性复杂度实现
    """
    
    def __init__(self, dim: int, heads: int = 8, dim_head: int = 64, feature_dim: int = None):
        super().__init__()
        self.heads = heads
        self.dim_head = dim_head
        self.feature_dim = feature_dim or dim_head
        
        inner_dim = heads * dim_head
        self.to_q = nn.Linear(dim, inner_dim, bias=False)
        self.to_k = nn.Linear(dim, inner_dim, bias=False)
        self.to_v = nn.Linear(dim, inner_dim, bias=False)
        
        # 随机特征投影
        self.register_buffer('random_features', torch.randn(self.feature_dim, dim_head))
        
        self.to_out = nn.Linear(inner_dim, dim)
        self.scale = dim_head ** -0.25  # 线性注意力的缩放因子
        
    def forward(self, x: torch.Tensor, context: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        线性复杂度的注意力计算
        """
        h = self.heads
        context = context if context is not None else x
        
        q = self.to_q(x)
        k = self.to_k(context)
        v = self.to_v(context)
        
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=h), (q, k, v))
        
        # 应用随机特征变换实现线性化
        q = F.relu(q @ self.random_features.T) * self.scale
        k = F.relu(k @ self.random_features.T) * self.scale
        
        # 线性注意力计算: O(n) 复杂度
        k_sum = k.sum(dim=-2, keepdim=True)  # [b, h, 1, feature_dim]
        kv = torch.einsum('b h n d, b h n v -> b h d v', k, v)  # [b, h, feature_dim, dim_head]
        
        out = torch.einsum('b h n d, b h d v -> b h n v', q, kv)
        # 修复维度不匹配问题
        q_norm = torch.einsum('b h n d, b h i d -> b h n', q, k_sum) + 1e-6  # [b, h, n]
        out = out / q_norm.unsqueeze(-1)  # 广播到 [b, h, n, 1]
        
        out = rearrange(out, 'b h n d -> b n (h d)')
        return self.to_out(out)


class MultiScaleAttention(nn.Module):
    """
    多尺度注意力 - 用于中层特征提取
    结合局部和全局注意力模式
    """
    
    def __init__(self, dim: int, heads: int = 8, dim_head: int = 64, 
                 local_window_size: int = 8, num_scales: int = 3):
        super().__init__()
        self.heads = heads
        self.dim_head = dim_head
        self.local_window_size = local_window_size
        self.num_scales = num_scales
        
        inner_dim = heads * dim_head
        self.to_q = nn.Linear(dim, inner_dim, bias=False)
        self.to_k = nn.Linear(dim, inner_dim, bias=False)
        self.to_v = nn.Linear(dim, inner_dim, bias=False)
        
        # 多尺度融合权重
        self.scale_weights = nn.Parameter(torch.ones(num_scales) / num_scales)
        
        self.to_out = nn.Linear(inner_dim, dim)
        self.scale = dim_head ** -0.5
        
    def forward(self, x: torch.Tensor, context: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        多尺度注意力计算
        """
        h = self.heads
        context = context if context is not None else x
        B, L, D = x.shape
        
        q = self.to_q(x)
        k = self.to_k(context)
        v = self.to_v(context)
        
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=h), (q, k, v))
        
        # 多尺度注意力计算
        multi_scale_outputs = []
        
        for scale_idx in range(self.num_scales):
            if scale_idx == 0:
                # 全局注意力
                attn = torch.einsum('b h i d, b h j d -> b h i j', q, k) * self.scale
                attn = F.softmax(attn, dim=-1)
                out = torch.einsum('b h i j, b h j d -> b h i d', attn, v)
                
            elif scale_idx == 1:
                # 局部窗口注意力
                out = self._local_window_attention(q, k, v)
                
            else:
                # 稀疏注意力 (跳跃连接)
                stride = 2 ** (scale_idx - 1)
                out = self._sparse_attention(q, k, v, stride)
            
            multi_scale_outputs.append(out)
        
        # 加权融合多尺度输出
        weights = F.softmax(self.scale_weights, dim=0)
        final_out = sum(w * out for w, out in zip(weights, multi_scale_outputs))
        
        final_out = rearrange(final_out, 'b h n d -> b n (h d)')
        return self.to_out(final_out)
    
    def _local_window_attention(self, q, k, v):
        """局部窗口注意力"""
        B, H, L_q, D = q.shape
        _, _, L_k, _ = k.shape
        window_size = self.local_window_size
        
        # 计算注意力分数
        attn = torch.einsum('b h i d, b h j d -> b h i j', q, k) * self.scale
        
        # 为跨模态情况创建适当的掩码
        if L_q == L_k:
            # 自注意力情况：使用局部窗口掩码
            mask = torch.ones(L_q, L_k, device=q.device)
            for i in range(L_q):
                start = max(0, i - window_size // 2)
                end = min(L_k, i + window_size // 2 + 1)
                mask[i, :start] = 0
                mask[i, end:] = 0
            attn = attn.masked_fill(mask.unsqueeze(0).unsqueeze(0) == 0, float('-inf'))
        
        # 对于跨模态情况 (L_q != L_k)，不使用局部掩码，允许全局注意力
        attn = F.softmax(attn, dim=-1)
        return torch.einsum('b h i j, b h j d -> b h i d', attn, v)
    
    def _sparse_attention(self, q, k, v, stride):
        """稀疏注意力"""
        # 采样策略：每隔stride个位置进行注意力计算
        seq_len = k.size(2)
        indices = torch.arange(0, seq_len, stride, device=q.device)
        
        # 确保索引不超出范围
        indices = indices[indices < seq_len]
        if len(indices) == 0:
            indices = torch.tensor([0], device=q.device)
        
        k_sparse = k[:, :, indices]
        v_sparse = v[:, :, indices]
        
        attn = torch.einsum('b h i d, b h j d -> b h i j', q, k_sparse) * self.scale
        attn = F.softmax(attn, dim=-1)
        return torch.einsum('b h i j, b h j d -> b h i d', attn, v_sparse)


class TemporalConsistencyAttention(nn.Module):
    """
    时间一致性感知注意力 - 用于深层时间建模
    专门优化视频生成的时间一致性
    """
    
    def __init__(self, dim: int, heads: int = 8, dim_head: int = 64, 
                 max_temporal_length: int = 32, consistency_loss_weight: float = 0.01):
        super().__init__()
        self.heads = heads
        self.dim_head = dim_head
        self.max_temporal_length = max_temporal_length
        self.consistency_loss_weight = consistency_loss_weight
        
        inner_dim = heads * dim_head
        self.to_q = nn.Linear(dim, inner_dim, bias=False)
        self.to_k = nn.Linear(dim, inner_dim, bias=False)
        self.to_v = nn.Linear(dim, inner_dim, bias=False)
        
        # 学习性时间位置编码 (确保维度正确)
        self.temporal_pe = nn.Parameter(torch.randn(max_temporal_length, dim))
        
        # 时间一致性门控
        self.temporal_gate = nn.Sequential(
            nn.Linear(dim, dim // 4),
            nn.ReLU(),
            nn.Linear(dim // 4, 1),
            nn.Sigmoid()
        )
        
        # 因果掩码 (用于维持时间顺序)
        causal_mask = torch.tril(torch.ones(max_temporal_length, max_temporal_length))
        self.register_buffer('causal_mask', causal_mask)
        
        self.to_out = nn.Linear(inner_dim, dim)
        self.scale = dim_head ** -0.5
        
        # 一致性损失跟踪
        self.consistency_losses = []
        
    def forward(self, x: torch.Tensor, context: Optional[torch.Tensor] = None, 
                temporal_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        时间感知注意力计算
        """
        h = self.heads
        context = context if context is not None else x
        B, L, D = x.shape
        
        q = self.to_q(x)
        k = self.to_k(context)
        v = self.to_v(context)
        
        # 添加时间位置编码 (修复索引越界)
        if temporal_ids is not None:
            # 确保temporal_ids在有效范围内
            max_temporal_id = self.temporal_pe.shape[0] - 1
            temporal_ids_safe = torch.clamp(temporal_ids, 0, max_temporal_id)
            temporal_encoding = self.temporal_pe[temporal_ids_safe]
            q = q + temporal_encoding
            k = k + temporal_encoding
        else:
            # 假设时间顺序排列
            max_t = min(L, self.temporal_pe.shape[0])
            if max_t > 0:
                temporal_encoding = self.temporal_pe[:max_t].unsqueeze(0).expand(B, -1, -1)
                q[:, :max_t] = q[:, :max_t] + temporal_encoding
                k[:, :max_t] = k[:, :max_t] + temporal_encoding
        
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=h), (q, k, v))
        
        # 标准注意力计算
        attn = torch.einsum('b h i d, b h j d -> b h i j', q, k) * self.scale
        
        # 应用因果掩码 (如果需要)
        if L <= self.max_temporal_length:
            causal_mask = self.causal_mask[:L, :L].unsqueeze(0).unsqueeze(0)
            attn = attn.masked_fill(causal_mask == 0, float('-inf'))
        
        attn = F.softmax(attn, dim=-1)
        out = torch.einsum('b h i j, b h j d -> b h i d', attn, v)
        
        # 计算时间一致性损失
        if self.training:
            consistency_loss = self._compute_consistency_loss(out)
            self.consistency_losses.append(consistency_loss)
        
        # 应用时间门控
        out = rearrange(out, 'b h n d -> b n (h d)')
        temporal_weight = self.temporal_gate(x)
        out = out * temporal_weight
        
        return self.to_out(out)
    
    def _compute_consistency_loss(self, attention_output: torch.Tensor) -> torch.Tensor:
        """
        计算时间一致性损失
        惩罚相邻帧之间的剧烈变化
        """
        B, H, L, D = attention_output.shape
        if L < 2:
            return torch.tensor(0.0, device=attention_output.device)
        
        # 相邻帧差异
        frame_diff = attention_output[:, :, 1:] - attention_output[:, :, :-1]
        consistency_loss = torch.mean(torch.norm(frame_diff, dim=-1))
        
        return consistency_loss * self.consistency_loss_weight
    
    def get_consistency_loss(self) -> torch.Tensor:
        """获取累积的一致性损失"""
        if not self.consistency_losses:
            return torch.tensor(0.0)
        return sum(self.consistency_losses) / len(self.consistency_losses)
    
    def reset_consistency_loss(self):
        """重置一致性损失记录"""
        self.consistency_losses = []


class AdaptiveMultiModalAttention(nn.Module):
    """
    自适应多模态注意力 - 核心创新
    根据输入动态选择和融合不同的注意力机制
    """
    
    def __init__(self, dim: int, context_dim: Optional[int] = None, heads: int = 8, 
                 dim_head: int = 64, layer_idx: int = 0, total_layers: int = 12,
                 use_temporal_consistency: bool = True, use_layer_adaptation: bool = True):
        super().__init__()
        self.dim = dim
        self.context_dim = context_dim or dim
        self.heads = heads
        self.dim_head = dim_head
        self.layer_idx = layer_idx
        self.total_layers = total_layers
        self.use_temporal_consistency = use_temporal_consistency
        self.use_layer_adaptation = use_layer_adaptation
        
        # 自适应门控
        self.adaptive_gate = AdaptiveGate(dim, num_strategies=3)
        
        # 三种注意力策略
        self.efficient_attention = EfficientLinearAttention(
            dim=dim, heads=heads, dim_head=dim_head
        )
        self.multiscale_attention = MultiScaleAttention(
            dim=dim, heads=heads, dim_head=dim_head
        )
        
        if use_temporal_consistency:
            self.temporal_attention = TemporalConsistencyAttention(
                dim=dim, heads=heads, dim_head=dim_head
            )
        else:
            # 回退到标准注意力
            self.temporal_attention = self._create_standard_attention(dim, heads, dim_head)
        
        # 跨模态处理 (如果有context)
        if context_dim != dim:
            self.context_proj = nn.Linear(context_dim, dim)
        else:
            self.context_proj = nn.Identity()
        
        # 层级自适应参数
        if use_layer_adaptation:
            self.layer_scale = nn.Parameter(torch.ones(dim) * (0.1 + 0.9 * layer_idx / total_layers))
        else:
            self.layer_scale = None
            
        # 最终输出投影
        self.output_gate = nn.Sequential(
            nn.Linear(dim, dim // 4),
            nn.ReLU(),
            nn.Linear(dim // 4, 1),
            nn.Sigmoid()
        )
        
    def _create_standard_attention(self, dim, heads, dim_head):
        """创建标准注意力作为回退"""
        inner_dim = heads * dim_head
        
        class StandardAttention(nn.Module):
            def __init__(self):
                super().__init__()
                self.to_q = nn.Linear(dim, inner_dim, bias=False)
                self.to_k = nn.Linear(dim, inner_dim, bias=False)
                self.to_v = nn.Linear(dim, inner_dim, bias=False)
                self.to_out = nn.Linear(inner_dim, dim)
                self.scale = dim_head ** -0.5
                
            def forward(self, x, context=None, **kwargs):
                context = context if context is not None else x
                q, k, v = self.to_q(x), self.to_k(context), self.to_v(context)
                q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=heads), (q, k, v))
                attn = torch.einsum('b h i d, b h j d -> b h i j', q, k) * self.scale
                attn = F.softmax(attn, dim=-1)
                out = torch.einsum('b h i j, b h j d -> b h i d', attn, v)
                out = rearrange(out, 'b h n d -> b n (h d)')
                return self.to_out(out)
        
        return StandardAttention()
    
    def forward(self, x: torch.Tensor, context: Optional[torch.Tensor] = None, 
                mask: Optional[torch.Tensor] = None, **kwargs) -> torch.Tensor:
        """
        自适应注意力前向传播
        """
        B, L, D = x.shape
        residual = x
        
        # 处理跨模态输入
        if context is not None:
            context = self.context_proj(context)
        
        # 获取自适应门控权重
        gate_weights, complexity_scores = self.adaptive_gate(x, return_complexity=True)
        
        # 分别计算三种注意力
        efficient_out = self.efficient_attention(x, context)
        multiscale_out = self.multiscale_attention(x, context)
        temporal_out = self.temporal_attention(x, context, **kwargs)
        
        # 加权融合
        adaptive_out = (
            gate_weights[:, :, 0:1] * efficient_out +
            gate_weights[:, :, 1:2] * multiscale_out +
            gate_weights[:, :, 2:3] * temporal_out
        )
        
        # 应用层级缩放 (修复索引越界)
        if self.layer_scale is not None:
            # 确保layer_scale维度匹配
            if self.layer_scale.shape[0] == adaptive_out.shape[-1]:
                adaptive_out = adaptive_out * self.layer_scale.unsqueeze(0).unsqueeze(0)
            else:
                # 如果维度不匹配，跳过层级缩放
                pass
        
        # 输出门控
        output_weight = self.output_gate(x)
        final_out = adaptive_out * output_weight + residual * (1 - output_weight)
        
        return final_out
    
    def get_gate_statistics(self) -> Dict[str, float]:
        """获取门控统计信息，用于分析和调试"""
        if hasattr(self, '_last_gate_weights'):
            weights = self._last_gate_weights
            return {
                'efficient_ratio': weights[:, :, 0].mean().item(),
                'multiscale_ratio': weights[:, :, 1].mean().item(),
                'temporal_ratio': weights[:, :, 2].mean().item(),
            }
        return {}
    
    def get_total_consistency_loss(self) -> torch.Tensor:
        """获取总的一致性损失"""
        if hasattr(self.temporal_attention, 'get_consistency_loss'):
            return self.temporal_attention.get_consistency_loss()
        return torch.tensor(0.0)


def create_adaptive_attention_layer(
    dim: int,
    context_dim: Optional[int] = None,
    heads: int = 8,
    dim_head: int = 64,
    layer_idx: int = 0,
    total_layers: int = 12,
    layer_type: str = "auto"  # "auto", "efficient", "multiscale", "temporal", "adaptive"
) -> nn.Module:
    """
    创建适当的注意力层
    根据层位置和需求自动选择最优配置
    """
    
    if layer_type == "auto":
        # 自动层级策略
        layer_ratio = layer_idx / max(total_layers - 1, 1)
        
        if layer_ratio < 0.3:  # 浅层：效率优先
            use_temporal = False
            use_layer_adaptation = False
        elif layer_ratio < 0.7:  # 中层：平衡
            use_temporal = False
            use_layer_adaptation = True
        else:  # 深层：质量和一致性优先
            use_temporal = True
            use_layer_adaptation = True
            
        return AdaptiveMultiModalAttention(
            dim=dim,
            context_dim=context_dim,
            heads=heads,
            dim_head=dim_head,
            layer_idx=layer_idx,
            total_layers=total_layers,
            use_temporal_consistency=use_temporal,
            use_layer_adaptation=use_layer_adaptation
        )
        
    elif layer_type == "efficient":
        return EfficientLinearAttention(dim=dim, heads=heads, dim_head=dim_head)
    elif layer_type == "multiscale":
        return MultiScaleAttention(dim=dim, heads=heads, dim_head=dim_head)
    elif layer_type == "temporal":
        return TemporalConsistencyAttention(dim=dim, heads=heads, dim_head=dim_head)
    elif layer_type == "adaptive":
        return AdaptiveMultiModalAttention(
            dim=dim,
            context_dim=context_dim,
            heads=heads,
            dim_head=dim_head,
            layer_idx=layer_idx,
            total_layers=total_layers,
            use_temporal_consistency=True,
            use_layer_adaptation=True
        )
    else:
        raise ValueError(f"Unknown layer_type: {layer_type}")


# 导出主要类
__all__ = [
    'AdaptiveGate',
    'EfficientLinearAttention',
    'MultiScaleAttention', 
    'TemporalConsistencyAttention',
    'AdaptiveMultiModalAttention',
    'create_adaptive_attention_layer'
]