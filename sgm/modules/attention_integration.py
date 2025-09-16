 """
自适应注意力机制集成模块
========================================

将新开发的AdaptiveMultiModalAttention集成到现有的SVD-XT架构中，
实现无缝替换和优化。

核心功能：
1. 注意力机制的动态替换
2. 模型配置的自动调整
3. 训练和推理的兼容性保证
"""

import torch
import torch.nn as nn
from typing import Dict, Any, Optional, Union, List
import logging
from pathlib import Path

from .adaptive_attention import AdaptiveMultiModalAttention, create_adaptive_attention_layer
from .attention import CrossAttention, MemoryEfficientCrossAttention


logger = logging.getLogger(__name__)


class AttentionReplacementConfig:
    """注意力替换配置"""
    
    def __init__(
        self,
        replacement_strategy: str = "progressive",  # "progressive", "full", "selective"
        start_layer: int = 3,  # 开始替换的层数
        end_layer: int = -1,   # 结束替换的层数 (-1表示到最后)
        adaptive_gate_enabled: bool = True,
        layer_adaptation_enabled: bool = True,
        temporal_consistency_enabled: bool = True,
        consistency_loss_weight: float = 0.01,
        performance_mode: str = "balanced"  # "speed", "quality", "balanced"
    ):
        self.replacement_strategy = replacement_strategy
        self.start_layer = start_layer
        self.end_layer = end_layer
        self.adaptive_gate_enabled = adaptive_gate_enabled
        self.layer_adaptation_enabled = layer_adaptation_enabled
        self.temporal_consistency_enabled = temporal_consistency_enabled
        self.consistency_loss_weight = consistency_loss_weight
        self.performance_mode = performance_mode
        
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            'replacement_strategy': self.replacement_strategy,
            'start_layer': self.start_layer,
            'end_layer': self.end_layer,
            'adaptive_gate_enabled': self.adaptive_gate_enabled,
            'layer_adaptation_enabled': self.layer_adaptation_enabled,
            'temporal_consistency_enabled': self.temporal_consistency_enabled,
            'consistency_loss_weight': self.consistency_loss_weight,
            'performance_mode': self.performance_mode
        }
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'AttentionReplacementConfig':
        """从字典创建配置"""
        return cls(**config_dict)


class AdaptiveAttentionIntegrator:
    """自适应注意力集成器"""
    
    def __init__(self, config: AttentionReplacementConfig):
        self.config = config
        self.replacement_history = []
        self.consistency_losses = []
        
    def should_replace_layer(self, layer_idx: int, total_layers: int) -> bool:
        """判断是否应该替换指定层的注意力"""
        end_layer = self.config.end_layer if self.config.end_layer >= 0 else total_layers
        
        if self.config.replacement_strategy == "full":
            return True
        elif self.config.replacement_strategy == "progressive":
            return self.config.start_layer <= layer_idx <= end_layer
        elif self.config.replacement_strategy == "selective":
            # 选择性替换：中间层和深层
            return layer_idx >= total_layers // 3
        else:
            return False
    
    def create_replacement_attention(
        self,
        original_attention: nn.Module,
        layer_idx: int,
        total_layers: int
    ) -> nn.Module:
        """创建替换的注意力层"""
        
        # 从原始注意力提取参数
        if hasattr(original_attention, 'query_dim'):
            dim = original_attention.query_dim
        elif hasattr(original_attention, 'to_q'):
            dim = original_attention.to_q.in_features
        else:
            raise ValueError(f"无法从原始注意力层提取维度信息: {type(original_attention)}")
        
        # 提取其他参数
        heads = getattr(original_attention, 'heads', 8)
        context_dim = getattr(original_attention, 'context_dim', None)
        
        # 根据性能模式调整参数
        if self.config.performance_mode == "speed":
            use_temporal = False
            use_layer_adaptation = False
        elif self.config.performance_mode == "quality":
            use_temporal = True
            use_layer_adaptation = True
        else:  # balanced
            # 只在中后层使用时间一致性
            use_temporal = layer_idx >= total_layers // 2
            use_layer_adaptation = True
        
        # 创建自适应注意力层
        adaptive_attention = AdaptiveMultiModalAttention(
            dim=dim,
            context_dim=context_dim,
            heads=heads,
            layer_idx=layer_idx,
            total_layers=total_layers,
            use_temporal_consistency=use_temporal and self.config.temporal_consistency_enabled,
            use_layer_adaptation=use_layer_adaptation and self.config.layer_adaptation_enabled
        )
        
        # 尝试复制权重（如果兼容）
        self._transfer_weights(original_attention, adaptive_attention)
        
        return adaptive_attention
    
    def _transfer_weights(
        self,
        source: nn.Module,
        target: nn.Module
    ) -> bool:
        """尝试从源注意力层转移权重到目标层"""
        try:
            # 转移QKV权重
            if hasattr(source, 'to_q') and hasattr(target, 'quality_attention'):
                if hasattr(target.quality_attention, 'to_q'):
                    target.quality_attention.to_q.weight.data.copy_(source.to_q.weight.data)
                    logger.info("已转移Q权重")
                    
            if hasattr(source, 'to_k') and hasattr(target, 'quality_attention'):
                if hasattr(target.quality_attention, 'to_k'):
                    target.quality_attention.to_k.weight.data.copy_(source.to_k.weight.data)
                    logger.info("已转移K权重")
                    
            if hasattr(source, 'to_v') and hasattr(target, 'quality_attention'):
                if hasattr(target.quality_attention, 'to_v'):
                    target.quality_attention.to_v.weight.data.copy_(source.to_v.weight.data)
                    logger.info("已转移V权重")
            
            # 转移输出层权重
            if hasattr(source, 'to_out') and hasattr(target, 'quality_attention'):
                if hasattr(target.quality_attention, 'to_out'):
                    target.quality_attention.to_out[0].weight.data.copy_(source.to_out[0].weight.data)
                    if source.to_out[0].bias is not None:
                        target.quality_attention.to_out[0].bias.data.copy_(source.to_out[0].bias.data)
                    logger.info("已转移输出权重")
            
            return True
            
        except Exception as e:
            logger.warning(f"权重转移失败: {e}")
            return False
    
    def replace_attention_in_model(
        self,
        model: nn.Module,
        target_modules: List[str] = None
    ) -> Dict[str, Any]:
        """在模型中替换注意力机制"""
        
        if target_modules is None:
            target_modules = [
                'attn1', 'attn2',  # UNet中的自注意力和交叉注意力
                'self_attn', 'cross_attn',  # Transformer中的注意力
                'attention'  # 通用注意力模块
            ]
        
        replacement_log = {
            'total_replaced': 0,
            'successful_transfers': 0,
            'failed_transfers': 0,
            'replaced_modules': []
        }
        
        # 递归查找并替换注意力模块
        total_layers = self._count_attention_layers(model, target_modules)
        layer_idx = 0
        
        def replace_recursive(module: nn.Module, name: str = "") -> None:
            nonlocal layer_idx
            
            for child_name, child_module in module.named_children():
                full_name = f"{name}.{child_name}" if name else child_name
                
                # 检查是否是目标注意力模块
                if any(target in child_name for target in target_modules):
                    if isinstance(child_module, (CrossAttention, MemoryEfficientCrossAttention)):
                        
                        if self.should_replace_layer(layer_idx, total_layers):
                            # 创建替换的注意力层
                            new_attention = self.create_replacement_attention(
                                child_module, layer_idx, total_layers
                            )
                            
                            # 替换模块
                            setattr(module, child_name, new_attention)
                            
                            # 记录替换信息
                            replacement_info = {
                                'module_name': full_name,
                                'layer_idx': layer_idx,
                                'original_type': type(child_module).__name__,
                                'new_type': type(new_attention).__name__
                            }
                            
                            replacement_log['replaced_modules'].append(replacement_info)
                            replacement_log['total_replaced'] += 1
                            
                            logger.info(f"已替换注意力模块: {full_name} (层{layer_idx})")
                        
                        layer_idx += 1
                
                # 递归处理子模块
                replace_recursive(child_module, full_name)
        
        replace_recursive(model)
        
        logger.info(f"注意力替换完成: 总共替换 {replacement_log['total_replaced']} 个模块")
        return replacement_log
    
    def _count_attention_layers(
        self,
        model: nn.Module,
        target_modules: List[str]
    ) -> int:
        """统计模型中的注意力层数量"""
        count = 0
        
        def count_recursive(module: nn.Module) -> None:
            nonlocal count
            for child_name, child_module in module.named_children():
                if any(target in child_name for target in target_modules):
                    if isinstance(child_module, (CrossAttention, MemoryEfficientCrossAttention)):
                        count += 1
                count_recursive(child_module)
        
        count_recursive(model)
        return count
    
    def collect_consistency_losses(self, model: nn.Module) -> torch.Tensor:
        """收集模型中所有的一致性损失"""
        consistency_losses = []
        
        def collect_recursive(module: nn.Module) -> None:
            if isinstance(module, AdaptiveMultiModalAttention):
                # 这里需要在前向传播时收集损失
                # 实际实现中，损失会在forward时计算并存储
                pass
            
            for child_module in module.children():
                collect_recursive(child_module)
        
        collect_recursive(model)
        
        if consistency_losses:
            return torch.stack(consistency_losses).mean()
        else:
            return torch.tensor(0.0)


class EnhancedModelWrapper(nn.Module):
    """增强的模型包装器
    
    为集成自适应注意力的模型提供额外功能：
    1. 一致性损失收集
    2. 注意力权重监控
    3. 性能统计
    """
    
    def __init__(
        self,
        base_model: nn.Module,
        config: AttentionReplacementConfig
    ):
        super().__init__()
        self.base_model = base_model
        self.config = config
        self.consistency_losses = []
        self.attention_weights_history = []
        self.performance_stats = {
            'forward_count': 0,
            'total_consistency_loss': 0.0
        }
        
        # 应用注意力替换
        integrator = AdaptiveAttentionIntegrator(config)
        self.replacement_log = integrator.replace_attention_in_model(base_model)
        
        logger.info(f"模型包装完成，替换了 {self.replacement_log['total_replaced']} 个注意力模块")
    
    def forward(self, *args, **kwargs):
        """增强的前向传播"""
        self.performance_stats['forward_count'] += 1
        
        # 清空之前的一致性损失
        self.consistency_losses.clear()
        
        # 注册hook来收集一致性损失
        hooks = []
        
        def consistency_loss_hook(module, input, output):
            if isinstance(module, AdaptiveMultiModalAttention):
                # 如果模块返回了一致性损失，收集它
                if isinstance(output, tuple) and len(output) > 2:
                    consistency_loss = output[2]
                    if consistency_loss is not None:
                        self.consistency_losses.append(consistency_loss)
        
        # 注册hooks
        for module in self.base_model.modules():
            if isinstance(module, AdaptiveMultiModalAttention):
                hook = module.register_forward_hook(consistency_loss_hook)
                hooks.append(hook)
        
        try:
            # 执行基础模型的前向传播
            output = self.base_model(*args, **kwargs)
            
            # 计算总一致性损失
            if self.consistency_losses:
                total_consistency_loss = torch.stack(self.consistency_losses).mean()
                self.performance_stats['total_consistency_loss'] += total_consistency_loss.item()
                
                # 如果配置要求，将一致性损失添加到输出中
                if self.config.consistency_loss_weight > 0:
                    if isinstance(output, dict):
                        output['consistency_loss'] = total_consistency_loss * self.config.consistency_loss_weight
                    elif isinstance(output, tuple):
                        output = output + (total_consistency_loss * self.config.consistency_loss_weight,)
                    else:
                        # 单一输出，无法添加损失，记录警告
                        logger.warning("无法将一致性损失添加到单一输出中")
            
            return output
            
        finally:
            # 清理hooks
            for hook in hooks:
                hook.remove()
    
    def get_performance_stats(self) -> Dict[str, Any]:
        """获取性能统计信息"""
        stats = self.performance_stats.copy()
        if stats['forward_count'] > 0:
            stats['avg_consistency_loss'] = stats['total_consistency_loss'] / stats['forward_count']
        else:
            stats['avg_consistency_loss'] = 0.0
        
        stats['replacement_info'] = self.replacement_log
        return stats
    
    def save_config(self, path: Union[str, Path]) -> None:
        """保存配置"""
        config_dict = {
            'attention_replacement_config': self.config.to_dict(),
            'replacement_log': self.replacement_log,
            'performance_stats': self.get_performance_stats()
        }
        
        import json
        with open(path, 'w') as f:
            json.dump(config_dict, f, indent=2)
        
        logger.info(f"配置已保存到: {path}")


def create_enhanced_model(
    base_model: nn.Module,
    enhancement_level: str = "balanced",  # "minimal", "balanced", "aggressive"
    custom_config: Optional[AttentionReplacementConfig] = None
) -> EnhancedModelWrapper:
    """
    创建增强的模型
    
    Args:
        base_model: 原始模型
        enhancement_level: 增强级别
        custom_config: 自定义配置
        
    Returns:
        EnhancedModelWrapper: 增强的模型包装器
    """
    
    if custom_config is not None:
        config = custom_config
    else:
        # 根据增强级别创建配置
        if enhancement_level == "minimal":
            config = AttentionReplacementConfig(
                replacement_strategy="selective",
                start_layer=6,
                adaptive_gate_enabled=True,
                layer_adaptation_enabled=False,
                temporal_consistency_enabled=False,
                performance_mode="speed"
            )
        elif enhancement_level == "balanced":
            config = AttentionReplacementConfig(
                replacement_strategy="progressive",
                start_layer=3,
                adaptive_gate_enabled=True,
                layer_adaptation_enabled=True,
                temporal_consistency_enabled=True,
                performance_mode="balanced"
            )
        elif enhancement_level == "aggressive":
            config = AttentionReplacementConfig(
                replacement_strategy="full",
                start_layer=0,
                adaptive_gate_enabled=True,
                layer_adaptation_enabled=True,
                temporal_consistency_enabled=True,
                consistency_loss_weight=0.02,
                performance_mode="quality"
            )
        else:
            raise ValueError(f"未知的增强级别: {enhancement_level}")
    
    return EnhancedModelWrapper(base_model, config)


# 导出主要功能
__all__ = [
    'AttentionReplacementConfig',
    'AdaptiveAttentionIntegrator', 
    'EnhancedModelWrapper',
    'create_enhanced_model'
]