"""
多尺度金融时间序列预测模型 V2 - FreqAI Regressor 实现

整合顶级量化算法核心思想的增强版模型

核心改进：
1. 更好的损失函数（Quantile Loss + Adaptive Huber）
2. 余弦退火学习率调度 + 热重启
3. 梯度累积支持大batch训练
4. 改进的早停策略（基于验证loss的移动平均）
5. 模型指数移动平均(EMA)提升泛化

作者: FreqAI 算法构建专家
版本: V2.0
"""

import logging
import copy
import math
from typing import Any, Optional, Dict, List, Tuple
from collections import deque
from dataclasses import dataclass, field
from enum import Enum

import numpy as np
import numpy.typing as npt
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from freqtrade.freqai.base_models.BasePyTorchRegressor import BasePyTorchRegressor
from freqtrade.freqai.data_kitchen import FreqaiDataKitchen
from freqtrade.freqai.torch.PyTorchDataConvertor import (
    DefaultPyTorchDataConvertor,
    PyTorchDataConvertor,
)
from freqtrade.freqai.torch.PyTorchModelTrainer import PyTorchTransformerTrainer
from freqtrade.freqai.torch.PyTorchMultiScaleModelV2 import (
    PyTorchMultiScaleModelV2,
    PyTorchMultiScaleLiteModelV2,
)


logger = logging.getLogger(__name__)


# ==================== 智能动态停止模块 ====================
class StopReason(Enum):
    """停止原因枚举"""
    NONE = "none"
    PATIENCE = "patience_exceeded"          # 传统早停
    OVERFITTING = "overfitting_detected"    # 过拟合检测
    CONVERGENCE = "convergence_reached"     # 已收敛
    PLATEAU = "plateau_detected"            # Plateau检测
    GAP_TOO_LARGE = "train_test_gap_large"  # 训练验证差距过大
    OSCILLATION = "loss_oscillation"        # Loss震荡
    MIN_LOSS_REACHED = "min_loss_reached"   # 已达到loss极限


@dataclass
class StopSignals:
    """停止信号集合"""
    should_stop: bool = False
    reason: StopReason = StopReason.NONE
    confidence: float = 0.0  # 停止信号的置信度 0-1
    details: Dict[str, Any] = field(default_factory=dict)


class SmartEarlyStopping:
    """
    智能动态自停模块
    
    检测以下情况并自动停止：
    1. 过拟合：train_loss下降但test_loss上升
    2. 收敛：loss变化率接近0（已达极限）
    3. Plateau：验证loss在窗口内无显著变化
    4. Gap过大：train和test loss差距过大
    5. Loss震荡：test_loss反复波动无明显下降趋势
    6. 极限检测：loss已达到理论下限附近
    
    使用方法：
        stopper = SmartEarlyStopping()
        for epoch in range(n_epochs):
            train_loss = train_one_epoch()
            test_loss = evaluate()
            signals = stopper.check(train_loss, test_loss, epoch)
            if signals.should_stop:
                print(f"停止原因: {signals.reason.value}")
                break
    """
    
    def __init__(
        self,
        # 基础早停
        patience: int = 15,
        min_delta: float = 1e-5,
        
        # 过拟合检测
        overfit_patience: int = 5,          # 连续多少个epoch出现过拟合信号
        max_train_test_gap: float = 3.0,    # train和test loss最大允许差距倍数
        
        # 收敛检测
        convergence_window: int = 10,       # 计算收敛的窗口大小
        convergence_threshold: float = 1e-4,# 变化率阈值（低于此值认为收敛）
        
        # Plateau检测
        plateau_window: int = 15,           # plateau检测窗口
        plateau_threshold: float = 0.02,    # 窗口内相对变化小于此比例认为plateau
        
        # Loss震荡检测
        oscillation_window: int = 10,       # 震荡检测窗口
        oscillation_threshold: float = 0.15,# 变异系数(CV)阈值
        
        # 极限检测
        min_loss_target: Optional[float] = None,  # 目标最小loss（如0.025）
        min_loss_tolerance: float = 0.1,    # 容忍度，达到target*(1+tolerance)认为接近极限
        
        # 综合判断权重
        use_weighted_decision: bool = True,
    ):
        # 参数保存
        self.patience = patience
        self.min_delta = min_delta
        self.overfit_patience = overfit_patience
        self.max_train_test_gap = max_train_test_gap
        self.convergence_window = convergence_window
        self.convergence_threshold = convergence_threshold
        self.plateau_window = plateau_window
        self.plateau_threshold = plateau_threshold
        self.oscillation_window = oscillation_window
        self.oscillation_threshold = oscillation_threshold
        self.min_loss_target = min_loss_target
        self.min_loss_tolerance = min_loss_tolerance
        self.use_weighted_decision = use_weighted_decision
        
        # 历史记录
        self.train_loss_history: List[float] = []
        self.test_loss_history: List[float] = []
        self.epoch_history: List[int] = []
        
        # 状态变量
        self.best_test_loss: float = float('inf')
        self.best_epoch: int = 0
        self.patience_counter: int = 0
        self.overfit_counter: int = 0
        
        # 停止信号历史（用于平滑决策）
        self.stop_signal_history: List[StopSignals] = []
    
    def reset(self):
        """重置状态"""
        self.train_loss_history.clear()
        self.test_loss_history.clear()
        self.epoch_history.clear()
        self.best_test_loss = float('inf')
        self.best_epoch = 0
        self.patience_counter = 0
        self.overfit_counter = 0
        self.stop_signal_history.clear()
    
    def check(self, train_loss: float, test_loss: float, epoch: int) -> StopSignals:
        """
        检查是否应该停止训练
        
        Args:
            train_loss: 当前epoch的训练loss
            test_loss: 当前epoch的验证loss
            epoch: 当前epoch数
        
        Returns:
            StopSignals: 包含是否停止、原因、置信度和详细信息
        """
        # 记录历史
        self.train_loss_history.append(train_loss)
        self.test_loss_history.append(test_loss)
        self.epoch_history.append(epoch)
        
        # 更新最佳loss
        if test_loss < self.best_test_loss - self.min_delta:
            self.best_test_loss = test_loss
            self.best_epoch = epoch
            self.patience_counter = 0
        else:
            self.patience_counter += 1
        
        # 初始化信号
        signals = StopSignals()
        signals.details = {
            'epoch': epoch,
            'train_loss': train_loss,
            'test_loss': test_loss,
            'best_test_loss': self.best_test_loss,
            'patience_counter': self.patience_counter,
        }
        
        # 需要足够的历史数据
        min_history = max(self.convergence_window, self.plateau_window, self.oscillation_window, 5)
        if len(self.test_loss_history) < min_history:
            return signals
        
        # 检查各种停止条件
        stop_reasons = []
        
        # 1. 传统早停（patience）
        if self.patience_counter >= self.patience:
            stop_reasons.append((StopReason.PATIENCE, 0.9, {
                'patience': self.patience,
                'no_improvement_epochs': self.patience_counter,
            }))
        
        # 2. 过拟合检测
        overfit_signal = self._check_overfitting()
        if overfit_signal is not None:
            stop_reasons.append(overfit_signal)
        
        # 3. 收敛检测
        convergence_signal = self._check_convergence()
        if convergence_signal is not None:
            stop_reasons.append(convergence_signal)
        
        # 4. Plateau检测
        plateau_signal = self._check_plateau()
        if plateau_signal is not None:
            stop_reasons.append(plateau_signal)
        
        # 5. Gap检测
        gap_signal = self._check_gap()
        if gap_signal is not None:
            stop_reasons.append(gap_signal)
        
        # 6. 震荡检测
        oscillation_signal = self._check_oscillation()
        if oscillation_signal is not None:
            stop_reasons.append(oscillation_signal)
        
        # 7. 极限检测
        min_loss_signal = self._check_min_loss()
        if min_loss_signal is not None:
            stop_reasons.append(min_loss_signal)
        
        # 综合判断
        if stop_reasons:
            if self.use_weighted_decision:
                # 使用加权决策
                signals = self._weighted_decision(stop_reasons)
            else:
                # 使用第一个满足的条件
                reason, confidence, details = stop_reasons[0]
                signals.should_stop = True
                signals.reason = reason
                signals.confidence = confidence
                signals.details.update(details)
        
        # 记录信号历史
        self.stop_signal_history.append(signals)
        
        return signals
    
    def _check_overfitting(self) -> Optional[Tuple[StopReason, float, Dict]]:
        """检测过拟合：train_loss下降但test_loss上升"""
        if len(self.train_loss_history) < 3:
            return None
        
        recent_window = min(5, len(self.train_loss_history) - 1)
        
        # 计算train_loss趋势（负值表示下降）
        train_trend = np.polyfit(
            range(recent_window),
            self.train_loss_history[-recent_window:],
            1
        )[0]
        
        # 计算test_loss趋势（正值表示上升）
        test_trend = np.polyfit(
            range(recent_window),
            self.test_loss_history[-recent_window:],
            1
        )[0]
        
        # 过拟合信号：train下降但test上升
        if train_trend < -self.convergence_threshold and test_trend > self.convergence_threshold:
            self.overfit_counter += 1
        else:
            self.overfit_counter = max(0, self.overfit_counter - 1)
        
        if self.overfit_counter >= self.overfit_patience:
            confidence = min(0.95, 0.6 + 0.1 * (self.overfit_counter - self.overfit_patience))
            return (StopReason.OVERFITTING, confidence, {
                'train_trend': train_trend,
                'test_trend': test_trend,
                'overfit_counter': self.overfit_counter,
            })
        
        return None
    
    def _check_convergence(self) -> Optional[Tuple[StopReason, float, Dict]]:
        """检测收敛：loss变化率接近0"""
        if len(self.test_loss_history) < self.convergence_window:
            return None
        
        recent = self.test_loss_history[-self.convergence_window:]
        
        # 计算变化率（线性回归斜率）
        slope = np.polyfit(range(len(recent)), recent, 1)[0]
        abs_slope = abs(slope)
        
        # 计算相对变化率
        mean_loss = np.mean(recent)
        relative_slope = abs_slope / max(mean_loss, 1e-6)
        
        if relative_slope < self.convergence_threshold:
            # 确认确实是在一个好的位置收敛
            if self.best_test_loss < float('inf'):
                confidence = min(0.9, 0.5 + 0.4 * (1 - relative_slope / self.convergence_threshold))
                return (StopReason.CONVERGENCE, confidence, {
                    'slope': slope,
                    'relative_slope': relative_slope,
                    'window_mean': mean_loss,
                    'window_std': np.std(recent),
                })
        
        return None
    
    def _check_plateau(self) -> Optional[Tuple[StopReason, float, Dict]]:
        """检测Plateau：验证loss在窗口内无显著变化"""
        if len(self.test_loss_history) < self.plateau_window:
            return None
        
        recent = self.test_loss_history[-self.plateau_window:]
        
        # 计算窗口内的相对变化范围
        min_val = min(recent)
        max_val = max(recent)
        mean_val = np.mean(recent)
        
        if mean_val > 0:
            relative_range = (max_val - min_val) / mean_val
        else:
            relative_range = 0
        
        if relative_range < self.plateau_threshold:
            confidence = min(0.85, 0.5 + 0.35 * (1 - relative_range / self.plateau_threshold))
            return (StopReason.PLATEAU, confidence, {
                'relative_range': relative_range,
                'window_min': min_val,
                'window_max': max_val,
                'window_mean': mean_val,
            })
        
        return None
    
    def _check_gap(self) -> Optional[Tuple[StopReason, float, Dict]]:
        """检测训练和验证loss差距过大"""
        if len(self.train_loss_history) < 5:
            return None
        
        recent_train = np.mean(self.train_loss_history[-5:])
        recent_test = np.mean(self.test_loss_history[-5:])
        
        if recent_train > 0:
            gap_ratio = recent_test / recent_train
        else:
            gap_ratio = 1.0
        
        if gap_ratio > self.max_train_test_gap:
            confidence = min(0.8, 0.4 + 0.1 * (gap_ratio - self.max_train_test_gap))
            return (StopReason.GAP_TOO_LARGE, confidence, {
                'gap_ratio': gap_ratio,
                'recent_train': recent_train,
                'recent_test': recent_test,
            })
        
        return None
    
    def _check_oscillation(self) -> Optional[Tuple[StopReason, float, Dict]]:
        """检测loss震荡"""
        if len(self.test_loss_history) < self.oscillation_window:
            return None
        
        recent = self.test_loss_history[-self.oscillation_window:]
        mean_val = np.mean(recent)
        std_val = np.std(recent)
        
        # 计算变异系数 (CV)
        if mean_val > 0:
            cv = std_val / mean_val
        else:
            cv = 0
        
        # 检查是否有下降趋势
        slope = np.polyfit(range(len(recent)), recent, 1)[0]
        
        # 高CV + 无下降趋势 = 震荡
        if cv > self.oscillation_threshold and slope >= 0:
            confidence = min(0.75, 0.4 + 0.35 * (cv / self.oscillation_threshold - 1))
            return (StopReason.OSCILLATION, confidence, {
                'coefficient_of_variation': cv,
                'slope': slope,
                'window_mean': mean_val,
                'window_std': std_val,
            })
        
        return None
    
    def _check_min_loss(self) -> Optional[Tuple[StopReason, float, Dict]]:
        """检测是否已达到loss极限"""
        if self.min_loss_target is None:
            return None
        
        current_test = self.test_loss_history[-1]
        target_with_tolerance = self.min_loss_target * (1 + self.min_loss_tolerance)
        
        if current_test <= target_with_tolerance:
            # 已接近目标
            distance_ratio = current_test / self.min_loss_target
            confidence = min(0.95, 0.7 + 0.25 * (2 - distance_ratio))
            return (StopReason.MIN_LOSS_REACHED, confidence, {
                'current_loss': current_test,
                'target_loss': self.min_loss_target,
                'tolerance': self.min_loss_tolerance,
                'distance_ratio': distance_ratio,
            })
        
        return None
    
    def _weighted_decision(self, stop_reasons: List[Tuple[StopReason, float, Dict]]) -> StopSignals:
        """加权决策：综合多个停止信号"""
        signals = StopSignals()
        
        # 按置信度排序
        stop_reasons.sort(key=lambda x: x[1], reverse=True)
        
        # 计算综合置信度
        if len(stop_reasons) == 1:
            reason, confidence, details = stop_reasons[0]
            total_confidence = confidence
        else:
            # 多个信号时，综合考虑
            confidences = [r[1] for r in stop_reasons]
            # 使用概率论的方式：P(至少一个成立) = 1 - P(全部不成立)
            total_confidence = 1 - np.prod([1 - c for c in confidences])
        
        # 阈值判断
        stop_threshold = 0.7  # 综合置信度超过此阈值才停止
        
        if total_confidence >= stop_threshold:
            signals.should_stop = True
            signals.reason = stop_reasons[0][0]  # 使用最高置信度的原因
            signals.confidence = total_confidence
            
            # 合并所有详细信息
            all_details = {}
            for reason, conf, details in stop_reasons:
                all_details[reason.value] = {
                    'confidence': conf,
                    **details
                }
            signals.details.update({
                'all_signals': all_details,
                'num_signals': len(stop_reasons),
                'total_confidence': total_confidence,
            })
        
        return signals
    
    def get_status_summary(self) -> str:
        """获取当前状态摘要"""
        if not self.test_loss_history:
            return "No data yet"
        
        current_test = self.test_loss_history[-1]
        current_train = self.train_loss_history[-1] if self.train_loss_history else 0
        
        summary = [
            f"Epochs: {len(self.epoch_history)}",
            f"Train Loss: {current_train:.6f}",
            f"Test Loss: {current_test:.6f}",
            f"Best Test Loss: {self.best_test_loss:.6f} (epoch {self.best_epoch})",
            f"Patience: {self.patience_counter}/{self.patience}",
            f"Overfit Counter: {self.overfit_counter}",
        ]
        
        return " | ".join(summary)


# ==================== 改进的损失函数 ====================
class AdaptiveLoss(nn.Module):
    """
    自适应损失函数
    
    结合多种损失的优点：
    1. Huber Loss (对异常值鲁棒)
    2. Quantile Loss (不确定性感知)
    3. 方向性损失 (关注预测方向正确性)
    """
    def __init__(
        self,
        delta: float = 1.0,
        quantiles: List[float] = [0.1, 0.5, 0.9],
        direction_weight: float = 0.1,
        use_quantile: bool = False,
    ):
        super().__init__()
        self.delta = delta
        self.quantiles = quantiles
        self.direction_weight = direction_weight
        self.use_quantile = use_quantile
        
        # 动态调整的delta
        self.register_buffer('adaptive_delta', torch.tensor(delta))
        self.error_history = deque(maxlen=100)
    
    def huber_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """自适应Huber损失"""
        diff = pred - target
        abs_diff = torch.abs(diff)
        
        # 获取当前的delta值（确保设备兼容）
        delta_val = self.adaptive_delta.item() if isinstance(self.adaptive_delta, torch.Tensor) else self.adaptive_delta
        
        # 二次区域和线性区域
        quadratic = torch.clamp(abs_diff, max=delta_val)
        linear = abs_diff - quadratic
        
        loss = 0.5 * quadratic.pow(2) + delta_val * linear
        return loss.mean()
    
    def quantile_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """分位数损失（适用于多输出预测不同分位数）"""
        losses = []
        for i, q in enumerate(self.quantiles):
            if pred.shape[-1] > i:
                diff = target - pred[..., i:i+1] if pred.dim() > 1 else target - pred
                loss = torch.max(q * diff, (q - 1) * diff)
                losses.append(loss.mean())
        return sum(losses) / len(losses) if losses else torch.tensor(0.0)
    
    def direction_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """方向性损失：预测和真实方向不一致时的惩罚"""
        # 假设预测的是收益率
        pred_direction = torch.sign(pred)
        target_direction = torch.sign(target)
        
        # 方向不一致的惩罚
        wrong_direction = (pred_direction != target_direction).float()
        # 错误程度：方向错误且幅度大的惩罚更重
        magnitude = torch.abs(target)
        
        return (wrong_direction * magnitude).mean()
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        计算综合损失
        """
        # 基础Huber损失
        base_loss = self.huber_loss(pred, target)
        
        # 方向性损失
        if self.direction_weight > 0:
            dir_loss = self.direction_loss(pred, target)
            total_loss = base_loss + self.direction_weight * dir_loss
        else:
            total_loss = base_loss
        
        # 更新误差历史（用于自适应delta）
        with torch.no_grad():
            abs_error = torch.abs(pred - target).mean().item()
            self.error_history.append(abs_error)
            if len(self.error_history) >= 50:
                # 根据历史误差分布调整delta（直接存储为float避免设备问题）
                median_error = np.median(list(self.error_history))
                new_delta = max(0.1, min(2.0, median_error * 1.5))
                self.adaptive_delta.fill_(new_delta)
        
        return total_loss


# ==================== 模型指数移动平均(EMA) ====================
class ModelEMA:
    """
    模型指数移动平均
    
    平滑模型参数，提升泛化能力
    """
    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = decay
        self.shadow = {}
        self.backup = {}
        
        # 复制模型参数
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()
    
    def update(self, model: nn.Module):
        """更新EMA参数"""
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.shadow:
                self.shadow[name] = (
                    self.decay * self.shadow[name] + 
                    (1 - self.decay) * param.data
                )
    
    def apply_shadow(self, model: nn.Module):
        """应用EMA参数到模型"""
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.shadow:
                self.backup[name] = param.data.clone()
                param.data = self.shadow[name]
    
    def restore(self, model: nn.Module):
        """恢复原始参数"""
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.backup:
                param.data = self.backup[name]
        self.backup = {}


# ==================== 增强版训练器 V2 ====================
class EnhancedTrainerV2(PyTorchTransformerTrainer):
    """
    增强版训练器 V2
    
    核心改进：
    1. 余弦退火学习率 + 热重启
    2. 梯度累积支持等效大batch
    3. 智能动态早停（多信号综合判断）
    4. 模型EMA提升泛化
    5. 自动混合精度训练
    6. 梯度裁剪防止梯度爆炸
    7. 增强的TensorBoard日志记录
    8. 过拟合/收敛/Plateau自动检测
    """
    
    def __init__(self, *args, **kwargs):
        # 提取增强版特定参数
        self.gradient_accumulation_steps = kwargs.pop("gradient_accumulation_steps", 1)
        self.use_ema = kwargs.pop("use_ema", True)
        self.ema_decay = kwargs.pop("ema_decay", 0.999)
        self.warmup_epochs = kwargs.pop("warmup_epochs", 5)
        self.min_lr_ratio = kwargs.pop("min_lr_ratio", 0.01)
        
        # 智能早停参数
        self.early_stop_patience = kwargs.pop("early_stop_patience", 15)
        self.early_stop_min_delta = kwargs.pop("early_stop_min_delta", 1e-5)
        self.early_stop_smoothing = kwargs.pop("early_stop_smoothing", 5)  # 移动平均窗口
        
        # 智能停止额外参数
        self.use_smart_stop = kwargs.pop("use_smart_stop", True)
        self.overfit_patience = kwargs.pop("overfit_patience", 5)
        self.max_train_test_gap = kwargs.pop("max_train_test_gap", 3.0)
        self.convergence_window = kwargs.pop("convergence_window", 10)
        self.convergence_threshold = kwargs.pop("convergence_threshold", 1e-4)
        self.plateau_window = kwargs.pop("plateau_window", 15)
        self.plateau_threshold = kwargs.pop("plateau_threshold", 0.02)
        self.min_loss_target = kwargs.pop("min_loss_target", None)  # 例如 0.025
        
        # 学习率调度类型
        self.lr_schedule_type = kwargs.pop("lr_schedule_type", "cosine_warmup")
        
        # TensorBoard相关
        self.use_tensorboard = kwargs.pop("use_tensorboard", False)
        self.log_dir = kwargs.pop("log_dir", None)
        
        super().__init__(*args, **kwargs)
        
        # 如果启用TensorBoard且父类没有正确初始化，手动创建writer
        self._init_enhanced_tensorboard()
        
        # 模型EMA
        self.ema: Optional[ModelEMA] = None
        
        # 智能早停模块
        self.smart_stopper: Optional[SmartEarlyStopping] = None
        
        # 早停状态（后备）
        self.val_loss_history: deque = deque(maxlen=self.early_stop_smoothing * 2)
        self.best_val_loss: float = float('inf')
        self.best_model_state: Optional[dict] = None
        self.patience_counter: int = 0
        
        # Epoch计数器（用于TensorBoard）
        self.global_epoch: int = 0
    
    def _init_enhanced_tensorboard(self):
        """初始化增强的TensorBoard日志"""
        if self.use_tensorboard and self.log_dir:
            try:
                from torch.utils.tensorboard import SummaryWriter
                import os
                os.makedirs(self.log_dir, exist_ok=True)
                self.enhanced_writer = SummaryWriter(log_dir=self.log_dir)
                logger.info(f"TensorBoard增强日志已启用: {self.log_dir}")
            except ImportError:
                logger.warning("TensorBoard未安装，增强日志已禁用")
                self.enhanced_writer = None
        else:
            self.enhanced_writer = None
    
    def _log_scalar(self, tag: str, value: float, step: int):
        """记录标量到TensorBoard"""
        # 使用父类的tb_logger
        if hasattr(self, 'tb_logger') and self.tb_logger is not None:
            self.tb_logger.log_scalar(tag, value, step)
        
        # 同时使用增强的writer
        if hasattr(self, 'enhanced_writer') and self.enhanced_writer is not None:
            self.enhanced_writer.add_scalar(tag, value, step)
    
    def _flush_tensorboard(self):
        """刷新TensorBoard写入"""
        if hasattr(self, 'enhanced_writer') and self.enhanced_writer is not None:
            self.enhanced_writer.flush()
    
    def _init_scheduler(self, total_steps: int, n_epochs: int):
        """初始化学习率调度器"""
        if self.lr_schedule_type == "cosine_warmup":
            # 带热身的余弦退火
            warmup_steps = int(total_steps * self.warmup_epochs / n_epochs)
            
            def lr_lambda(step):
                if step < warmup_steps:
                    # 线性热身
                    return step / max(warmup_steps, 1)
                else:
                    # 余弦退火
                    progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
                    return self.min_lr_ratio + (1 - self.min_lr_ratio) * (
                        1 + math.cos(math.pi * progress)
                    ) / 2
            
            self.scheduler = torch.optim.lr_scheduler.LambdaLR(
                self.optimizer, lr_lambda
            )
        elif self.lr_schedule_type == "cosine_restart":
            # 余弦退火 + 热重启
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
                self.optimizer,
                T_0=max(n_epochs // 4, 10),  # 第一次重启周期
                T_mult=2,  # 周期倍增因子
                eta_min=self.optimizer.param_groups[0]['lr'] * self.min_lr_ratio,
            )
        elif self.lr_schedule_type == "onecycle":
            self.scheduler = torch.optim.lr_scheduler.OneCycleLR(
                self.optimizer,
                max_lr=self.optimizer.param_groups[0]['lr'] * 10,
                total_steps=total_steps,
                pct_start=0.1,
                anneal_strategy='cos',
                final_div_factor=100,
            )
        else:
            # 默认余弦退火
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=n_epochs,
                eta_min=self.optimizer.param_groups[0]['lr'] * self.min_lr_ratio,
            )
    
    def _init_smart_stopper(self):
        """初始化智能早停模块"""
        self.smart_stopper = SmartEarlyStopping(
            patience=self.early_stop_patience,
            min_delta=self.early_stop_min_delta,
            overfit_patience=self.overfit_patience,
            max_train_test_gap=self.max_train_test_gap,
            convergence_window=self.convergence_window,
            convergence_threshold=self.convergence_threshold,
            plateau_window=self.plateau_window,
            plateau_threshold=self.plateau_threshold,
            min_loss_target=self.min_loss_target,
            use_weighted_decision=True,
        )
    
    def fit(self, data_dictionary: dict, splits: list[str]):
        """
        增强版训练流程（含智能动态停止）
        """
        self.model.train()
        
        data_loaders_dictionary = self.create_data_loaders_dictionary(data_dictionary, splits)
        n_obs = len(data_dictionary["train_features"])
        n_epochs = self.n_epochs or self.calc_n_epochs(n_obs=n_obs)
        
        # 初始化学习率调度器
        total_steps = n_epochs * len(data_loaders_dictionary["train"]) // self.gradient_accumulation_steps
        self._init_scheduler(total_steps, n_epochs)
        
        # 初始化EMA
        if self.use_ema:
            self.ema = ModelEMA(self.model, decay=self.ema_decay)
        
        # 初始化智能早停
        if self.use_smart_stop:
            self._init_smart_stopper()
        
        # 检查是否有验证集
        has_test = "test" in splits
        
        logger.info(f"开始训练V2: {n_epochs} epochs, batch_size={self.batch_size}, "
                   f"grad_accum={self.gradient_accumulation_steps}, EMA={self.use_ema}, "
                   f"SmartStop={self.use_smart_stop}, TensorBoard={self.use_tensorboard}")
        
        batch_counter = 0
        global_step = 0
        
        for epoch in range(n_epochs):
            # ===== 训练阶段 =====
            self.model.train()
            epoch_loss = 0.0
            n_batches = 0
            accumulated_loss = 0.0
            
            self.optimizer.zero_grad(set_to_none=True)
            
            for batch_idx, batch_data in enumerate(data_loaders_dictionary["train"]):
                xb, yb = batch_data
                xb = xb.to(self.device)
                yb = yb.to(self.device)
                
                # 混合精度前向传播
                if self.scaler is not None:
                    with torch.amp.autocast('cuda'):
                        yb_pred = self.model(xb)
                        # 形状对齐
                        if yb_pred.dim() != yb.dim():
                            if yb_pred.dim() == 2 and yb.dim() == 3:
                                yb = yb.squeeze(1)
                            elif yb_pred.dim() == 3 and yb.dim() == 2:
                                yb_pred = yb_pred.squeeze(1)
                        loss = self.criterion(yb_pred, yb)
                        loss = loss / self.gradient_accumulation_steps
                    
                    self.scaler.scale(loss).backward()
                    accumulated_loss += loss.item()
                else:
                    yb_pred = self.model(xb)
                    if yb_pred.dim() != yb.dim():
                        if yb_pred.dim() == 2 and yb.dim() == 3:
                            yb = yb.squeeze(1)
                        elif yb_pred.dim() == 3 and yb.dim() == 2:
                            yb_pred = yb_pred.squeeze(1)
                    loss = self.criterion(yb_pred, yb)
                    loss = loss / self.gradient_accumulation_steps
                    loss.backward()
                    accumulated_loss += loss.item()
                
                # 梯度累积完成后更新
                if (batch_idx + 1) % self.gradient_accumulation_steps == 0:
                    if self.scaler is not None:
                        if self.grad_clip > 0:
                            self.scaler.unscale_(self.optimizer)
                            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                        self.scaler.step(self.optimizer)
                        self.scaler.update()
                    else:
                        if self.grad_clip > 0:
                            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                        self.optimizer.step()
                    
                    self.optimizer.zero_grad(set_to_none=True)
                    
                    # 更新EMA
                    if self.ema is not None:
                        self.ema.update(self.model)
                    
                    # 学习率调度（每步）
                    if self.scheduler is not None and self.lr_schedule_type in ("onecycle", "cosine_warmup"):
                        self.scheduler.step()
                    
                    # 记录
                    actual_loss = accumulated_loss * self.gradient_accumulation_steps
                    self._log_scalar("train_loss_step", actual_loss, batch_counter)
                    batch_counter += 1
                    epoch_loss += actual_loss
                    n_batches += 1
                    accumulated_loss = 0.0
                    global_step += 1
            
            # 学习率调度（每epoch）
            if self.scheduler is not None and self.lr_schedule_type in ("cosine", "cosine_restart"):
                self.scheduler.step()
            
            avg_train_loss = epoch_loss / max(n_batches, 1)
            
            # 记录学习率和训练损失
            current_lr = self.optimizer.param_groups[0]['lr']
            self._log_scalar("learning_rate", current_lr, epoch)
            self._log_scalar("train_loss", avg_train_loss, epoch)
            self._log_scalar("epoch", epoch, epoch)
            
            # ===== 验证阶段 =====
            if has_test:
                # 使用EMA模型进行验证（如果启用）
                if self.ema is not None:
                    self.ema.apply_shadow(self.model)
                
                test_loss = self._evaluate(data_loaders_dictionary["test"])
                self._log_scalar("test_loss", test_loss, epoch)
                self._log_scalar("val_loss", test_loss, epoch)  # 兼容性名称
                
                if self.ema is not None:
                    self.ema.restore(self.model)
                
                # 更新验证loss历史
                self.val_loss_history.append(test_loss)
                
                # 计算移动平均（更稳定的早停判断）
                if len(self.val_loss_history) >= self.early_stop_smoothing:
                    smoothed_loss = np.mean(list(self.val_loss_history)[-self.early_stop_smoothing:])
                else:
                    smoothed_loss = test_loss
                
                self._log_scalar("test_loss_smoothed", smoothed_loss, epoch)
                self._log_scalar("val_loss_smoothed", smoothed_loss, epoch)  # 兼容性名称
                
                # ===== 智能动态停止检测 =====
                should_stop = False
                stop_reason = ""
                
                if self.use_smart_stop and self.smart_stopper is not None:
                    # 使用智能停止模块
                    stop_signals = self.smart_stopper.check(avg_train_loss, test_loss, epoch)
                    
                    # 记录智能停止的各项指标到TensorBoard
                    self._log_scalar("smart_stop/confidence", stop_signals.confidence, epoch)
                    self._log_scalar("smart_stop/patience", self.smart_stopper.patience_counter, epoch)
                    self._log_scalar("smart_stop/overfit_counter", self.smart_stopper.overfit_counter, epoch)
                    self._log_scalar("smart_stop/best_loss", self.smart_stopper.best_test_loss, epoch)
                    
                    if stop_signals.should_stop:
                        should_stop = True
                        stop_reason = stop_signals.reason.value
                        logger.info(f"智能停止触发: {stop_reason}")
                        logger.info(f"  置信度: {stop_signals.confidence:.2%}")
                        logger.info(f"  详情: {stop_signals.details}")
                    
                    # 更新最佳模型（使用智能停止的判断）
                    if self.smart_stopper.best_test_loss < self.best_val_loss:
                        self.best_val_loss = self.smart_stopper.best_test_loss
                        if self.ema is not None:
                            self.ema.apply_shadow(self.model)
                        self.best_model_state = copy.deepcopy(self.model.state_dict())
                        if self.ema is not None:
                            self.ema.restore(self.model)
                        logger.info(f"Epoch {epoch}: 新的最佳验证loss={self.best_val_loss:.6f}")
                    
                    self.patience_counter = self.smart_stopper.patience_counter
                else:
                    # 使用传统早停
                    self._log_scalar("best_val_loss", self.best_val_loss if self.best_val_loss < float('inf') else smoothed_loss, epoch)
                    self._log_scalar("patience_counter", self.patience_counter, epoch)
                    
                    if smoothed_loss < self.best_val_loss - self.early_stop_min_delta:
                        self.best_val_loss = smoothed_loss
                        if self.ema is not None:
                            self.ema.apply_shadow(self.model)
                        self.best_model_state = copy.deepcopy(self.model.state_dict())
                        if self.ema is not None:
                            self.ema.restore(self.model)
                        self.patience_counter = 0
                        logger.info(f"Epoch {epoch}: 新的最佳验证loss={smoothed_loss:.6f}")
                    else:
                        self.patience_counter += 1
                    
                    if self.patience_counter >= self.early_stop_patience:
                        should_stop = True
                        stop_reason = "patience_exceeded"
                
                # 检查是否应该停止
                if should_stop:
                    logger.info(f"训练停止: epoch {epoch}, 原因={stop_reason}")
                    break
                
                # 日志
                if epoch == 0 or (epoch + 1) % 10 == 0:
                    status_msg = f"Epoch {epoch}: train_loss={avg_train_loss:.6f}, test_loss={test_loss:.6f}"
                    if self.use_smart_stop and self.smart_stopper:
                        status_msg += f", best={self.smart_stopper.best_test_loss:.6f}, patience={self.smart_stopper.patience_counter}"
                    else:
                        status_msg += f", smoothed={smoothed_loss:.6f}, best={self.best_val_loss:.6f}, patience={self.patience_counter}"
                    logger.info(status_msg)
            else:
                # 没有验证集
                if avg_train_loss < self.best_val_loss:
                    self.best_val_loss = avg_train_loss
                    self.best_model_state = copy.deepcopy(self.model.state_dict())
                
                if epoch == 0 or (epoch + 1) % 10 == 0:
                    logger.info(f"Epoch {epoch}: train_loss={avg_train_loss:.6f}, lr={current_lr:.2e}")
        
        # 恢复最佳模型
        if self.best_model_state is not None:
            self.model.load_state_dict(self.best_model_state)
            logger.info(f"已恢复最佳模型 (best_val_loss={self.best_val_loss:.6f})")
        
        # 如果使用EMA，最终应用EMA参数
        if self.ema is not None and self.best_model_state is None:
            self.ema.apply_shadow(self.model)
            logger.info("已应用EMA参数")
        
        logger.info(f"训练完成: epochs={epoch+1}/{n_epochs}, best_loss={self.best_val_loss:.6f}")
        
        # 刷新TensorBoard
        self._flush_tensorboard()
        
        # 更新全局epoch计数
        self.global_epoch += epoch + 1
    
    @torch.no_grad()
    def _evaluate(self, data_loader: DataLoader) -> float:
        """评估模型"""
        self.model.eval()
        total_loss = 0.0
        total_samples = 0
        
        for batch_data in data_loader:
            xb, yb = batch_data
            xb = xb.to(self.device)
            yb = yb.to(self.device)
            
            yb_pred = self.model(xb)
            
            # 形状对齐
            if yb_pred.dim() != yb.dim():
                if yb_pred.dim() == 2 and yb.dim() == 3:
                    yb = yb.squeeze(1)
                elif yb_pred.dim() == 3 and yb.dim() == 2:
                    yb_pred = yb_pred.squeeze(1)
            
            loss = self.criterion(yb_pred, yb)
            
            batch_size = xb.size(0)
            total_loss += loss.item() * batch_size
            total_samples += batch_size
        
        self.model.train()
        return total_loss / max(total_samples, 1)


# ==================== FreqAI Regressor V2 ====================
class PyTorchMultiScaleRegressorV2(BasePyTorchRegressor):
    """
    多尺度金融时间序列预测回归模型 V2
    
    整合顶级量化算法：
    - TFT门控残差网络(GRN)
    - BasisFormer可学习基函数
    - FEDformer FFT频域增强
    - iTransformer跨变量注意力
    - 改进的多尺度TCN
    
    配置示例 (config.json):
    {
        "freqai": {
            "enabled": true,
            "conv_width": 128,
            "feature_parameters": {
                "include_timeframes": ["5m", "15m", "1h"],
                "label_period_candles": 12,
                "indicator_periods_candles": [10, 20, 50]
            },
            "model_training_parameters": {
                "learning_rate": 3e-4,
                "trainer_kwargs": {
                    "n_epochs": 200,
                    "batch_size": 64,
                    "gradient_accumulation_steps": 2,
                    "use_ema": true,
                    "ema_decay": 0.999,
                    "warmup_epochs": 10,
                    "early_stop_patience": 20,
                    "lr_schedule_type": "cosine_warmup"
                },
                "model_kwargs": {
                    "d_model": 128,
                    "use_revin": true,
                    "subtract_last": true,
                    "use_variable_selection": true,
                    "tcn_kernel_sizes": [3, 5, 7],
                    "tcn_max_dilation": 32,
                    "downsample_factor": 4,
                    "long_nhead": 4,
                    "long_layers": 2,
                    "use_fft": true,
                    "num_freq_components": 32,
                    "use_basis": true,
                    "num_basis": 8,
                    "dropout": 0.15
                }
            }
        }
    }
    """
    
    @property
    def data_convertor(self) -> PyTorchDataConvertor:
        return DefaultPyTorchDataConvertor(target_tensor_type=torch.float)
    
    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        config = self.freqai_info.get("model_training_parameters", {})
        self.learning_rate: float = config.get("learning_rate", 3e-4)
        self.model_kwargs: dict[str, Any] = config.get("model_kwargs", {})
        self.trainer_kwargs: dict[str, Any] = config.get("trainer_kwargs", {})
        
        # 设置默认参数
        self._set_default_kwargs()
    
    def _set_default_kwargs(self):
        """设置模型默认参数"""
        model_defaults = {
            "d_model": 128,
            "use_revin": True,
            "subtract_last": True,
            "use_variable_selection": True,
            "tcn_kernel_sizes": [3, 5, 7],
            "tcn_max_dilation": 32,
            "downsample_factor": 4,
            "long_nhead": 4,
            "long_layers": 2,
            "use_fft": True,
            "num_freq_components": 32,
            "use_basis": True,
            "num_basis": 8,
            "dropout": 0.15,
            "estimate_uncertainty": False,
            "use_lite_model": False,
        }
        for key, value in model_defaults.items():
            if key not in self.model_kwargs:
                self.model_kwargs[key] = value
        
        trainer_defaults = {
            "n_epochs": 200,
            "batch_size": 64,
            "gradient_accumulation_steps": 2,
            "use_ema": True,
            "ema_decay": 0.999,
            "warmup_epochs": 10,
            "early_stop_patience": 20,
            "early_stop_smoothing": 5,
            "lr_schedule_type": "cosine_warmup",
        }
        for key, value in trainer_defaults.items():
            if key not in self.trainer_kwargs:
                self.trainer_kwargs[key] = value
    
    def fit(self, data_dictionary: dict, dk: FreqaiDataKitchen, **kwargs) -> Any:
        """
        训练多尺度预测模型V2
        """
        n_features = data_dictionary["train_features"].shape[-1]
        n_labels = data_dictionary["train_labels"].shape[-1]
        
        logger.info(f"开始训练多尺度模型V2: {n_features} 特征, {n_labels} 标签, 窗口 {self.window_size}")
        
        # 是否使用轻量版
        use_lite = self.model_kwargs.get("use_lite_model", False)
        
        # 排除不传递给模型的参数
        excluded_model_params = {"use_lite_model"}
        model_params = {k: v for k, v in self.model_kwargs.items() if k not in excluded_model_params}
        
        if use_lite:
            logger.info("使用轻量级模型架构 (MultiScaleLiteV2)")
            model = PyTorchMultiScaleLiteModelV2(
                input_dim=n_features,
                output_dim=n_labels,
                time_window=self.window_size,
                d_model=model_params.get("d_model", 64),
                dropout=model_params.get("dropout", 0.1),
            )
        else:
            logger.info("使用完整模型架构 (MultiScaleV2)")
            model = PyTorchMultiScaleModelV2(
                input_dim=n_features,
                output_dim=n_labels,
                time_window=self.window_size,
                **model_params,
            )
        
        model.to(self.device)
        
        # 打印模型信息
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        logger.info(f"模型参数量: {total_params:,} (可训练: {trainable_params:,})")
        
        if torch.cuda.is_available():
            allocated = torch.cuda.memory_allocated() / 1024**3
            logger.info(f"GPU显存: 已分配 {allocated:.2f}GB")
        
        # 创建优化器（分组学习率）
        optimizer = self._create_optimizer(model)
        
        # 使用自适应损失函数
        criterion = AdaptiveLoss(
            delta=1.0,
            direction_weight=0.1,  # 添加方向性惩罚
        )
        
        # 排除不传递给训练器的参数
        excluded_trainer_params = {"device"}
        trainer_params = {k: v for k, v in self.trainer_kwargs.items() if k not in excluded_trainer_params}
        
        # 创建训练器
        trainer = EnhancedTrainerV2(
            model=model,
            optimizer=optimizer,
            criterion=criterion,
            device=self.device,
            data_convertor=self.data_convertor,
            window_size=self.window_size,
            tb_logger=self.tb_logger,
            **trainer_params,
        )
        
        # 执行训练
        trainer.fit(data_dictionary, self.splits)
        
        # 记录训练后显存
        if torch.cuda.is_available():
            allocated = torch.cuda.memory_allocated() / 1024**3
            logger.info(f"训练后GPU显存: 已分配 {allocated:.2f}GB")
        
        return trainer
    
    def _create_optimizer(self, model: nn.Module) -> torch.optim.Optimizer:
        """创建优化器，使用分组学习率"""
        param_groups = []
        
        # 不同模块使用不同学习率
        tcn_params = []
        attention_params = []
        basis_params = []
        other_params = []
        
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if 'tcn' in name.lower():
                tcn_params.append(param)
            elif 'attention' in name.lower() or 'transformer' in name.lower() or 'long_term' in name.lower():
                attention_params.append(param)
            elif 'basis' in name.lower():
                basis_params.append(param)
            else:
                other_params.append(param)
        
        base_lr = self.learning_rate
        
        # TCN：快速适应局部模式
        if tcn_params:
            param_groups.append({
                'params': tcn_params,
                'lr': base_lr * 1.2,
                'name': 'tcn',
                'weight_decay': 1e-4,
            })
        
        # Attention：稳定学习全局关系
        if attention_params:
            param_groups.append({
                'params': attention_params,
                'lr': base_lr * 0.8,
                'name': 'attention',
                'weight_decay': 1e-5,
            })
        
        # Basis：学习通用模式
        if basis_params:
            param_groups.append({
                'params': basis_params,
                'lr': base_lr * 0.5,  # 基函数学习率更低
                'name': 'basis',
                'weight_decay': 1e-5,
            })
        
        # 其他参数
        if other_params:
            param_groups.append({
                'params': other_params,
                'lr': base_lr,
                'name': 'other',
                'weight_decay': 1e-4,
            })
        
        if not param_groups:
            param_groups = [{'params': model.parameters(), 'lr': base_lr}]
        
        # 使用AdamW
        optimizer = torch.optim.AdamW(
            param_groups,
            lr=base_lr,
            betas=(0.9, 0.999),
            eps=1e-8,
        )
        
        return optimizer
    
    def predict(
        self, unfiltered_df: pd.DataFrame, dk: FreqaiDataKitchen, **kwargs
    ) -> tuple[pd.DataFrame, npt.NDArray[np.int_]]:
        """
        使用训练好的模型进行预测
        """
        dk.find_features(unfiltered_df)
        dk.data_dictionary["prediction_features"], _ = dk.filter_features(
            unfiltered_df, dk.training_features_list, training_filter=False
        )
        
        dk.data_dictionary["prediction_features"], outliers, _ = dk.feature_pipeline.transform(
            dk.data_dictionary["prediction_features"], outlier_check=True
        )
        
        x = self.data_convertor.convert_x(
            dk.data_dictionary["prediction_features"], device=self.device
        )
        
        # 添加batch维度
        x = x.unsqueeze(0)
        
        # 检查模型是否可用
        if self.model is None or self.model.model is None:
            logger.warning("模型未训练，返回零预测")
            n_labels = len(dk.label_list)
            zeros_pred = np.zeros((x.shape[1], n_labels))
            pred_df = pd.DataFrame(zeros_pred, columns=dk.label_list)
            dk.do_predict = outliers
            dk.DI_values = np.zeros(outliers.shape[0])
            return (pred_df, dk.do_predict)
        
        self.model.model.eval()
        yb = torch.empty(0).to(self.device)
        
        with torch.no_grad():
            if x.shape[1] > self.window_size:
                ws = self.window_size
                n_predictions = x.shape[1] - ws + 1
                
                for i in range(n_predictions):
                    xb = x[:, i : i + ws, :].to(self.device)
                    y = self.model.model(xb)
                    if y.dim() == 2:
                        y = y.unsqueeze(1)
                    yb = torch.cat((yb, y), dim=1)
            else:
                yb = self.model.model(x)
                if yb.dim() == 2:
                    yb = yb.unsqueeze(1)
        
        yb = yb.cpu().squeeze(0)
        pred_df = pd.DataFrame(yb.detach().numpy(), columns=dk.label_list)
        pred_df, _, _ = dk.label_pipeline.inverse_transform(pred_df)
        
        if self.ft_params.get("DI_threshold", 0) > 0:
            dk.DI_values = dk.feature_pipeline["di"].di_values
        else:
            dk.DI_values = np.zeros(outliers.shape[0])
        dk.do_predict = outliers
        
        # 填充前面窗口大小的预测值
        n_original = x.shape[1]
        n_pred = len(pred_df)
        n_padding = n_original - n_pred
        
        if n_padding > 0:
            zeros_df = pd.DataFrame(
                np.zeros((n_padding, len(pred_df.columns))),
                columns=pred_df.columns
            )
            pred_df = pd.concat([zeros_df, pred_df], axis=0, ignore_index=True)
        
        return (pred_df, dk.do_predict)
    
    def get_interpretable_info(self) -> Optional[dict]:
        """获取模型可解释性信息"""
        if self.model is None or self.model.model is None:
            return None
        
        if hasattr(self.model.model, 'get_interpretable_info'):
            return self.model.model.get_interpretable_info()
        
        return None