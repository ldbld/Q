"""
波段预测模型 (Swing Prediction Model)

专为高频交易设计的波段幅度预测模型
核心创新：
1. 预测波段幅度（而非单点收益率）
2. 多任务学习：同时预测方向、幅度、持续时间
3. 不确定性估计：输出预测置信度
4. 频域增强：使用FFT捕获周期性模式

Author: FreqAI 算法构建专家
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


# ==================== 模块一：RevIN (可逆实例归一化) ====================
class RevIN(nn.Module):
    """
    Reversible Instance Normalization
    用于处理金融时间序列的非平稳性
    """
    def __init__(self, num_features: int, eps: float = 1e-5, affine: bool = True):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        
        if self.affine:
            self.affine_weight = nn.Parameter(torch.ones(1, 1, num_features))
            self.affine_bias = nn.Parameter(torch.zeros(1, 1, num_features))
    
    def forward(self, x: torch.Tensor, mode: str = 'norm') -> torch.Tensor:
        """
        Args:
            x: [batch, seq_len, num_features]
            mode: 'norm' 或 'denorm'
        """
        if mode == 'norm':
            self._get_statistics(x)
            x = self._normalize(x)
        elif mode == 'denorm':
            x = self._denormalize(x)
        return x
    
    def _get_statistics(self, x: torch.Tensor):
        """计算均值和标准差"""
        self.mean = x.mean(dim=1, keepdim=True).detach()
        self.stdev = torch.sqrt(x.var(dim=1, keepdim=True, unbiased=False) + self.eps).detach()
    
    def _normalize(self, x: torch.Tensor) -> torch.Tensor:
        x = (x - self.mean) / self.stdev
        if self.affine:
            x = x * self.affine_weight + self.affine_bias
        return x
    
    def _denormalize(self, x: torch.Tensor) -> torch.Tensor:
        if self.affine:
            x = (x - self.affine_bias) / (self.affine_weight + self.eps)
        x = x * self.stdev + self.mean
        return x


# ==================== 模块二：频域增强模块 ====================
class FrequencyEnhancement(nn.Module):
    """
    频域增强模块
    使用FFT提取周期性模式，增强对市场周期的感知
    """
    def __init__(self, seq_len: int, d_model: int, top_k: int = 5):
        super().__init__()
        self.seq_len = seq_len
        self.top_k = top_k
        
        # 频域特征投影
        self.freq_proj = nn.Linear(seq_len // 2 + 1, d_model)
        
        # 频域注意力
        self.freq_attn = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, d_model),
            nn.Sigmoid()
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [batch, seq_len, num_features]
        Returns:
            [batch, d_model] 频域特征
        """
        batch_size, seq_len, num_features = x.shape
        
        # 对每个特征做FFT
        x_fft = torch.fft.rfft(x, dim=1)  # [batch, seq_len//2+1, num_features]
        
        # 取幅度谱
        x_amp = torch.abs(x_fft)  # [batch, freq_len, num_features]
        
        # 全局平均（跨特征）
        x_amp_mean = x_amp.mean(dim=2)  # [batch, freq_len]
        
        # 投影到d_model
        freq_feat = self.freq_proj(x_amp_mean)  # [batch, d_model]
        
        # 频域注意力加权
        attn = self.freq_attn(freq_feat)
        freq_feat = freq_feat * attn
        
        return freq_feat


# ==================== 模块三：多尺度TCN ====================
class CausalConv1d(nn.Module):
    """因果卷积层"""
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, 
                 dilation: int = 1, dropout: float = 0.1):
        super().__init__()
        self.padding = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, 
                              dilation=dilation, padding=self.padding)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.BatchNorm1d(out_channels)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv(x)
        out = out[:, :, :-self.padding] if self.padding > 0 else out
        out = self.norm(out)
        out = F.gelu(out)
        out = self.dropout(out)
        return out


class MultiScaleTCN(nn.Module):
    """
    多尺度TCN，同时提取短期、中期特征
    """
    def __init__(self, in_channels: int, out_channels: int, 
                 scales: list = [1, 2, 4], dropout: float = 0.1):
        super().__init__()
        
        self.branches = nn.ModuleList()
        for scale in scales:
            branch = nn.Sequential(
                CausalConv1d(in_channels, out_channels, kernel_size=3, 
                            dilation=scale, dropout=dropout),
                CausalConv1d(out_channels, out_channels, kernel_size=3, 
                            dilation=scale * 2, dropout=dropout)
            )
            self.branches.append(branch)
        
        # 融合层
        self.fusion = nn.Conv1d(out_channels * len(scales), out_channels, 1)
        self.residual = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [batch, in_channels, seq_len]
        """
        branch_outputs = []
        for branch in self.branches:
            branch_outputs.append(branch(x))
        
        # 拼接多尺度特征
        multi_scale = torch.cat(branch_outputs, dim=1)  # [batch, out_channels * num_scales, seq_len]
        
        # 融合
        fused = self.fusion(multi_scale)  # [batch, out_channels, seq_len]
        
        # 残差连接
        output = fused + self.residual(x)
        
        return output


# ==================== 模块四：波动率感知注意力 ====================
class VolatilityAwareAttention(nn.Module):
    """
    波动率感知注意力
    在高波动时期增加注意力权重，低波动时期降低
    """
    def __init__(self, d_model: int, nhead: int = 4, dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        
        # 波动率估计
        self.vol_estimator = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
            nn.Sigmoid()
        )
        
        # 多头注意力
        self.multihead_attn = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=True
        )
        
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        
        # FFN
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout)
        )
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: [batch, seq_len, d_model]
        Returns:
            output: [batch, seq_len, d_model]
            volatility: [batch, seq_len, 1] 波动率估计
        """
        # 估计波动率
        volatility = self.vol_estimator(x)  # [batch, seq_len, 1]
        
        # 波动率加权注意力
        attn_out, _ = self.multihead_attn(x, x, x)
        
        # 用波动率加权（高波动时关注更多）
        attn_out = attn_out * (0.5 + volatility)
        
        x = self.norm1(x + attn_out)
        
        # FFN
        ffn_out = self.ffn(x)
        x = self.norm2(x + ffn_out)
        
        return x, volatility


# ==================== 模块五：多任务预测头 ====================
class SwingPredictionHead(nn.Module):
    """
    波段预测头 - 多任务学习
    
    同时预测：
    1. swing_amplitude: 波段幅度 (%)
    2. swing_direction: 波段方向概率 (上涨/下跌/横盘)
    3. swing_duration: 波段持续时间（K线数）
    4. uncertainty: 预测不确定性
    """
    def __init__(self, d_model: int, dropout: float = 0.1):
        super().__init__()
        
        # 共享表示层
        self.shared = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout)
        )
        
        # 任务1：波段幅度回归（上涨和下跌分开预测）
        self.amplitude_head = nn.Sequential(
            nn.Linear(d_model // 2, d_model // 4),
            nn.GELU(),
            nn.Linear(d_model // 4, 2),  # [max_up, max_down]
            nn.Softplus()  # 确保非负
        )
        
        # 任务2：波段方向分类（3类：上涨优先/下跌优先/震荡）
        self.direction_head = nn.Sequential(
            nn.Linear(d_model // 2, d_model // 4),
            nn.GELU(),
            nn.Linear(d_model // 4, 3)  # [up_first, down_first, sideways]
        )
        
        # 任务3：波段持续时间回归
        self.duration_head = nn.Sequential(
            nn.Linear(d_model // 2, d_model // 4),
            nn.GELU(),
            nn.Linear(d_model // 4, 1),
            nn.Softplus()  # 确保非负
        )
        
        # 任务4：不确定性估计（预测方差）
        self.uncertainty_head = nn.Sequential(
            nn.Linear(d_model // 2, d_model // 4),
            nn.GELU(),
            nn.Linear(d_model // 4, 1),
            nn.Softplus()  # 确保正数
        )
    
    def forward(self, x: torch.Tensor) -> dict:
        """
        Args:
            x: [batch, d_model]
        Returns:
            dict with keys:
                - amplitude: [batch, 2] (max_up, max_down in %)
                - direction_logits: [batch, 3] (up_first, down_first, sideways)
                - direction_probs: [batch, 3] (softmax of logits)
                - duration: [batch, 1] (expected candles)
                - uncertainty: [batch, 1] (prediction variance)
        """
        shared_feat = self.shared(x)
        
        amplitude = self.amplitude_head(shared_feat)
        direction_logits = self.direction_head(shared_feat)
        direction_probs = F.softmax(direction_logits, dim=-1)
        duration = self.duration_head(shared_feat)
        uncertainty = self.uncertainty_head(shared_feat)
        
        return {
            'amplitude': amplitude,  # [batch, 2]
            'direction_logits': direction_logits,  # [batch, 3]
            'direction_probs': direction_probs,  # [batch, 3]
            'duration': duration,  # [batch, 1]
            'uncertainty': uncertainty  # [batch, 1]
        }


# ==================== 主模型：波段预测模型 ====================
class PyTorchSwingModel(nn.Module):
    """
    波段预测模型 (Swing Prediction Model)
    
    专为高频交易设计，预测未来N根K线的波段特征
    
    核心创新：
    1. 多尺度TCN捕获不同时间尺度的模式
    2. 频域增强识别周期性行为
    3. 波动率感知注意力动态调整
    4. 多任务预测头同时输出幅度/方向/持续时间/置信度
    
    输入: [batch, time_window, num_features]
    输出: dict with amplitude, direction, duration, uncertainty
    """
    
    def __init__(
        self,
        input_dim: int,
        time_window: int = 64,
        d_model: int = 64,
        # TCN参数
        tcn_channels: int = 64,
        tcn_scales: list = None,
        # 注意力参数
        nhead: int = 4,
        num_attn_layers: int = 2,
        # 频域参数
        use_freq: bool = True,
        freq_top_k: int = 5,
        # 通用参数
        dropout: float = 0.1,
        use_revin: bool = True,
    ):
        super().__init__()
        
        if tcn_scales is None:
            tcn_scales = [1, 2, 4]
        
        self.input_dim = input_dim
        self.time_window = time_window
        self.d_model = d_model
        self.use_revin = use_revin
        self.use_freq = use_freq
        
        # RevIN
        if use_revin:
            self.revin = RevIN(num_features=input_dim)
        
        # 输入投影
        self.input_proj = nn.Linear(input_dim, d_model)
        
        # 多尺度TCN
        self.tcn = MultiScaleTCN(
            in_channels=d_model,
            out_channels=d_model,
            scales=tcn_scales,
            dropout=dropout
        )
        
        # 波动率感知注意力层
        self.attn_layers = nn.ModuleList([
            VolatilityAwareAttention(d_model, nhead, dropout)
            for _ in range(num_attn_layers)
        ])
        
        # 频域增强
        if use_freq:
            self.freq_enhance = FrequencyEnhancement(time_window, d_model, freq_top_k)
            self.freq_fusion = nn.Linear(d_model * 2, d_model)
        
        # 全局池化
        self.global_pool = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
        )
        
        # 多任务预测头
        self.prediction_head = SwingPredictionHead(d_model, dropout)
        
        # 初始化
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
    
    def forward(self, x: torch.Tensor) -> dict:
        """
        Args:
            x: [batch, time_window, num_features]
        Returns:
            dict with prediction outputs
        """
        batch_size = x.shape[0]
        
        # RevIN
        if self.use_revin:
            x = self.revin(x, mode='norm')
        
        # 保存原始输入用于频域分析
        x_orig = x
        
        # 输入投影
        x = self.input_proj(x)  # [batch, seq_len, d_model]
        
        # TCN处理 (需要转置)
        x = x.permute(0, 2, 1)  # [batch, d_model, seq_len]
        x = self.tcn(x)  # [batch, d_model, seq_len]
        x = x.permute(0, 2, 1)  # [batch, seq_len, d_model]
        
        # 波动率感知注意力
        volatilities = []
        for attn_layer in self.attn_layers:
            x, vol = attn_layer(x)
            volatilities.append(vol)
        
        # 全局池化
        x_pooled = x.permute(0, 2, 1)  # [batch, d_model, seq_len]
        x_pooled = self.global_pool(x_pooled).squeeze(-1)  # [batch, d_model]
        
        # 频域增强
        if self.use_freq:
            freq_feat = self.freq_enhance(x_orig)  # [batch, d_model]
            x_pooled = self.freq_fusion(torch.cat([x_pooled, freq_feat], dim=-1))
        
        # 多任务预测
        outputs = self.prediction_head(x_pooled)
        
        # 添加波动率信息
        avg_volatility = torch.stack(volatilities, dim=0).mean(dim=0)  # [batch, seq_len, 1]
        outputs['avg_volatility'] = avg_volatility.mean(dim=1)  # [batch, 1]
        
        return outputs
    
    def get_swing_signal(self, outputs: dict, threshold: float = 0.3) -> dict:
        """
        根据模型输出生成交易信号
        
        Args:
            outputs: 模型输出
            threshold: 置信度阈值
        Returns:
            signal dict with action, confidence, expected_profit
        """
        amplitude = outputs['amplitude']  # [batch, 2] - [max_up, max_down]
        direction_probs = outputs['direction_probs']  # [batch, 3]
        uncertainty = outputs['uncertainty']  # [batch, 1]
        
        # 计算置信度 = 1 - 归一化不确定性
        confidence = 1.0 / (1.0 + uncertainty)
        
        # 获取最可能的方向
        # 0: up_first, 1: down_first, 2: sideways
        direction = torch.argmax(direction_probs, dim=-1)
        direction_confidence = direction_probs.max(dim=-1).values
        
        # 计算预期收益
        max_up = amplitude[:, 0]
        max_down = amplitude[:, 1]
        
        # 生成信号
        signals = {
            'direction': direction,  # 0=long, 1=short, 2=hold
            'confidence': confidence.squeeze(-1) * direction_confidence,
            'expected_up': max_up,
            'expected_down': max_down,
            'uncertainty': uncertainty.squeeze(-1)
        }
        
        return signals


# ==================== FreqAI兼容的输出层 ====================
class SwingModelForFreqAI(PyTorchSwingModel):
    """
    FreqAI兼容版本的波段预测模型
    
    输出格式: [batch, output_dim] 其中 output_dim 包含：
    - amplitude_up: 预测上涨幅度
    - amplitude_down: 预测下跌幅度  
    - direction_score: 方向评分 (-1到+1)
    - confidence: 置信度 (0到1)
    """
    
    def __init__(
        self,
        input_dim: int,
        output_dim: int = 4,  # [amp_up, amp_down, direction, confidence]
        time_window: int = 64,
        **kwargs
    ):
        super().__init__(
            input_dim=input_dim,
            time_window=time_window,
            **kwargs
        )
        self.output_dim = output_dim
        
        # 如果output_dim != 4，添加一个映射层
        if output_dim != 4:
            self.output_mapper = nn.Linear(4, output_dim)
        else:
            self.output_mapper = None
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        FreqAI兼容的输出格式
        
        Args:
            x: [batch, time_window, num_features]
        Returns:
            [batch, output_dim]
        """
        # 获取多任务输出
        outputs = super().forward(x)
        
        amplitude = outputs['amplitude']  # [batch, 2]
        direction_probs = outputs['direction_probs']  # [batch, 3]
        uncertainty = outputs['uncertainty']  # [batch, 1]
        
        # 计算方向评分: +1表示强烈看多, -1表示强烈看空, 0表示中性
        # direction_probs: [up_first, down_first, sideways]
        direction_score = direction_probs[:, 0] - direction_probs[:, 1]  # [batch]
        direction_score = direction_score.unsqueeze(-1)  # [batch, 1]
        
        # 计算置信度
        confidence = 1.0 / (1.0 + uncertainty)  # [batch, 1]
        
        # 组合输出: [amp_up, amp_down, direction, confidence]
        combined = torch.cat([
            amplitude,  # [batch, 2]
            direction_score,  # [batch, 1]
            confidence  # [batch, 1]
        ], dim=-1)  # [batch, 4]
        
        # 如果需要不同的输出维度
        if self.output_mapper is not None:
            combined = self.output_mapper(combined)
        
        return combined


# ==================== 简化版模型（显存优化）====================
class PyTorchSwingLiteModel(nn.Module):
    """
    轻量级波段预测模型
    适用于显存有限的GPU
    """
    
    def __init__(
        self,
        input_dim: int,
        output_dim: int = 4,
        time_window: int = 32,
        d_model: int = 32,
        dropout: float = 0.1,
    ):
        super().__init__()
        
        self.revin = RevIN(num_features=input_dim)
        
        # 简化的TCN
        self.tcn = nn.Sequential(
            nn.Conv1d(input_dim, d_model, kernel_size=3, padding=1),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(d_model, d_model, kernel_size=3, padding=1, dilation=2),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        
        # 简单注意力
        self.attn = nn.MultiheadAttention(d_model, num_heads=2, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(d_model)
        
        # 输出层
        self.output = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, output_dim)
        )
        
        # 特殊处理不同输出
        self.amplitude_activation = nn.Softplus()  # 确保幅度非负
        self.confidence_activation = nn.Sigmoid()  # 置信度在0-1之间
        
        self.output_dim = output_dim
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [batch, seq_len, num_features]
        Returns:
            [batch, output_dim] = [amp_up, amp_down, direction, confidence]
        """
        x = self.revin(x, mode='norm')
        
        # TCN
        x = x.permute(0, 2, 1)  # [batch, features, seq]
        x = self.tcn(x)  # [batch, d_model, seq]
        x = x.permute(0, 2, 1)  # [batch, seq, d_model]
        
        # 注意力
        attn_out, _ = self.attn(x, x, x)
        x = self.norm(x + attn_out)
        
        # 全局池化
        x = x.mean(dim=1)  # [batch, d_model]
        
        # 输出
        out = self.output(x)  # [batch, output_dim]
        
        # 对不同输出应用不同激活
        if self.output_dim >= 4:
            # amp_up, amp_down使用Softplus
            out[:, :2] = self.amplitude_activation(out[:, :2])
            # direction保持原样（可以是负数）
            # confidence使用Sigmoid
            out[:, 3:4] = self.confidence_activation(out[:, 3:4])
        
        return out