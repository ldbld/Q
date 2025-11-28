"""
多尺度金融时间序列预测模型 V2 (Multi-Scale Financial Time Series Forecasting Model V2)

整合顶级量化算法核心思想：
1. TFT (Temporal Fusion Transformer) - 门控残差网络(GRN)、变量选择网络(VSN)
2. BasisFormer - 可学习基函数表示时间模式
3. FEDformer/Autoformer - FFT频域增强
4. TimesNet - 多周期自适应分解
5. iTransformer - 变量间注意力机制
6. SCINet - 多尺度下采样交互

核心创新：
- 频域-时域双路径特征提取
- 可学习基函数捕获通用时间模式
- TFT风格的门控残差网络实现自适应特征处理
- 改进的多尺度TCN（更大感受野）
- 动态变量选择网络（时间自适应）

作者: FreqAI 算法构建专家
版本: V2.0
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple
import numpy as np


# ==================== 基础模块：增强版RevIN ====================
class RevINV2(nn.Module):
    """
    增强版可逆实例归一化
    改进：
    1. 数值稳定性增强（避免除零）
    2. 可选的指数移动平均统计量（更平滑）
    3. 支持多种归一化模式
    """
    def __init__(
        self, 
        num_features: int, 
        eps: float = 1e-5, 
        affine: bool = True,
        subtract_last: bool = False,  # 是否减去最后一个值（差分思想）
    ):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        self.subtract_last = subtract_last
        
        if self.affine:
            self.affine_weight = nn.Parameter(torch.ones(1, 1, num_features))
            self.affine_bias = nn.Parameter(torch.zeros(1, 1, num_features))
        
        # 存储统计量（用于denorm）
        self.register_buffer('mean', torch.zeros(1))
        self.register_buffer('stdev', torch.ones(1))
        self.register_buffer('last_value', torch.zeros(1))
    
    def forward(self, x: torch.Tensor, mode: str = 'norm') -> torch.Tensor:
        if mode == 'norm':
            return self._normalize(x)
        elif mode == 'denorm':
            return self._denormalize(x)
        return x
    
    def _normalize(self, x: torch.Tensor) -> torch.Tensor:
        # x: [batch, seq_len, num_features]
        if self.subtract_last:
            self.last_value = x[:, -1:, :].detach()
            x = x - self.last_value
        
        self.mean = x.mean(dim=1, keepdim=True).detach()
        # 使用unbiased=False获得更稳定的估计
        self.stdev = torch.sqrt(
            x.var(dim=1, keepdim=True, unbiased=False) + self.eps
        ).detach()
        
        x = (x - self.mean) / self.stdev
        
        if self.affine:
            x = x * self.affine_weight + self.affine_bias
        
        return x
    
    def _denormalize(self, x: torch.Tensor) -> torch.Tensor:
        if self.affine:
            x = (x - self.affine_bias) / (self.affine_weight + self.eps)
        
        x = x * self.stdev + self.mean
        
        if self.subtract_last:
            x = x + self.last_value
        
        return x


# ==================== TFT核心模块：门控残差网络(GRN) ====================
class GatedResidualNetwork(nn.Module):
    """
    门控残差网络 (Gated Residual Network) - 来自TFT
    
    特点：
    1. ELU激活的非线性变换
    2. GLU门控机制实现自适应特征选择
    3. 可选的上下文向量调制
    4. 残差连接 + LayerNorm
    
    公式: GRN(a, c) = LayerNorm(a + GLU(η1 + context_proj(c)))
    其中 η1 = W1 * ELU(W2*a + b2) + b1
    """
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: Optional[int] = None,
        context_dim: Optional[int] = None,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim or input_dim
        self.hidden_dim = hidden_dim
        self.context_dim = context_dim
        
        # 输入投影
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        
        # 上下文投影（可选）
        if context_dim is not None:
            self.context_proj = nn.Linear(context_dim, hidden_dim, bias=False)
        else:
            self.context_proj = None
        
        # GLU门控
        self.gate = nn.Linear(hidden_dim, self.output_dim * 2)
        
        # 残差投影（如果维度不匹配）
        if input_dim != self.output_dim:
            self.residual_proj = nn.Linear(input_dim, self.output_dim)
        else:
            self.residual_proj = None
        
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(self.output_dim)
    
    def forward(
        self, 
        x: torch.Tensor, 
        context: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Args:
            x: [batch, ..., input_dim]
            context: [batch, ..., context_dim] 可选的上下文向量
        Returns:
            [batch, ..., output_dim]
        """
        # 非线性变换
        hidden = F.elu(self.fc1(x))
        hidden = self.fc2(hidden)
        
        # 上下文调制
        if context is not None and self.context_proj is not None:
            hidden = hidden + self.context_proj(context)
        
        hidden = self.dropout(hidden)
        
        # GLU门控
        gated = self.gate(hidden)
        value, gate = gated.chunk(2, dim=-1)
        gated_out = value * torch.sigmoid(gate)
        
        # 残差连接
        if self.residual_proj is not None:
            residual = self.residual_proj(x)
        else:
            residual = x
        
        # LayerNorm
        output = self.layer_norm(residual + gated_out)
        
        return output


# ==================== TFT核心模块：变量选择网络(VSN) ====================
class VariableSelectionNetworkV2(nn.Module):
    """
    增强版变量选择网络 - 来自TFT
    
    改进：
    1. 时间自适应：每个时间步独立计算权重
    2. 引入上下文向量影响选择
    3. 使用GRN处理每个变量
    4. Softmax + Sparsemax双重选择
    """
    def __init__(
        self,
        num_features: int,
        hidden_dim: int,
        num_static_features: int = 0,  # 静态特征数（如交易对编码）
        dropout: float = 0.1,
    ):
        super().__init__()
        self.num_features = num_features
        self.hidden_dim = hidden_dim
        
        # 每个变量独立的GRN
        self.variable_grns = nn.ModuleList([
            GatedResidualNetwork(1, hidden_dim, hidden_dim, dropout=dropout)
            for _ in range(num_features)
        ])
        
        # 变量选择GRN（输出权重）
        context_dim = num_static_features if num_static_features > 0 else None
        self.selection_grn = GatedResidualNetwork(
            input_dim=hidden_dim * num_features,
            hidden_dim=hidden_dim,
            output_dim=num_features,
            context_dim=context_dim,
            dropout=dropout
        )
        
        # 静态上下文处理
        if num_static_features > 0:
            self.static_context = nn.Linear(num_static_features, hidden_dim)
        else:
            self.static_context = None
        
        # 存储选择权重（用于可解释性）
        self.selection_weights: Optional[torch.Tensor] = None
    
    def forward(
        self, 
        x: torch.Tensor,
        static_features: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: [batch, seq_len, num_features]
            static_features: [batch, num_static_features] 可选
        Returns:
            weighted_features: [batch, seq_len, hidden_dim]
            selection_weights: [batch, seq_len, num_features]
        """
        batch_size, seq_len, num_features = x.shape
        
        # 每个变量独立处理
        variable_outputs = []
        for i, grn in enumerate(self.variable_grns):
            var_input = x[:, :, i:i+1]  # [batch, seq_len, 1]
            var_output = grn(var_input)  # [batch, seq_len, hidden_dim]
            variable_outputs.append(var_output)
        
        # 拼接所有变量的表示
        combined = torch.cat(variable_outputs, dim=-1)  # [batch, seq_len, hidden_dim * num_features]
        
        # 静态上下文
        context = None
        if static_features is not None and self.static_context is not None:
            context = self.static_context(static_features)  # [batch, hidden_dim]
            context = context.unsqueeze(1).expand(-1, seq_len, -1)  # [batch, seq_len, hidden_dim]
        
        # 计算变量选择权重
        selection_logits = self.selection_grn(combined, context)  # [batch, seq_len, num_features]
        
        # Softmax归一化（时间自适应）
        selection_weights = F.softmax(selection_logits, dim=-1)
        self.selection_weights = selection_weights.detach()
        
        # 加权聚合
        variable_stack = torch.stack(variable_outputs, dim=-1)  # [batch, seq_len, hidden_dim, num_features]
        weighted_features = (variable_stack * selection_weights.unsqueeze(2)).sum(dim=-1)  # [batch, seq_len, hidden_dim]
        
        return weighted_features, selection_weights


# ==================== FFT频域增强模块 ====================
class FFTEnhancement(nn.Module):
    """
    FFT频域增强模块 - 灵感来自FEDformer/Autoformer
    
    核心思想：
    1. 时域→频域转换
    2. 低频（趋势）和高频（细节）分离
    3. 频域特征提取
    4. 频域→时域重构
    """
    def __init__(
        self,
        d_model: int,
        num_freq_components: int = 32,  # 保留的频率成分数
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d_model = d_model
        self.num_freq_components = num_freq_components
        
        # 频域特征提取
        self.freq_proj = nn.Sequential(
            nn.Linear(2, d_model),  # 实部+虚部
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        
        # 低频（趋势）处理
        self.low_freq_proj = nn.Linear(d_model, d_model)
        
        # 高频（细节）处理
        self.high_freq_proj = nn.Linear(d_model, d_model)
        
        # 融合层
        self.fusion = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
        )
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: [batch, seq_len, d_model]
        Returns:
            enhanced: [batch, seq_len, d_model] 增强后的特征
            freq_features: [batch, num_freq, d_model] 频域特征（可用于额外分析）
        """
        batch_size, seq_len, d_model = x.shape
        
        # 时域→频域 (对时间维度做FFT)
        x_freq = torch.fft.rfft(x, dim=1)  # [batch, seq_len//2+1, d_model]
        freq_len = x_freq.shape[1]
        
        # 提取实部和虚部
        real = x_freq.real  # [batch, freq_len, d_model]
        imag = x_freq.imag  # [batch, freq_len, d_model]
        
        # 频域特征处理
        freq_features_list = []
        for i in range(d_model):
            freq_input = torch.stack([real[:, :, i], imag[:, :, i]], dim=-1)  # [batch, freq_len, 2]
            freq_out = self.freq_proj(freq_input)  # [batch, freq_len, d_model]
            freq_features_list.append(freq_out)
        
        # 平均所有特征维度的频域表示
        freq_features = torch.stack(freq_features_list, dim=-1).mean(dim=-1)  # [batch, freq_len, d_model]
        
        # 分离低频和高频
        n_low = min(self.num_freq_components // 2, freq_len)
        n_high = min(self.num_freq_components // 2, freq_len)
        
        low_freq = freq_features[:, :n_low, :]  # 低频成分
        high_freq = freq_features[:, -n_high:, :] if n_high > 0 else freq_features[:, :1, :]  # 高频成分
        
        # 分别处理
        low_processed = self.low_freq_proj(low_freq.mean(dim=1))  # [batch, d_model]
        high_processed = self.high_freq_proj(high_freq.mean(dim=1))  # [batch, d_model]
        
        # 融合
        combined = torch.cat([low_processed, high_processed], dim=-1)  # [batch, d_model * 2]
        global_freq_feat = self.fusion(combined)  # [batch, d_model]
        
        # 扩展到序列长度
        enhanced = x + global_freq_feat.unsqueeze(1)  # [batch, seq_len, d_model]
        enhanced = self.dropout(enhanced)
        
        return enhanced, freq_features


# ==================== 可学习基函数模块 (BasisFormer思想) ====================
class LearnableBasisModule(nn.Module):
    """
    可学习基函数模块 - 灵感来自BasisFormer
    
    核心思想：
    1. 学习K个基函数表示通用时间模式
    2. 通过注意力机制学习每个样本的基函数系数
    3. 线性组合基函数重构/增强表示
    
    优势：
    - 基函数可以捕获周期性、趋势性等通用模式
    - 系数学习实现样本自适应
    """
    def __init__(
        self,
        seq_len: int,
        d_model: int,
        num_basis: int = 8,  # 基函数数量
        dropout: float = 0.1,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.d_model = d_model
        self.num_basis = num_basis
        
        # 可学习的基函数 [num_basis, seq_len, d_model]
        self.basis = nn.Parameter(torch.randn(num_basis, seq_len, d_model) * 0.02)
        
        # 基函数系数预测网络（注意力风格）
        self.query_proj = nn.Linear(d_model, d_model)
        self.key_proj = nn.Linear(d_model, d_model)
        
        # 输出投影
        self.output_proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )
        
        self.dropout = nn.Dropout(dropout)
        
        # 存储系数（用于可解释性）
        self.basis_coefficients: Optional[torch.Tensor] = None
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: [batch, seq_len, d_model]
        Returns:
            enhanced: [batch, seq_len, d_model]
            coefficients: [batch, num_basis] 基函数系数
        """
        batch_size, seq_len, d_model = x.shape
        
        # 计算输入的全局表示（作为query）
        x_global = x.mean(dim=1)  # [batch, d_model]
        query = self.query_proj(x_global)  # [batch, d_model]
        
        # 基函数的全局表示（作为key）
        basis_global = self.basis.mean(dim=1)  # [num_basis, d_model]
        keys = self.key_proj(basis_global)  # [num_basis, d_model]
        
        # 注意力计算系数
        attention_scores = torch.matmul(query, keys.T) / math.sqrt(d_model)  # [batch, num_basis]
        coefficients = F.softmax(attention_scores, dim=-1)  # [batch, num_basis]
        self.basis_coefficients = coefficients.detach()
        
        # 加权组合基函数
        # [batch, num_basis] @ [num_basis, seq_len, d_model] -> [batch, seq_len, d_model]
        basis_expanded = self.basis.unsqueeze(0).expand(batch_size, -1, -1, -1)  # [batch, num_basis, seq_len, d_model]
        coefficients_expanded = coefficients.unsqueeze(-1).unsqueeze(-1)  # [batch, num_basis, 1, 1]
        
        basis_combined = (basis_expanded * coefficients_expanded).sum(dim=1)  # [batch, seq_len, d_model]
        
        # 残差增强
        enhanced = x + self.dropout(self.output_proj(basis_combined))
        
        return enhanced, coefficients


# ==================== 改进的多尺度TCN ====================
class MultiScaleTCN(nn.Module):
    """
    多尺度时序卷积网络
    
    改进：
    1. 更大的膨胀因子范围（覆盖更长历史）
    2. 多分支不同感受野
    3. 门控融合不同尺度
    """
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        kernel_sizes: list = [3, 5, 7],
        max_dilation: int = 64,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        
        # 多分支TCN（不同kernel size）
        self.branches = nn.ModuleList()
        for kernel_size in kernel_sizes:
            branch = self._build_tcn_branch(input_dim, hidden_dim, kernel_size, max_dilation, dropout)
            self.branches.append(branch)
        
        # 门控融合
        self.gate_fc = nn.Linear(hidden_dim * len(kernel_sizes), len(kernel_sizes))
        self.output_proj = nn.Linear(hidden_dim, output_dim)
        
        self.layer_norm = nn.LayerNorm(output_dim)
        self.dropout = nn.Dropout(dropout)
    
    def _build_tcn_branch(
        self, 
        input_dim: int, 
        hidden_dim: int,
        kernel_size: int,
        max_dilation: int,
        dropout: float
    ) -> nn.Sequential:
        """构建单个TCN分支"""
        layers = []
        
        # 计算需要的层数以达到目标感受野
        # 感受野 = sum(kernel_size - 1) * dilation for each layer
        dilation = 1
        in_ch = input_dim
        
        while dilation <= max_dilation:
            padding = (kernel_size - 1) * dilation
            
            layers.extend([
                nn.Conv1d(in_ch, hidden_dim, kernel_size, 
                         padding=padding, dilation=dilation),
                nn.BatchNorm1d(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            ])
            
            in_ch = hidden_dim
            dilation *= 2
        
        return nn.Sequential(*layers)
    
    def _causal_pad(self, x: torch.Tensor, padding: int) -> torch.Tensor:
        """因果填充（左侧填充）"""
        return F.pad(x, (padding, 0))
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [batch, seq_len, input_dim]
        Returns:
            [batch, seq_len, output_dim]
        """
        # 转换为 [batch, input_dim, seq_len] 用于卷积
        x = x.permute(0, 2, 1)
        
        # 多分支处理
        branch_outputs = []
        for branch in self.branches:
            out = x
            for layer in branch:
                if isinstance(layer, nn.Conv1d):
                    # 因果卷积：只保留左侧
                    out = layer(out)
                    # 去除右侧padding
                    padding = layer.padding[0]
                    if padding > 0:
                        out = out[:, :, :-padding]
                else:
                    out = layer(out)
            branch_outputs.append(out)
        
        # [batch, hidden_dim, seq_len] x num_branches
        # 门控融合
        stacked = torch.stack(branch_outputs, dim=1)  # [batch, num_branches, hidden_dim, seq_len]
        
        # 计算每个分支的权重
        # 使用全局平均池化得到每个分支的表示
        branch_features = [out.mean(dim=-1) for out in branch_outputs]  # [batch, hidden_dim] x num_branches
        combined_features = torch.cat(branch_features, dim=-1)  # [batch, hidden_dim * num_branches]
        
        gate_weights = F.softmax(self.gate_fc(combined_features), dim=-1)  # [batch, num_branches]
        gate_weights = gate_weights.unsqueeze(-1).unsqueeze(-1)  # [batch, num_branches, 1, 1]
        
        # 加权融合
        fused = (stacked * gate_weights).sum(dim=1)  # [batch, hidden_dim, seq_len]
        
        # 转换回 [batch, seq_len, output_dim]
        fused = fused.permute(0, 2, 1)
        output = self.layer_norm(self.output_proj(fused))
        
        return output


# ==================== 改进的长期注意力模块 ====================
class ImprovedLongTermAttention(nn.Module):
    """
    改进的长期注意力模块
    
    结合iTransformer的跨变量注意力和稀疏注意力
    """
    def __init__(
        self,
        seq_len: int,
        num_features: int,
        d_model: int,
        nhead: int = 4,
        num_layers: int = 2,
        downsample_factor: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.downsample_factor = downsample_factor
        self.downsampled_len = seq_len // downsample_factor
        
        # 下采样
        self.downsample = nn.AvgPool1d(
            kernel_size=downsample_factor, 
            stride=downsample_factor
        )
        
        # 变量嵌入（iTransformer风格）
        self.var_embed = nn.Linear(self.downsampled_len, d_model)
        self.var_pos_embed = nn.Parameter(torch.zeros(1, num_features, d_model))
        nn.init.trunc_normal_(self.var_pos_embed, std=0.02)
        
        # Transformer编码器
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True,  # Pre-LN更稳定
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # 时间重建（从变量表示恢复时间信息）
        self.time_recon = nn.Linear(d_model, self.downsampled_len)
        
        # 上采样恢复原始长度
        self.upsample = nn.Upsample(scale_factor=downsample_factor, mode='linear', align_corners=False)
        
        # 输出投影
        self.output_proj = nn.Linear(num_features, d_model)
        self.layer_norm = nn.LayerNorm(d_model)
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: [batch, seq_len, num_features]
        Returns:
            long_term_feat: [batch, seq_len, d_model]
            var_attention: [batch, num_features, d_model] 变量级特征（可解释性）
        """
        batch_size, seq_len, num_features = x.shape
        
        # 下采样
        x_down = self.downsample(x.permute(0, 2, 1))  # [batch, num_features, downsampled_len]
        
        # 变量嵌入（每个变量的时间序列作为一个token）
        var_tokens = self.var_embed(x_down) + self.var_pos_embed  # [batch, num_features, d_model]
        
        # 跨变量Transformer
        var_attention = self.transformer(var_tokens)  # [batch, num_features, d_model]
        
        # 时间重建
        time_recon = self.time_recon(var_attention)  # [batch, num_features, downsampled_len]
        
        # 上采样
        time_recon_up = self.upsample(time_recon)  # [batch, num_features, seq_len]
        
        # 投影到d_model
        long_term_feat = self.output_proj(time_recon_up.permute(0, 2, 1))  # [batch, seq_len, d_model]
        long_term_feat = self.layer_norm(long_term_feat)
        
        return long_term_feat, var_attention


# ==================== 自适应融合模块 ====================
class AdaptiveFusionModule(nn.Module):
    """
    自适应融合模块
    
    使用GRN实现多尺度特征的自适应融合
    """
    def __init__(
        self,
        d_model: int,
        num_inputs: int = 4,  # 短期TCN + 长期注意力 + 频域 + 基函数
        dropout: float = 0.1,
    ):
        super().__init__()
        self.num_inputs = num_inputs
        
        # 每个输入的GRN处理
        self.input_grns = nn.ModuleList([
            GatedResidualNetwork(d_model, d_model, d_model, dropout=dropout)
            for _ in range(num_inputs)
        ])
        
        # 权重预测网络
        self.weight_net = nn.Sequential(
            nn.Linear(d_model * num_inputs, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, num_inputs),
        )
        
        # 最终输出
        self.output_grn = GatedResidualNetwork(d_model, d_model, d_model, dropout=dropout)
        
        # 存储融合权重（用于可解释性）
        self.fusion_weights: Optional[torch.Tensor] = None
    
    def forward(self, inputs: list) -> torch.Tensor:
        """
        Args:
            inputs: list of [batch, d_model] 或 [batch, seq_len, d_model]
        Returns:
            fused: [batch, d_model] 或 [batch, seq_len, d_model]
        """
        # 确保所有输入维度一致
        processed = []
        for i, (x, grn) in enumerate(zip(inputs, self.input_grns)):
            processed.append(grn(x))
        
        # 堆叠
        stacked = torch.stack(processed, dim=-1)  # [..., d_model, num_inputs]
        
        # 计算权重
        if processed[0].dim() == 2:
            # [batch, d_model] 情况
            concat = torch.cat(processed, dim=-1)  # [batch, d_model * num_inputs]
            weights = F.softmax(self.weight_net(concat), dim=-1)  # [batch, num_inputs]
            self.fusion_weights = weights.detach()
            
            # 加权融合
            weights = weights.unsqueeze(1)  # [batch, 1, num_inputs]
            fused = (stacked * weights).sum(dim=-1)  # [batch, d_model]
        else:
            # [batch, seq_len, d_model] 情况
            # 使用全局平均计算权重
            global_repr = torch.cat([p.mean(dim=1) for p in processed], dim=-1)  # [batch, d_model * num_inputs]
            weights = F.softmax(self.weight_net(global_repr), dim=-1)  # [batch, num_inputs]
            self.fusion_weights = weights.detach()
            
            # 扩展权重到序列长度
            weights = weights.unsqueeze(1).unsqueeze(2)  # [batch, 1, 1, num_inputs]
            fused = (stacked * weights).sum(dim=-1)  # [batch, seq_len, d_model]
        
        # 最终GRN处理
        output = self.output_grn(fused)
        
        return output


# ==================== 预测头 ====================
class PredictionHeadV2(nn.Module):
    """
    增强版预测头
    
    特点：
    1. 多层GRN处理
    2. 不确定性估计（可选）
    3. 残差连接
    """
    def __init__(
        self,
        d_model: int,
        output_dim: int,
        hidden_dim: Optional[int] = None,
        dropout: float = 0.1,
        estimate_uncertainty: bool = False,
    ):
        super().__init__()
        hidden_dim = hidden_dim or d_model // 2
        self.estimate_uncertainty = estimate_uncertainty
        
        # GRN处理
        self.grn1 = GatedResidualNetwork(d_model, hidden_dim, hidden_dim, dropout=dropout)
        self.grn2 = GatedResidualNetwork(hidden_dim, hidden_dim // 2, hidden_dim // 2, dropout=dropout)
        
        # 均值预测
        self.mean_head = nn.Linear(hidden_dim // 2, output_dim)
        
        # 不确定性预测（可选）
        if estimate_uncertainty:
            self.var_head = nn.Sequential(
                nn.Linear(hidden_dim // 2, output_dim),
                nn.Softplus(),  # 确保方差为正
            )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [batch, d_model] 或 [batch, seq_len, d_model]
        Returns:
            predictions: [batch, output_dim] 或 [batch, seq_len, output_dim]
            (variance): [batch, output_dim] 如果estimate_uncertainty=True
        """
        # 如果是序列，取最后一个时间步
        if x.dim() == 3:
            x = x[:, -1, :]  # [batch, d_model]
        
        h = self.grn1(x)
        h = self.grn2(h)
        
        mean = self.mean_head(h)
        
        if self.estimate_uncertainty:
            var = self.var_head(h)
            return mean, var
        
        return mean


# ==================== 主模型：PyTorchMultiScaleModelV2 ====================
class PyTorchMultiScaleModelV2(nn.Module):
    """
    多尺度金融时间序列预测模型 V2
    
    整合顶级算法：
    1. TFT的GRN门控机制
    2. BasisFormer的可学习基函数
    3. FEDformer的FFT频域增强
    4. iTransformer的跨变量注意力
    5. 改进的多尺度TCN
    
    数据流：
    输入 [batch, seq_len, num_features]
         ↓
    RevIN归一化
         ↓
    变量选择网络 (VSN)
         ↓
    ┌────────────────┬────────────────┬────────────────┐
    │   多尺度TCN     │   长期注意力    │   FFT频域增强   │
    │  (局部高频)     │   (跨变量)      │   (频谱特征)    │
    └────────────────┴────────────────┴────────────────┘
         ↓                  ↓                  ↓
         └──────────────────┼──────────────────┘
                            ↓
                    可学习基函数增强
                            ↓
                    自适应融合模块
                            ↓
                      预测头 (GRN)
                            ↓
                    输出 [batch, output_dim]
    """
    
    def __init__(
        self,
        input_dim: int,
        output_dim: int = 1,
        time_window: int = 64,
        d_model: int = 128,
        # RevIN参数
        use_revin: bool = True,
        subtract_last: bool = True,
        # 变量选择参数
        use_variable_selection: bool = True,
        # TCN参数
        tcn_kernel_sizes: list = [3, 5, 7],
        tcn_max_dilation: int = 32,
        # 长期注意力参数
        downsample_factor: int = 4,
        long_nhead: int = 4,
        long_layers: int = 2,
        # FFT参数
        use_fft: bool = True,
        num_freq_components: int = 32,
        # 基函数参数
        use_basis: bool = True,
        num_basis: int = 8,
        # 通用参数
        dropout: float = 0.15,
        estimate_uncertainty: bool = False,
    ):
        super().__init__()
        
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.time_window = time_window
        self.d_model = d_model
        self.use_revin = use_revin
        self.use_variable_selection = use_variable_selection
        self.use_fft = use_fft
        self.use_basis = use_basis
        
        # ===== 模块1: RevIN归一化 =====
        if use_revin:
            self.revin = RevINV2(
                num_features=input_dim,
                affine=True,
                subtract_last=subtract_last,
            )
        
        # ===== 模块2: 变量选择网络 =====
        if use_variable_selection:
            self.vsn = VariableSelectionNetworkV2(
                num_features=input_dim,
                hidden_dim=d_model,
                dropout=dropout,
            )
            vsn_output_dim = d_model
        else:
            vsn_output_dim = input_dim
            self.input_proj = nn.Linear(input_dim, d_model)
        
        # ===== 模块3: 多尺度TCN =====
        self.tcn = MultiScaleTCN(
            input_dim=vsn_output_dim,
            hidden_dim=d_model,
            output_dim=d_model,
            kernel_sizes=tcn_kernel_sizes,
            max_dilation=tcn_max_dilation,
            dropout=dropout,
        )
        
        # ===== 模块4: 长期注意力 =====
        self.long_term = ImprovedLongTermAttention(
            seq_len=time_window,
            num_features=vsn_output_dim,
            d_model=d_model,
            nhead=long_nhead,
            num_layers=long_layers,
            downsample_factor=downsample_factor,
            dropout=dropout,
        )
        
        # ===== 模块5: FFT频域增强 =====
        if use_fft:
            self.fft_enhance = FFTEnhancement(
                d_model=d_model,
                num_freq_components=num_freq_components,
                dropout=dropout,
            )
        
        # ===== 模块6: 可学习基函数 =====
        if use_basis:
            self.basis_module = LearnableBasisModule(
                seq_len=time_window,
                d_model=d_model,
                num_basis=num_basis,
                dropout=dropout,
            )
        
        # ===== 模块7: 自适应融合 =====
        num_fusion_inputs = 2  # TCN + 长期注意力
        if use_fft:
            num_fusion_inputs += 1
        if use_basis:
            num_fusion_inputs += 1
        
        self.fusion = AdaptiveFusionModule(
            d_model=d_model,
            num_inputs=num_fusion_inputs,
            dropout=dropout,
        )
        
        # ===== 模块8: 预测头 =====
        self.prediction_head = PredictionHeadV2(
            d_model=d_model,
            output_dim=output_dim,
            dropout=dropout,
            estimate_uncertainty=estimate_uncertainty,
        )
        
        # 初始化权重
        self._init_weights()
    
    def _init_weights(self):
        """初始化权重"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: [batch, time_window, num_features]
        Returns:
            output: [batch, output_dim]
        """
        batch_size, seq_len, num_features = x.shape
        
        # ===== Step 1: RevIN归一化 =====
        if self.use_revin:
            x = self.revin(x, mode='norm')
        
        # ===== Step 2: 变量选择 =====
        if self.use_variable_selection:
            x_selected, selection_weights = self.vsn(x)  # [batch, seq_len, d_model]
        else:
            x_selected = self.input_proj(x)  # [batch, seq_len, d_model]
        
        # ===== Step 3: 多尺度TCN (短期高频) =====
        tcn_out = self.tcn(x_selected)  # [batch, seq_len, d_model]
        
        # ===== Step 4: 长期注意力 (跨变量) =====
        # 对于长期模块，使用原始特征以捕获变量间关系
        if self.use_variable_selection:
            long_input = x_selected
        else:
            long_input = x_selected
        long_out, var_attention = self.long_term(long_input)  # [batch, seq_len, d_model]
        
        # ===== Step 5: FFT频域增强 =====
        fusion_inputs = [tcn_out.mean(dim=1), long_out.mean(dim=1)]  # 全局池化
        
        if self.use_fft:
            fft_out, freq_features = self.fft_enhance(x_selected)  # [batch, seq_len, d_model]
            fusion_inputs.append(fft_out.mean(dim=1))
        
        # ===== Step 6: 可学习基函数增强 =====
        if self.use_basis:
            # 基函数作用于TCN输出
            basis_out, basis_coef = self.basis_module(tcn_out)  # [batch, seq_len, d_model]
            fusion_inputs.append(basis_out.mean(dim=1))
        
        # ===== Step 7: 自适应融合 =====
        fused = self.fusion(fusion_inputs)  # [batch, d_model]
        
        # ===== Step 8: 预测 =====
        output = self.prediction_head(fused)  # [batch, output_dim]
        
        return output
    
    def get_interpretable_info(self) -> dict:
        """获取可解释性信息"""
        info = {}
        
        # 变量选择权重
        if self.use_variable_selection and hasattr(self.vsn, 'selection_weights'):
            info['variable_selection_weights'] = self.vsn.selection_weights
        
        # 融合权重
        if hasattr(self.fusion, 'fusion_weights'):
            info['fusion_weights'] = self.fusion.fusion_weights
        
        # 基函数系数
        if self.use_basis and hasattr(self.basis_module, 'basis_coefficients'):
            info['basis_coefficients'] = self.basis_module.basis_coefficients
        
        return info


# ==================== 轻量级版本 ====================
class PyTorchMultiScaleLiteModelV2(nn.Module):
    """
    轻量级多尺度模型V2
    
    简化版本，适用于：
    - 显存有限的GPU
    - 快速实验和验证
    - 特征数量较少的情况
    """
    
    def __init__(
        self,
        input_dim: int,
        output_dim: int = 1,
        time_window: int = 32,
        d_model: int = 64,
        dropout: float = 0.1,
    ):
        super().__init__()
        
        # RevIN
        self.revin = RevINV2(num_features=input_dim, subtract_last=True)
        
        # 简化的TCN
        self.tcn = nn.Sequential(
            nn.Conv1d(input_dim, d_model, kernel_size=3, padding=2, dilation=1),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
            nn.Conv1d(d_model, d_model, kernel_size=3, padding=4, dilation=2),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
            nn.Conv1d(d_model, d_model, kernel_size=3, padding=8, dilation=4),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
        )
        
        # 简化的注意力
        self.attention = nn.MultiheadAttention(d_model, num_heads=4, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(d_model)
        
        # 预测头
        self.head = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, output_dim),
        )
        
        self.time_window = time_window
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # RevIN
        x = self.revin(x, mode='norm')
        
        # TCN
        tcn_in = x.permute(0, 2, 1)  # [batch, features, seq_len]
        tcn_out = self.tcn(tcn_in)
        # 因果裁剪
        tcn_out = tcn_out[:, :, :x.shape[1]]
        tcn_out = tcn_out.permute(0, 2, 1)  # [batch, seq_len, d_model]
        
        # 注意力
        attn_out, _ = self.attention(tcn_out, tcn_out, tcn_out)
        attn_out = self.norm(tcn_out + attn_out)
        
        # 池化
        tcn_pool = tcn_out.mean(dim=1)  # [batch, d_model]
        attn_pool = attn_out.mean(dim=1)  # [batch, d_model]
        
        # 融合预测
        combined = torch.cat([tcn_pool, attn_pool], dim=-1)
        output = self.head(combined)
        
        return output