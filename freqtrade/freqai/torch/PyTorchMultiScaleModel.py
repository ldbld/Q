"""
多尺度金融时间序列预测模型 (Multi-Scale Financial Time Series Forecasting Model)

基于论文《新型多尺度金融时间序列预测算法设计》实现

核心架构：
1. RevIN预处理：逐变量归一化，处理非平稳性
2. 短期模块（TCN + Patch Attention）：捕获高频局部模式
3. 长期模块（iTransformer风格）：捕获跨变量长期趋势
4. 特征融合与自适应选择：门控机制 + 变量选择网络
5. 预测输出

作者: FreqAI 算法构建专家
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


# ==================== 模块一：RevIN (可逆实例归一化) ====================
class RevIN(nn.Module):
    """
    Reversible Instance Normalization
    用于处理金融时间序列的非平稳性
    
    参考: https://openreview.net/forum?id=cGDAkQo1C0p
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


# ==================== 模块二：短期模式提取 (TCN + Patch) ====================
class CausalConv1d(nn.Module):
    """因果卷积层，确保不泄露未来信息"""
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, 
                 dilation: int = 1, dropout: float = 0.1):
        super().__init__()
        self.padding = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, 
                              dilation=dilation, padding=self.padding)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.BatchNorm1d(out_channels)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [batch, channels, seq_len]
        """
        out = self.conv(x)
        # 去除右侧padding，确保因果性
        out = out[:, :, :-self.padding] if self.padding > 0 else out
        out = self.norm(out)
        out = F.gelu(out)
        out = self.dropout(out)
        return out


class TCNBlock(nn.Module):
    """时序卷积网络块"""
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3,
                 num_layers: int = 3, dropout: float = 0.1):
        super().__init__()
        layers = []
        for i in range(num_layers):
            dilation = 2 ** i
            in_ch = in_channels if i == 0 else out_channels
            layers.append(CausalConv1d(in_ch, out_channels, kernel_size, dilation, dropout))
        self.network = nn.Sequential(*layers)
        
        # 残差连接
        self.residual = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [batch, channels, seq_len]
        """
        return self.network(x) + self.residual(x)


class PatchEmbedding(nn.Module):
    """将时间序列分割成Patch并嵌入"""
    def __init__(self, seq_len: int, patch_size: int, d_model: int, num_features: int):
        super().__init__()
        self.patch_size = patch_size
        self.num_patches = seq_len // patch_size
        self.patch_embed = nn.Linear(patch_size * num_features, d_model)
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches, d_model))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [batch, seq_len, num_features]
        Returns:
            [batch, num_patches, d_model]
        """
        batch_size, seq_len, num_features = x.shape
        
        # 裁剪到能被patch_size整除
        x = x[:, :self.num_patches * self.patch_size, :]
        
        # 重塑为patches: [batch, num_patches, patch_size * num_features]
        x = x.reshape(batch_size, self.num_patches, self.patch_size * num_features)
        
        # 嵌入 + 位置编码
        x = self.patch_embed(x) + self.pos_embed
        return x


class ShortTermModule(nn.Module):
    """
    短期模式提取模块
    结合TCN（捕获局部高频模式）和Patch Attention（捕获patch间关系）
    """
    def __init__(self, seq_len: int, num_features: int, d_model: int = 64,
                 patch_size: int = 8, tcn_channels: int = 64, tcn_layers: int = 3,
                 nhead: int = 4, dropout: float = 0.1):
        super().__init__()
        
        # TCN分支：捕获局部高频模式
        self.tcn = TCNBlock(num_features, tcn_channels, kernel_size=3, 
                           num_layers=tcn_layers, dropout=dropout)
        self.tcn_proj = nn.Linear(tcn_channels, d_model)
        
        # Patch分支：捕获patch级别的关系
        self.patch_embed = PatchEmbedding(seq_len, patch_size, d_model, num_features)
        self.patch_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.patch_norm = nn.LayerNorm(d_model)
        self.patch_ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout)
        )
        self.patch_norm2 = nn.LayerNorm(d_model)
        
        # 融合层
        self.fusion = nn.Linear(d_model * 2, d_model)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [batch, seq_len, num_features]
        Returns:
            [batch, d_model] 短期特征表示
        """
        # TCN分支
        tcn_in = x.permute(0, 2, 1)  # [batch, num_features, seq_len]
        tcn_out = self.tcn(tcn_in)  # [batch, tcn_channels, seq_len]
        tcn_feat = tcn_out.mean(dim=2)  # [batch, tcn_channels] 全局平均池化
        tcn_feat = self.tcn_proj(tcn_feat)  # [batch, d_model]
        
        # Patch分支
        patch_out = self.patch_embed(x)  # [batch, num_patches, d_model]
        attn_out, _ = self.patch_attn(patch_out, patch_out, patch_out)
        patch_out = self.patch_norm(patch_out + attn_out)
        ffn_out = self.patch_ffn(patch_out)
        patch_out = self.patch_norm2(patch_out + ffn_out)
        patch_feat = patch_out.mean(dim=1)  # [batch, d_model] 全局平均池化
        
        # 融合TCN和Patch特征
        combined = torch.cat([tcn_feat, patch_feat], dim=-1)  # [batch, d_model * 2]
        short_term_feat = self.fusion(combined)  # [batch, d_model]
        
        return short_term_feat


# ==================== 模块三：长期趋势提取 (iTransformer风格) ====================
class DownSampler(nn.Module):
    """时间序列下采样器"""
    def __init__(self, factor: int = 4, method: str = 'avg'):
        super().__init__()
        self.factor = factor
        self.method = method
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [batch, seq_len, num_features]
        Returns:
            [batch, seq_len // factor, num_features]
        """
        batch_size, seq_len, num_features = x.shape
        new_len = seq_len // self.factor
        x = x[:, :new_len * self.factor, :]  # 裁剪
        
        if self.method == 'avg':
            x = x.reshape(batch_size, new_len, self.factor, num_features)
            x = x.mean(dim=2)
        elif self.method == 'last':
            x = x[:, self.factor-1::self.factor, :]
        return x


class InvertedTransformerEncoder(nn.Module):
    """
    iTransformer风格的编码器
    将每个变量序列视为一个token，注意力在变量之间作用
    """
    def __init__(self, seq_len: int, num_features: int, d_model: int = 64,
                 nhead: int = 4, num_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        
        # 每个变量序列投影到d_model维度
        self.var_embed = nn.Linear(seq_len, d_model)
        
        # 变量位置编码
        self.var_pos_embed = nn.Parameter(torch.zeros(1, num_features, d_model))
        nn.init.trunc_normal_(self.var_pos_embed, std=0.02)
        
        # Transformer编码器层
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 4,
            dropout=dropout, activation='gelu', batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        self.norm = nn.LayerNorm(d_model)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [batch, seq_len, num_features] 下采样后的序列
        Returns:
            [batch, num_features, d_model] 每个变量的长期特征
        """
        # 转置：每个变量的时间序列作为一个token
        x = x.permute(0, 2, 1)  # [batch, num_features, seq_len]
        
        # 投影 + 位置编码
        x = self.var_embed(x) + self.var_pos_embed  # [batch, num_features, d_model]
        
        # Transformer编码
        x = self.transformer(x)
        x = self.norm(x)
        
        return x


class LongTermModule(nn.Module):
    """
    长期趋势提取模块
    使用下采样 + iTransformer架构捕获长期依赖和跨变量关系
    """
    def __init__(self, seq_len: int, num_features: int, d_model: int = 64,
                 downsample_factor: int = 4, nhead: int = 4, num_layers: int = 2,
                 dropout: float = 0.1):
        super().__init__()
        
        self.downsampler = DownSampler(factor=downsample_factor, method='avg')
        self.downsampled_len = seq_len // downsample_factor
        
        self.inverted_transformer = InvertedTransformerEncoder(
            seq_len=self.downsampled_len, num_features=num_features,
            d_model=d_model, nhead=nhead, num_layers=num_layers, dropout=dropout
        )
        
        # 将变量维度特征聚合为全局长期特征
        self.aggregator = nn.Sequential(
            nn.Linear(num_features * d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model)
        )
        
    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: [batch, seq_len, num_features]
        Returns:
            long_term_feat: [batch, d_model] 长期全局特征
            var_features: [batch, num_features, d_model] 每个变量的特征（用于可解释性）
        """
        # 下采样
        x_down = self.downsampler(x)  # [batch, downsampled_len, num_features]
        
        # iTransformer编码
        var_features = self.inverted_transformer(x_down)  # [batch, num_features, d_model]
        
        # 聚合为全局特征
        batch_size = x.shape[0]
        flat_features = var_features.reshape(batch_size, -1)  # [batch, num_features * d_model]
        long_term_feat = self.aggregator(flat_features)  # [batch, d_model]
        
        return long_term_feat, var_features


# ==================== 模块四：特征融合与自适应选择 ====================
class GatedFusion(nn.Module):
    """门控融合单元，自适应平衡短期和长期特征"""
    def __init__(self, d_model: int):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.Sigmoid()
        )
        
    def forward(self, short_feat: torch.Tensor, long_feat: torch.Tensor) -> torch.Tensor:
        """
        Args:
            short_feat: [batch, d_model]
            long_feat: [batch, d_model]
        Returns:
            [batch, d_model] 融合后的特征
        """
        combined = torch.cat([short_feat, long_feat], dim=-1)
        gate = self.gate(combined)  # [batch, d_model]，每个维度的门控系数
        fused = gate * short_feat + (1 - gate) * long_feat
        return fused


class VariableSelectionNetwork(nn.Module):
    """
    变量选择网络
    学习每个输入特征的重要性权重
    """
    def __init__(self, num_features: int, d_model: int, dropout: float = 0.1):
        super().__init__()
        self.num_features = num_features
        
        # 特征重要性网络
        self.importance_net = nn.Sequential(
            nn.Linear(num_features, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, num_features),
            nn.Softmax(dim=-1)
        )
        
        # 存储最近的重要性权重（用于可解释性）
        self.last_importance = None
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [batch, seq_len, num_features]
        Returns:
            [batch, seq_len, num_features] 加权后的特征
        """
        # 计算每个特征的全局重要性
        x_mean = x.mean(dim=1)  # [batch, num_features]
        importance = self.importance_net(x_mean)  # [batch, num_features]
        self.last_importance = importance.detach()
        
        # 应用特征权重
        x_weighted = x * importance.unsqueeze(1)  # [batch, seq_len, num_features]
        return x_weighted


class FeatureFusionModule(nn.Module):
    """
    特征融合与自适应选择模块
    整合短期、长期特征，并进行特征选择
    """
    def __init__(self, d_model: int, num_features: int, dropout: float = 0.1):
        super().__init__()
        
        # 门控融合
        self.gated_fusion = GatedFusion(d_model)
        
        # 特征增强
        self.feature_enhance = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model)
        )
        
    def forward(self, short_feat: torch.Tensor, long_feat: torch.Tensor) -> torch.Tensor:
        """
        Args:
            short_feat: [batch, d_model]
            long_feat: [batch, d_model]
        Returns:
            [batch, d_model] 融合增强后的特征
        """
        # 门控融合
        fused = self.gated_fusion(short_feat, long_feat)
        
        # 特征增强
        enhanced = self.feature_enhance(fused)
        
        # 残差连接
        output = fused + enhanced
        
        return output


# ==================== 模块五：预测输出 ====================
class PredictionHead(nn.Module):
    """预测输出层"""
    def __init__(self, d_model: int, output_dim: int, dropout: float = 0.1):
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, d_model // 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 4, output_dim)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [batch, d_model]
        Returns:
            [batch, output_dim]
        """
        return self.head(x)


# ==================== 主模型：多尺度金融时间序列预测 ====================
class PyTorchMultiScaleModel(nn.Module):
    """
    多尺度金融时间序列预测模型
    
    核心创新：
    1. RevIN处理非平稳性
    2. 短期TCN+Patch捕获高频模式
    3. 长期iTransformer捕获趋势和跨变量关系
    4. 门控融合自适应平衡多尺度特征
    5. 变量选择网络实现因子挖掘
    
    输入: [batch, time_window, num_features]
    输出: [batch, output_dim]
    """
    
    def __init__(
        self,
        input_dim: int,
        output_dim: int = 1,
        time_window: int = 64,
        d_model: int = 64,
        # 短期模块参数
        patch_size: int = 8,
        tcn_channels: int = 64,
        tcn_layers: int = 3,
        short_nhead: int = 4,
        # 长期模块参数
        downsample_factor: int = 4,
        long_nhead: int = 4,
        long_layers: int = 2,
        # 通用参数
        dropout: float = 0.1,
        use_revin: bool = True,
        use_variable_selection: bool = True,
    ):
        super().__init__()
        
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.time_window = time_window
        self.use_revin = use_revin
        self.use_variable_selection = use_variable_selection
        
        # 模块一：RevIN归一化
        if use_revin:
            self.revin = RevIN(num_features=input_dim)
        
        # 变量选择（可选）
        if use_variable_selection:
            self.var_selection = VariableSelectionNetwork(input_dim, d_model, dropout)
        
        # 模块二：短期模式提取
        self.short_term_module = ShortTermModule(
            seq_len=time_window, num_features=input_dim, d_model=d_model,
            patch_size=patch_size, tcn_channels=tcn_channels, tcn_layers=tcn_layers,
            nhead=short_nhead, dropout=dropout
        )
        
        # 模块三：长期趋势提取
        self.long_term_module = LongTermModule(
            seq_len=time_window, num_features=input_dim, d_model=d_model,
            downsample_factor=downsample_factor, nhead=long_nhead,
            num_layers=long_layers, dropout=dropout
        )
        
        # 模块四：特征融合
        self.fusion_module = FeatureFusionModule(d_model, input_dim, dropout)
        
        # 模块五：预测输出
        self.prediction_head = PredictionHead(d_model, output_dim, dropout)
        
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
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [batch, time_window, num_features]
        Returns:
            [batch, output_dim]
        """
        # RevIN归一化
        if self.use_revin:
            x = self.revin(x, mode='norm')
        
        # 变量选择
        if self.use_variable_selection:
            x = self.var_selection(x)
        
        # 短期特征提取
        short_feat = self.short_term_module(x)  # [batch, d_model]
        
        # 长期特征提取
        long_feat, var_features = self.long_term_module(x)  # [batch, d_model]
        
        # 特征融合
        fused_feat = self.fusion_module(short_feat, long_feat)  # [batch, d_model]
        
        # 预测输出
        output = self.prediction_head(fused_feat)  # [batch, output_dim]
        
        return output
    
    def get_variable_importance(self) -> Optional[torch.Tensor]:
        """获取变量重要性权重（用于可解释性）"""
        if self.use_variable_selection and hasattr(self.var_selection, 'last_importance'):
            return self.var_selection.last_importance
        return None


# ==================== 轻量级版本（适用于RTX 4070等GPU） ====================
class PyTorchMultiScaleLiteModel(nn.Module):
    """
    轻量级多尺度模型
    适用于显存有限的GPU（如RTX 4070 12GB）
    """
    
    def __init__(
        self,
        input_dim: int,
        output_dim: int = 1,
        time_window: int = 32,
        d_model: int = 32,
        dropout: float = 0.1,
    ):
        super().__init__()
        
        self.revin = RevIN(num_features=input_dim)
        
        # 简化的短期模块：只用TCN
        self.tcn = TCNBlock(input_dim, d_model, kernel_size=3, num_layers=2, dropout=dropout)
        
        # 简化的长期模块：简单的Transformer
        self.long_proj = nn.Linear(time_window // 4, d_model)
        self.long_attn = nn.MultiheadAttention(d_model, num_heads=2, dropout=dropout, batch_first=True)
        self.long_norm = nn.LayerNorm(d_model)
        
        # 融合与输出
        self.fusion = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, output_dim)
        )
        
        self.downsample_factor = 4
        self.time_window = time_window
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [batch, time_window, num_features]
        """
        x = self.revin(x, mode='norm')
        
        # 短期：TCN
        tcn_in = x.permute(0, 2, 1)
        tcn_out = self.tcn(tcn_in)
        short_feat = tcn_out.mean(dim=2)  # [batch, d_model]
        
        # 长期：下采样 + 注意力
        batch_size, seq_len, num_features = x.shape
        new_len = seq_len // self.downsample_factor
        x_down = x[:, :new_len * self.downsample_factor, :].reshape(
            batch_size, new_len, self.downsample_factor, num_features
        ).mean(dim=2)  # [batch, new_len, num_features]
        
        x_down = x_down.permute(0, 2, 1)  # [batch, num_features, new_len]
        x_down = self.long_proj(x_down)  # [batch, num_features, d_model]
        attn_out, _ = self.long_attn(x_down, x_down, x_down)
        long_feat = self.long_norm(x_down + attn_out).mean(dim=1)  # [batch, d_model]
        
        # 融合输出
        combined = torch.cat([short_feat, long_feat], dim=-1)
        output = self.fusion(combined)
        
        return output