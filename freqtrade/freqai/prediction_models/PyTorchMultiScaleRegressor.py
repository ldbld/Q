"""
多尺度金融时间序列预测模型 - FreqAI Regressor 实现

基于论文《新型多尺度金融时间序列预测算法设计》
继承 BasePyTorchRegressor，实现 FreqAI 完全兼容的训练和预测接口

核心改进：
1. 知识蒸馏防止灾难性遗忘
2. EWC (Elastic Weight Consolidation) 弹性权重固化
3. 混合精度训练提升GPU利用率
4. 学习率调度优化收敛

作者: FreqAI 算法构建专家
"""

import logging
import copy
from typing import Any, Optional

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
from freqtrade.freqai.torch.PyTorchMultiScaleModel import (
    PyTorchMultiScaleModel,
    PyTorchMultiScaleLiteModel,
)


logger = logging.getLogger(__name__)


# ==================== 连续学习损失函数 ====================
class ContinualLearningLoss(nn.Module):
    """
    连续学习损失函数
    结合基础损失、知识蒸馏损失和EWC正则化
    """
    def __init__(
        self,
        base_criterion: nn.Module,
        ewc_lambda: float = 0.4,
        distill_alpha: float = 0.3,
        distill_temperature: float = 2.0
    ):
        super().__init__()
        self.base_criterion = base_criterion
        self.ewc_lambda = ewc_lambda
        self.distill_alpha = distill_alpha
        self.distill_temperature = distill_temperature
        
        # EWC相关参数（在连续学习时设置）
        self.fisher_information: Optional[dict] = None
        self.optimal_params: Optional[dict] = None
        
        # 知识蒸馏相关（旧模型）
        self.old_model: Optional[nn.Module] = None
    
    def set_ewc_params(self, fisher: dict, params: dict):
        """设置EWC参数"""
        self.fisher_information = fisher
        self.optimal_params = params
    
    def set_old_model(self, model: nn.Module):
        """设置旧模型用于知识蒸馏"""
        self.old_model = copy.deepcopy(model)
        self.old_model.eval()
        for param in self.old_model.parameters():
            param.requires_grad = False
    
    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        model: nn.Module,
        input_data: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        计算总损失 = 基础损失 + 知识蒸馏损失 + EWC正则化
        """
        # 基础损失
        base_loss = self.base_criterion(pred, target)
        total_loss = base_loss
        
        # 知识蒸馏损失
        if self.old_model is not None and input_data is not None and self.distill_alpha > 0:
            with torch.no_grad():
                old_pred = self.old_model(input_data)
            
            # 使用温度软化的MSE损失
            distill_loss = F.mse_loss(
                pred / self.distill_temperature,
                old_pred / self.distill_temperature
            ) * (self.distill_temperature ** 2)
            
            total_loss = (1 - self.distill_alpha) * base_loss + self.distill_alpha * distill_loss
        
        # EWC正则化
        if self.fisher_information is not None and self.optimal_params is not None and self.ewc_lambda > 0:
            ewc_loss = 0.0
            for name, param in model.named_parameters():
                if name in self.fisher_information:
                    fisher = self.fisher_information[name]
                    optimal = self.optimal_params[name]
                    ewc_loss += (fisher * (param - optimal).pow(2)).sum()
            total_loss += self.ewc_lambda * ewc_loss
        
        return total_loss


class ContinualLearningTrainer(PyTorchTransformerTrainer):
    """
    支持连续学习的训练器
    增加知识蒸馏、EWC和学习率调度
    
    自适应智能早停参数（所有阈值都会根据初始loss动态调整）：
    - early_stop_patience: 基础patience，实际会根据收敛速度动态调整（默认8）
    - early_stop_min_delta_ratio: loss变化相对比例阈值（默认0.01=1%）
    - early_stop_min_epochs: 最少训练多少个epoch才开始检查早停（默认5）
    - convergence_cv_threshold: 收敛时CV(变异系数)阈值（默认0.01）
    
    动态调整逻辑：
    1. 初始化阶段（前min_epochs个epoch）：记录初始loss和下降速度
    2. 根据初始loss量级自动调整绝对阈值
    3. 根据前期下降速度调整patience
    4. 使用相对变化率而非绝对值进行判断
    """
    
    def __init__(self, *args, **kwargs):
        # 提取连续学习特定参数
        self.ewc_lambda = kwargs.pop("ewc_lambda", 0.4)
        self.distill_alpha = kwargs.pop("distill_alpha", 0.3)
        self.distill_temperature = kwargs.pop("distill_temperature", 2.0)
        self.compute_fisher = kwargs.pop("compute_fisher", True)
        
        # 移除梯度累积参数（如果存在）
        kwargs.pop("gradient_accumulation_steps", None)
        
        # 自适应智能早停参数
        self.early_stop_patience = kwargs.pop("early_stop_patience", 8)  # 基础patience
        self.early_stop_min_delta_ratio = kwargs.pop("early_stop_min_delta_ratio", 0.01)  # 1% 相对变化
        self.early_stop_min_epochs = kwargs.pop("early_stop_min_epochs", 5)  # 最少5个epoch
        self.convergence_cv_threshold = kwargs.pop("convergence_cv_threshold", 0.01)  # CV阈值
        
        # 【关键】是否禁用过拟合检测（让模型完整训练）
        self.disable_overfit_detection = kwargs.pop("disable_overfit_detection", False)
        
        # 兼容旧参数名
        if "early_stop_min_delta" in kwargs:
            kwargs.pop("early_stop_min_delta")  # 忽略旧参数，使用相对值
        if "convergence_threshold" in kwargs:
            kwargs.pop("convergence_threshold")  # 忽略旧参数，使用CV
        
        super().__init__(*args, **kwargs)
        
        # 存储EWC信息
        self.fisher_information: Optional[dict] = None
        self.optimal_params: Optional[dict] = None
        
        # 旧模型（用于知识蒸馏）
        self.old_model: Optional[nn.Module] = None
        
        # 动态早停状态
        self._initial_loss: Optional[float] = None
        self._early_improvement_rate: Optional[float] = None
        self._dynamic_patience: Optional[int] = None
        self._dynamic_min_delta: Optional[float] = None
        
        # 独立的test loss计数器（与原始trainer保持一致）
        self.test_batch_counter: int = 0
    
    def fit(self, data_dictionary: dict, splits: list[str]):
        """
        重写fit方法，支持连续学习
        
        关键改进：基于 validation/test loss 早停，防止过拟合
        """
        self.model.train()
        
        data_loaders_dictionary = self.create_data_loaders_dictionary(data_dictionary, splits)
        n_obs = len(data_dictionary["train_features"])
        n_epochs = self.n_epochs or self.calc_n_epochs(n_obs=n_obs)
        
        # 初始化学习率调度器
        if self.use_scheduler:
            total_steps = n_epochs * len(data_loaders_dictionary["train"])
            self._init_scheduler(total_steps, n_epochs)
        
        # 设置连续学习损失
        continual_criterion = ContinualLearningLoss(
            base_criterion=self.criterion,
            ewc_lambda=self.ewc_lambda,
            distill_alpha=self.distill_alpha,
            distill_temperature=self.distill_temperature
        )
        
        # 如果有旧模型，设置知识蒸馏
        if self.old_model is not None:
            continual_criterion.set_old_model(self.old_model)
            logger.info("启用知识蒸馏，alpha=%.2f, temperature=%.1f",
                       self.distill_alpha, self.distill_temperature)
        
        # 如果有EWC参数，设置
        if self.fisher_information is not None:
            continual_criterion.set_ewc_params(self.fisher_information, self.optimal_params)
            logger.info("启用EWC正则化，lambda=%.2f", self.ewc_lambda)
        
        batch_counter = 0
        
        # 【关键改进】分别追踪 train 和 test 的最佳状态
        best_train_loss = float('inf')
        best_test_loss = float('inf')
        best_model_state = None
        patience_counter = 0
        
        # 用于检测收敛的历史loss
        train_loss_history = []
        test_loss_history = []
        
        # 是否有测试集
        has_test = "test" in splits
        
        logger.info(f"开始训练: {n_epochs} epochs, batch_size={self.batch_size}, "
                   f"早停监控={'test_loss' if has_test else 'train_loss'}(patience={self.early_stop_patience}, "
                   f"min_delta_ratio={self.early_stop_min_delta_ratio}, min_epochs={self.early_stop_min_epochs})")
        
        for epoch in range(n_epochs):
            # === 训练阶段 ===
            self.model.train()
            epoch_loss = 0.0
            n_batches = 0
            
            for batch_data in data_loaders_dictionary["train"]:
                xb, yb = batch_data
                xb = xb.to(self.device)
                yb = yb.to(self.device)
                
                self.optimizer.zero_grad(set_to_none=True)
                
                # 混合精度训练
                if self.scaler is not None:
                    with torch.amp.autocast('cuda'):
                        yb_pred = self.model(xb)
                        # 确保形状匹配
                        if yb_pred.dim() != yb.dim():
                            if yb_pred.dim() == 2 and yb.dim() == 3:
                                yb = yb.squeeze(1)
                            elif yb_pred.dim() == 3 and yb.dim() == 2:
                                yb_pred = yb_pred.squeeze(1)
                        loss = continual_criterion(yb_pred, yb, self.model, xb)
                    
                    self.scaler.scale(loss).backward()
                    
                    if self.grad_clip > 0:
                        self.scaler.unscale_(self.optimizer)
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                    
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    yb_pred = self.model(xb)
                    # 确保形状匹配
                    if yb_pred.dim() != yb.dim():
                        if yb_pred.dim() == 2 and yb.dim() == 3:
                            yb = yb.squeeze(1)
                        elif yb_pred.dim() == 3 and yb.dim() == 2:
                            yb_pred = yb_pred.squeeze(1)
                    loss = continual_criterion(yb_pred, yb, self.model, xb)
                    loss.backward()
                    
                    if self.grad_clip > 0:
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                    
                    self.optimizer.step()
                
                # 学习率调度（每步）
                if self.scheduler is not None and self.scheduler_type == "onecycle":
                    self.scheduler.step()
                
                # 【关键修复】每个batch记录train_loss（与原始trainer一致）
                self.tb_logger.log_scalar("train_loss", loss.item(), batch_counter)
                
                batch_counter += 1
                epoch_loss += loss.item()
                n_batches += 1
            
            # 学习率调度（每轮）- 支持 cosine 和 cosine_warmup
            if self.scheduler is not None and self.scheduler_type in ("cosine", "cosine_warmup"):
                self.scheduler.step()
            
            # 计算epoch平均训练损失
            avg_train_loss = epoch_loss / max(n_batches, 1)
            train_loss_history.append(avg_train_loss)
            
            # 记录学习率和epoch平均训练损失
            current_lr = self.optimizer.param_groups[0]['lr']
            self.tb_logger.log_scalar("learning_rate", current_lr, epoch)
            # 【注意】epoch级别的train loss改名为epoch_avg_loss，避免与batch级别混淆
            self.tb_logger.log_scalar("epoch_avg_loss", avg_train_loss, epoch)
            
            # === 验证阶段 ===
            if has_test:
                test_loss = self._compute_avg_test_loss(data_loaders_dictionary, "test", epoch)
                test_loss_history.append(test_loss)
                
                # 用于早停判断的loss（使用EMA平滑减少噪声）
                if len(test_loss_history) >= 3:
                    # 使用最近3个epoch的平均作为平滑值
                    smoothed_test_loss = np.mean(test_loss_history[-3:])
                else:
                    smoothed_test_loss = test_loss
                
                self.tb_logger.log_scalar("test_loss_smoothed", smoothed_test_loss, epoch)
                
                # 【关键】监控 test_loss 进行早停
                monitor_loss = smoothed_test_loss
                
                # 保存最佳模型
                if test_loss < best_test_loss:
                    best_test_loss = test_loss
                    best_model_state = copy.deepcopy(self.model.state_dict())
                    patience_counter = 0
                    logger.info(f"Epoch {epoch}: 新的最佳test_loss={test_loss:.6f}")
                else:
                    patience_counter += 1
            else:
                # 没有测试集，基于训练loss
                monitor_loss = avg_train_loss
                if avg_train_loss < best_train_loss:
                    best_train_loss = avg_train_loss
                    best_model_state = copy.deepcopy(self.model.state_dict())
                    patience_counter = 0
                else:
                    patience_counter += 1
            
            # === 早停检查 ===
            if epoch >= self.early_stop_min_epochs:
                # 基于 patience 的早停
                if patience_counter >= self.early_stop_patience:
                    logger.info(f"早停触发: epoch {epoch}, 连续{patience_counter}个epoch无改善")
                    break
                
                # 过拟合检测：test_loss 上升而 train_loss 下降
                # 注意：可通过 disable_overfit_detection=True 禁用
                if not self.disable_overfit_detection:
                    if has_test and len(test_loss_history) >= 10 and len(train_loss_history) >= 10:
                        # 使用更长的窗口(10 epoch)和更宽松的阈值
                        recent_train_trend = train_loss_history[-1] - train_loss_history[-10]
                        recent_test_trend = test_loss_history[-1] - test_loss_history[-10]
                        
                        # 阈值提高: train下降>5%但test上升>5% → 过拟合
                        train_relative = recent_train_trend / (train_loss_history[-10] + 1e-10)
                        test_relative = recent_test_trend / (test_loss_history[-10] + 1e-10)
                        
                        if train_relative < -0.05 and test_relative > 0.05:
                            logger.info(f"过拟合检测触发: epoch {epoch}, train相对变化={train_relative:.2%}, test相对变化={test_relative:.2%}")
                            break
            
            # 日志输出
            if epoch == 0 or (epoch + 1) % 10 == 0:
                if has_test:
                    logger.info(f"Epoch {epoch}: train_loss={avg_train_loss:.6f}, test_loss={test_loss:.6f}, "
                               f"best_test={best_test_loss:.6f}, patience={patience_counter}")
                else:
                    logger.info(f"Epoch {epoch}: train_loss={avg_train_loss:.6f}, patience={patience_counter}")
        
        # === 恢复最佳模型 ===
        if best_model_state is not None:
            self.model.load_state_dict(best_model_state)
            logger.info(f"已恢复最佳模型 (best_test_loss={best_test_loss:.6f})")
        
        # 记录最终训练结果
        final_epoch = min(epoch + 1, n_epochs)
        logger.info(f"训练完成: 实际epoch={final_epoch}/{n_epochs}, "
                   f"最终train_loss={avg_train_loss:.6f}, 最佳test_loss={best_test_loss:.6f}")
        
        # 训练结束后计算Fisher信息（用于下次连续学习）
        if self.compute_fisher:
            self._compute_fisher_information(data_loaders_dictionary["train"])
    
    def _compute_dynamic_params(self, loss_history: list):
        """
        根据前几个epoch的训练情况计算动态早停参数
        """
        if len(loss_history) < self.early_stop_min_epochs:
            return
        
        initial_loss = loss_history[0]
        current_loss = loss_history[-1]
        
        # 计算改善率（每epoch平均改善百分比）
        total_improvement = (initial_loss - current_loss) / (initial_loss + 1e-10)
        improvement_per_epoch = total_improvement / len(loss_history)
        self._early_improvement_rate = improvement_per_epoch
        
        # 根据改善率动态调整patience
        # 改善快 -> patience短, 改善慢 -> patience长
        if improvement_per_epoch > 0.1:  # 每epoch超过10%改善，收敛很快
            self._dynamic_patience = max(3, self.early_stop_patience // 2)
        elif improvement_per_epoch > 0.05:  # 5-10%改善
            self._dynamic_patience = self.early_stop_patience
        elif improvement_per_epoch > 0.01:  # 1-5%改善
            self._dynamic_patience = int(self.early_stop_patience * 1.5)
        else:  # 改善缓慢
            self._dynamic_patience = self.early_stop_patience * 2
        
        # 根据当前loss量级计算动态min_delta
        # min_delta = 当前loss * 相对比例 * 衰减因子
        decay_factor = max(0.1, 1 - total_improvement)  # 已经改善很多，阈值更严格
        self._dynamic_min_delta = current_loss * self.early_stop_min_delta_ratio * decay_factor
        
        logger.info(f"动态早停参数: patience={self._dynamic_patience}, "
                   f"min_delta={self._dynamic_min_delta:.6f}, "
                   f"improvement_rate={improvement_per_epoch:.2%}/epoch")
    
    def _check_early_stop(
        self,
        epoch: int,
        current_loss: float,
        best_loss: float,
        loss_history: list,
        patience_counter: int
    ) -> tuple[bool, str]:
        """
        自适应智能早停检查
        
        返回: (是否停止, 停止原因)
        """
        # 1. 最少训练epoch数检查
        if epoch < self.early_stop_min_epochs:
            return False, ""
        
        # 获取动态参数（如果已计算）
        effective_patience = self._dynamic_patience if self._dynamic_patience else self.early_stop_patience
        
        # 2. 标准早停检查（连续无改善）
        if patience_counter >= effective_patience:
            return True, f"连续{patience_counter}个epoch无改善(patience={effective_patience})"
        
        # 3. 完全收敛检查（使用CV - 变异系数）
        if len(loss_history) >= 5:
            recent_losses = loss_history[-5:]
            loss_std = np.std(recent_losses)
            loss_mean = np.mean(recent_losses)
            
            # 计算变异系数（相对标准差）
            cv = loss_std / (loss_mean + 1e-10)
            
            if cv < self.convergence_cv_threshold:
                return True, f"完全收敛 (CV={cv:.4f} < {self.convergence_cv_threshold})"
        
        # 4. 相对变化率检查（最近epochs的相对变化）
        window_size = min(5, len(loss_history) // 2)
        if len(loss_history) >= window_size * 2:
            recent = loss_history[-window_size*2:]
            first_half_avg = np.mean(recent[:window_size])
            second_half_avg = np.mean(recent[window_size:])
            
            # 计算相对变化率
            relative_change = abs(second_half_avg - first_half_avg) / (first_half_avg + 1e-10)
            
            # 使用动态或默认阈值
            threshold = self.early_stop_min_delta_ratio * 0.5  # 半周期变化小于0.5%
            if relative_change < threshold:
                return True, f"loss变化率过低 (相对变化={relative_change:.4f} < {threshold:.4f})"
        
        # 5. 趋势检查（使用更短的窗口）
        trend_window = min(10, len(loss_history))
        if len(loss_history) >= trend_window and trend_window >= 5:
            recent = loss_history[-trend_window:]
            # 计算线性回归斜率
            x = np.arange(trend_window)
            slope, _ = np.polyfit(x, recent, 1)
            
            # 归一化斜率（相对于当前loss）
            normalized_slope = slope / (current_loss + 1e-10)
            
            # 如果归一化斜率接近0或为正（不再下降），触发早停
            slope_threshold = -self.early_stop_min_delta_ratio * 0.1  # 很小的负斜率
            if normalized_slope > slope_threshold:
                return True, f"loss不再下降 (归一化斜率={normalized_slope:.4f} > {slope_threshold:.4f})"
        
        return False, ""
    
    @torch.no_grad()
    def _compute_avg_test_loss(
        self,
        data_loader_dictionary: dict,
        split: str,
        epoch: int
    ) -> float:
        """
        计算整个测试集的平均loss，而不是逐batch记录
        这样可以得到更稳定的test loss曲线
        """
        self.model.eval()
        total_loss = 0.0
        total_samples = 0
        
        for batch_data in data_loader_dictionary[split]:
            xb, yb = batch_data
            xb = xb.to(self.device)
            yb = yb.to(self.device)

            yb_pred = self.model(xb)
            
            # 确保形状匹配
            if yb_pred.dim() != yb.dim():
                if yb_pred.dim() == 2 and yb.dim() == 3:
                    yb = yb.squeeze(1)
                elif yb_pred.dim() == 3 and yb.dim() == 2:
                    yb_pred = yb_pred.squeeze(1)
            
            loss = self.criterion(yb_pred, yb)
            
            # 累计loss和样本数
            batch_size = xb.size(0)
            total_loss += loss.item() * batch_size
            total_samples += batch_size
        
        # 计算平均loss
        avg_loss = total_loss / max(total_samples, 1)
        
        # 【关键修复】使用独立的test_batch_counter记录test_loss（与原始trainer一致）
        self.tb_logger.log_scalar(f"{split}_loss", avg_loss, self.test_batch_counter)
        self.test_batch_counter += 1
        
        self.model.train()
        return avg_loss

    def _compute_fisher_information(self, data_loader: DataLoader, num_samples: int = 200):
        """计算Fisher信息矩阵的对角近似"""
        logger.info("计算Fisher信息矩阵...")
        
        self.fisher_information = {}
        self.optimal_params = {}
        
        # 保存当前最优参数
        for name, param in self.model.named_parameters():
            self.optimal_params[name] = param.data.clone()
            self.fisher_information[name] = torch.zeros_like(param)
        
        self.model.eval()
        sample_count = 0
        
        for batch_data in data_loader:
            if sample_count >= num_samples:
                break
            
            xb, yb = batch_data
            xb = xb.to(self.device)
            yb = yb.to(self.device)
            
            self.model.zero_grad()
            output = self.model(xb)
            
            # 使用输出的方差作为pseudo-likelihood
            loss = output.pow(2).mean()
            loss.backward()
            
            for name, param in self.model.named_parameters():
                if param.grad is not None:
                    self.fisher_information[name] += param.grad.data.pow(2)
            
            sample_count += xb.size(0)
        
        # 归一化
        for name in self.fisher_information:
            self.fisher_information[name] /= max(sample_count, 1)
        
        self.model.train()
        logger.info("Fisher信息矩阵计算完成")
    
    def save(self, path):
        """保存时包含EWC信息"""
        save_dict = {
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "model_meta_data": self.model_meta_data,
            "pytrainer": self,
        }
        
        if self.scheduler is not None:
            save_dict["scheduler_state_dict"] = self.scheduler.state_dict()
        
        if self.scaler is not None:
            save_dict["scaler_state_dict"] = self.scaler.state_dict()
        
        # 保存EWC信息
        if self.fisher_information is not None:
            save_dict["fisher_information"] = self.fisher_information
            save_dict["optimal_params"] = self.optimal_params
        
        torch.save(save_dict, path)
    
    def load_from_checkpoint(self, checkpoint: dict):
        """加载时恢复EWC信息"""
        super().load_from_checkpoint(checkpoint)
        
        # 加载EWC信息
        if "fisher_information" in checkpoint:
            self.fisher_information = checkpoint["fisher_information"]
            self.optimal_params = checkpoint["optimal_params"]
            logger.info("已加载EWC参数")
        
        # 保存旧模型用于知识蒸馏
        self.old_model = copy.deepcopy(self.model)
        self.old_model.eval()
        for param in self.old_model.parameters():
            param.requires_grad = False
        logger.info("已保存旧模型用于知识蒸馏")
        
        return self


class PyTorchMultiScaleRegressor(BasePyTorchRegressor):
    """
    多尺度金融时间序列预测回归模型
    
    这是一个FreqAI兼容的预测模型，实现了以下论文中的算法：
    《新型多尺度金融时间序列预测算法设计》
    
    核心架构：
    1. RevIN预处理：处理金融时间序列的非平稳性
    2. 短期模块（TCN + Patch Attention）：捕获高频局部模式
    3. 长期模块（iTransformer风格）：捕获跨变量长期趋势
    4. 门控融合：自适应平衡多尺度特征
    5. 变量选择网络：实现因子挖掘和可解释性
    
    配置示例 (config.json):
    {
        "freqai": {
            "enabled": true,
            "conv_width": 64,  // 时间窗口大小，必须能被 patch_size 和 downsample_factor 整除
            "feature_parameters": {
                "include_timeframes": ["5m", "15m", "1h"],
                "include_corr_pairlist": ["BTC/USDT:USDT", "ETH/USDT:USDT"],
                "label_period_candles": 12,
                "include_shifted_candles": 0,  // 窗口模型不需要移位特征
                "indicator_periods_candles": [10, 20, 50]
            },
            "model_training_parameters": {
                "learning_rate": 1e-4,
                "trainer_kwargs": {
                    "n_epochs": 100,
                    "batch_size": 64
                },
                "model_kwargs": {
                    "d_model": 64,
                    "patch_size": 8,
                    "tcn_channels": 64,
                    "tcn_layers": 3,
                    "short_nhead": 4,
                    "downsample_factor": 4,
                    "long_nhead": 4,
                    "long_layers": 2,
                    "dropout": 0.1,
                    "use_revin": true,
                    "use_variable_selection": true,
                    "use_lite_model": false  // 设为true使用轻量版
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
        self.learning_rate: float = config.get("learning_rate", 1e-4)
        self.model_kwargs: dict[str, Any] = config.get("model_kwargs", {})
        self.trainer_kwargs: dict[str, Any] = config.get("trainer_kwargs", {})
        
        # 设置默认参数
        self._set_default_kwargs()

    def _set_default_kwargs(self):
        """设置模型默认参数"""
        defaults = {
            "d_model": 64,
            "patch_size": 8,
            "tcn_channels": 64,
            "tcn_layers": 3,
            "short_nhead": 4,
            "downsample_factor": 4,
            "long_nhead": 4,
            "long_layers": 2,
            "dropout": 0.1,
            "use_revin": True,
            "use_variable_selection": True,
            "use_lite_model": False,
        }
        for key, value in defaults.items():
            if key not in self.model_kwargs:
                self.model_kwargs[key] = value

    def fit(self, data_dictionary: dict, dk: FreqaiDataKitchen, **kwargs) -> Any:
        """
        训练多尺度预测模型
        
        :param data_dictionary: 包含训练/测试数据的字典
        :param dk: FreqAI DataKitchen 对象
        :return: 训练后的 ContinualLearningTrainer 对象
        """
        n_features = data_dictionary["train_features"].shape[-1]
        n_labels = data_dictionary["train_labels"].shape[-1]
        
        logger.info(f"开始训练多尺度模型: {n_features} 特征, {n_labels} 标签, 窗口大小 {self.window_size}")
        
        # 检查窗口大小是否满足要求
        patch_size = self.model_kwargs.get("patch_size", 8)
        downsample_factor = self.model_kwargs.get("downsample_factor", 4)
        
        if self.window_size % patch_size != 0:
            logger.warning(f"窗口大小 {self.window_size} 不能被 patch_size {patch_size} 整除，可能影响性能")
        if self.window_size % downsample_factor != 0:
            logger.warning(f"窗口大小 {self.window_size} 不能被 downsample_factor {downsample_factor} 整除，可能影响性能")
        
        # 选择模型架构 - 使用 get 而不是 pop 避免修改原字典
        use_lite = self.model_kwargs.get("use_lite_model", False)
        
        # 创建模型参数的副本，排除不需要传递给模型的参数
        # 连续学习参数只用于训练器，不传递给模型
        excluded_params = {
            "use_lite_model", "ewc_lambda", "distill_alpha", "distill_temperature"
        }
        model_params = {k: v for k, v in self.model_kwargs.items() if k not in excluded_params}
        
        if use_lite:
            logger.info("使用轻量级模型架构 (MultiScaleLite)")
            model = PyTorchMultiScaleLiteModel(
                input_dim=n_features,
                output_dim=n_labels,
                time_window=self.window_size,
                d_model=model_params.get("d_model", 32),
                dropout=model_params.get("dropout", 0.1),
            )
        else:
            logger.info("使用完整模型架构 (MultiScale)")
            model = PyTorchMultiScaleModel(
                input_dim=n_features,
                output_dim=n_labels,
                time_window=self.window_size,
                **model_params,
            )
        
        model.to(self.device)
        
        # 打印模型参数量和显存使用
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        logger.info(f"模型参数量: {total_params:,} (可训练: {trainable_params:,})")
        
        if torch.cuda.is_available():
            allocated = torch.cuda.memory_allocated() / 1024**3
            reserved = torch.cuda.memory_reserved() / 1024**3
            logger.info(f"GPU显存: 已分配 {allocated:.2f}GB, 已保留 {reserved:.2f}GB")
        
        # 配置优化器 - 使用分组学习率
        optimizer = self._create_optimizer(model)
        
        # 使用 Huber Loss 作为损失函数，对异常值更鲁棒
        criterion = torch.nn.SmoothL1Loss()  # 比HuberLoss更平滑
        
        # 检查是否存在已训练的模型（用于连续学习）
        init_trainer = self.get_init_model(dk.pair)
        
        # 创建 trainer_kwargs 副本，排除 device 参数
        trainer_params = {k: v for k, v in self.trainer_kwargs.items() if k != "device"}
        
        # 添加连续学习参数
        continual_params = {
            "ewc_lambda": self.model_kwargs.get("ewc_lambda", 0.4),
            "distill_alpha": self.model_kwargs.get("distill_alpha", 0.3),
            "distill_temperature": self.model_kwargs.get("distill_temperature", 2.0),
            "compute_fisher": True,
        }
        
        trainer = ContinualLearningTrainer(
            model=model,
            optimizer=optimizer,
            criterion=criterion,
            device=self.device,
            data_convertor=self.data_convertor,
            window_size=self.window_size,
            tb_logger=self.tb_logger,
            **trainer_params,
            **continual_params,
        )
        
        # 如果有之前的模型，加载用于连续学习
        if init_trainer is not None:
            logger.info("检测到已有模型，启用连续学习模式")
            # 尝试从旧trainer获取EWC信息
            if hasattr(init_trainer, 'fisher_information') and init_trainer.fisher_information is not None:
                trainer.fisher_information = init_trainer.fisher_information
                trainer.optimal_params = init_trainer.optimal_params
                logger.info("已加载EWC参数")
            
            # 保存旧模型用于知识蒸馏
            if hasattr(init_trainer, 'model'):
                trainer.old_model = copy.deepcopy(init_trainer.model)
                trainer.old_model.eval()
                for param in trainer.old_model.parameters():
                    param.requires_grad = False
                logger.info("已设置旧模型用于知识蒸馏")
        
        # 执行训练
        trainer.fit(data_dictionary, self.splits)
        
        # 记录训练后显存使用
        if torch.cuda.is_available():
            allocated = torch.cuda.memory_allocated() / 1024**3
            reserved = torch.cuda.memory_reserved() / 1024**3
            logger.info(f"训练后GPU显存: 已分配 {allocated:.2f}GB, 已保留 {reserved:.2f}GB")
        
        return trainer
    
    def _create_optimizer(self, model: nn.Module) -> torch.optim.Optimizer:
        """创建优化器，使用分组学习率"""
        # 不同模块使用不同学习率
        param_groups = []
        
        # 短期模块：较高学习率（快速适应）
        short_term_params = []
        # 长期模块：较低学习率（保持稳定）
        long_term_params = []
        # 其他参数
        other_params = []
        
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if 'short_term' in name or 'tcn' in name:
                short_term_params.append(param)
            elif 'long_term' in name or 'inverted_transformer' in name:
                long_term_params.append(param)
            else:
                other_params.append(param)
        
        base_lr = self.learning_rate
        
        if short_term_params:
            param_groups.append({
                'params': short_term_params,
                'lr': base_lr * 1.5,  # 短期模块1.5倍学习率
                'name': 'short_term'
            })
        
        if long_term_params:
            param_groups.append({
                'params': long_term_params,
                'lr': base_lr * 0.7,  # 长期模块0.7倍学习率
                'name': 'long_term'
            })
        
        if other_params:
            param_groups.append({
                'params': other_params,
                'lr': base_lr,
                'name': 'other'
            })
        
        # 如果没有分组成功，使用所有参数
        if not param_groups:
            param_groups = [{'params': model.parameters(), 'lr': base_lr}]
        
        optimizer = torch.optim.AdamW(
            param_groups,
            lr=base_lr,
            weight_decay=self.trainer_kwargs.get("weight_decay", 1e-4),
            betas=(0.9, 0.999),
            eps=1e-8
        )
        
        return optimizer

    def predict(
        self, unfiltered_df: pd.DataFrame, dk: FreqaiDataKitchen, **kwargs
    ) -> tuple[pd.DataFrame, npt.NDArray[np.int_]]:
        """
        使用训练好的模型进行预测
        
        :param unfiltered_df: 当前回测/实盘周期的完整数据
        :return:
            pred_df: 包含预测值的DataFrame
            do_predict: 指示哪些预测是有效的（1）或无效的（0）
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
        
        # 【诊断】记录输入数据形状
        logger.info(f"【预测诊断】输入数据形状: {x.shape}, window_size: {self.window_size}")
        
        # 添加batch维度
        x = x.unsqueeze(0)
        
        # 检查模型是否可用
        if self.model is None or self.model.model is None:
            logger.warning("模型未训练或训练失败，返回零预测")
            n_labels = len(dk.label_list)
            zeros_pred = np.zeros((x.shape[1], n_labels))
            pred_df = pd.DataFrame(zeros_pred, columns=dk.label_list)
            dk.do_predict = outliers
            dk.DI_values = np.zeros(outliers.shape[0])
            return (pred_df, dk.do_predict)
        
        # 设置模型为评估模式
        self.model.model.eval()
        
        # 滑动窗口预测
        yb = torch.empty(0).to(self.device)
        
        with torch.no_grad():
            if x.shape[1] > self.window_size:
                ws = self.window_size
                # 修正：范围应该是 x.shape[1] - ws + 1 才能得到正确数量的预测
                n_predictions = x.shape[1] - ws + 1
                logger.info(f"【预测诊断】滑动窗口预测: 输入长度={x.shape[1]}, 窗口={ws}, 预测数量={n_predictions}")
                
                for i in range(n_predictions):
                    xb = x[:, i : i + ws, :].to(self.device)
                    y = self.model.model(xb)
                    # 确保输出维度正确
                    if y.dim() == 2:
                        y = y.unsqueeze(1)
                    yb = torch.cat((yb, y), dim=1)
            else:
                yb = self.model.model(x)
                if yb.dim() == 2:
                    yb = yb.unsqueeze(1)
                logger.info(f"【预测诊断】单次预测: 输入长度={x.shape[1]}")

        # 【诊断】记录原始预测值统计
        raw_preds = yb.cpu().squeeze(0).detach().numpy()
        logger.info(f"【预测诊断】原始预测值 (inverse_transform前):")
        logger.info(f"  - 形状: {raw_preds.shape}")
        if len(raw_preds) > 0:
            for col_idx, col_name in enumerate(dk.label_list):
                col_data = raw_preds[:, col_idx] if raw_preds.ndim > 1 else raw_preds
                logger.info(f"  - {col_name}: 范围=[{col_data.min():.6f}, {col_data.max():.6f}], 均值={col_data.mean():.6f}, 标准差={col_data.std():.6f}")

        yb = yb.cpu().squeeze(0)
        pred_df = pd.DataFrame(yb.detach().numpy(), columns=dk.label_list)
        
        # 【诊断】记录 inverse_transform 前后的变化
        pred_before = pred_df.copy()
        pred_df, _, _ = dk.label_pipeline.inverse_transform(pred_df)
        
        logger.info(f"【预测诊断】inverse_transform 后的预测值:")
        for col in dk.label_list:
            before_vals = pred_before[col] if col in pred_before.columns else []
            after_vals = pred_df[col] if col in pred_df.columns else []
            if len(after_vals) > 0:
                logger.info(f"  - {col}: 范围=[{after_vals.min():.6f}, {after_vals.max():.6f}], 均值={after_vals.mean():.6f}")
                if len(before_vals) > 0:
                    # 计算缩放比例
                    scale_factor = after_vals.std() / (before_vals.std() + 1e-10)
                    logger.info(f"    缩放比例约为: {scale_factor:.4f}")

        if self.ft_params.get("DI_threshold", 0) > 0:
            dk.DI_values = dk.feature_pipeline["di"].di_values
        else:
            dk.DI_values = np.zeros(outliers.shape[0])
        dk.do_predict = outliers

        # 填充前面窗口大小的预测值为0
        n_original = x.shape[1]
        n_pred = len(pred_df)
        n_padding = n_original - n_pred
        
        logger.info(f"【预测诊断】填充: 原始长度={n_original}, 预测数量={n_pred}, 填充数量={n_padding}")
        
        if n_padding > 0:
            zeros_df = pd.DataFrame(
                np.zeros((n_padding, len(pred_df.columns))),
                columns=pred_df.columns
            )
            pred_df = pd.concat([zeros_df, pred_df], axis=0, ignore_index=True)
        
        logger.info(f"【预测诊断】最终预测DataFrame形状: {pred_df.shape}, do_predict形状: {dk.do_predict.shape}")
        
        return (pred_df, dk.do_predict)


class PyTorchMultiScaleLiteRegressor(BasePyTorchRegressor):
    """
    轻量级多尺度预测模型
    
    适用于：
    - 显存有限的GPU（如RTX 4070 12GB）
    - 需要更快训练/推理速度的场景
    - 特征数量较少的情况
    
    配置示例:
    {
        "freqai": {
            "conv_width": 32,
            "model_training_parameters": {
                "learning_rate": 1e-4,
                "trainer_kwargs": {
                    "n_epochs": 50,
                    "batch_size": 128
                },
                "model_kwargs": {
                    "d_model": 32,
                    "dropout": 0.1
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
        self.learning_rate: float = config.get("learning_rate", 1e-4)
        self.model_kwargs: dict[str, Any] = config.get("model_kwargs", {})
        self.trainer_kwargs: dict[str, Any] = config.get("trainer_kwargs", {})

    def fit(self, data_dictionary: dict, dk: FreqaiDataKitchen, **kwargs) -> Any:
        """训练轻量级多尺度模型"""
        n_features = data_dictionary["train_features"].shape[-1]
        n_labels = data_dictionary["train_labels"].shape[-1]
        
        logger.info(f"训练轻量级多尺度模型: {n_features} 特征, 窗口 {self.window_size}")
        
        model = PyTorchMultiScaleLiteModel(
            input_dim=n_features,
            output_dim=n_labels,
            time_window=self.window_size,
            d_model=self.model_kwargs.get("d_model", 32),
            dropout=self.model_kwargs.get("dropout", 0.1),
        )
        model.to(self.device)
        
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=self.learning_rate,
            weight_decay=1e-4
        )
        criterion = torch.nn.HuberLoss(delta=1.0)
        
        trainer = self.get_init_model(dk.pair)
        if trainer is None:
            # 创建 trainer_kwargs 副本，排除 device 参数
            trainer_params = {k: v for k, v in self.trainer_kwargs.items() if k != "device"}
            
            trainer = PyTorchTransformerTrainer(
                model=model,
                optimizer=optimizer,
                criterion=criterion,
                device=self.device,
                data_convertor=self.data_convertor,
                window_size=self.window_size,
                tb_logger=self.tb_logger,
                **trainer_params,
            )
        
        trainer.fit(data_dictionary, self.splits)
        return trainer

    def predict(
        self, unfiltered_df: pd.DataFrame, dk: FreqaiDataKitchen, **kwargs
    ) -> tuple[pd.DataFrame, npt.NDArray[np.int_]]:
        """预测"""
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
        x = x.unsqueeze(0)
        
        # 检查模型是否可用
        if self.model is None or self.model.model is None:
            logger.warning("模型未训练或训练失败，返回零预测")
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
                for i in range(0, x.shape[1] - ws):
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

        if x.shape[1] > 1:
            zeros_df = pd.DataFrame(
                np.zeros((x.shape[1] - len(pred_df), len(pred_df.columns))),
                columns=pred_df.columns
            )
            pred_df = pd.concat([zeros_df, pred_df], axis=0, ignore_index=True)
        
        return (pred_df, dk.do_predict)