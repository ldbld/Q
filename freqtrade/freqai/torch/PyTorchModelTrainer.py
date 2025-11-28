import logging
import math
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from torch import nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts, OneCycleLR, LambdaLR
from torch.utils.data import DataLoader, TensorDataset

from freqtrade.freqai.torch.PyTorchDataConvertor import PyTorchDataConvertor
from freqtrade.freqai.torch.PyTorchTrainerInterface import PyTorchTrainerInterface

from .datasets import WindowDataset


logger = logging.getLogger(__name__)


class CosineAnnealingWarmupScheduler(LambdaLR):
    """
    带warmup的余弦退火调度器
    warmup阶段: lr从0线性增加到base_lr
    退火阶段: lr按余弦曲线从base_lr下降到eta_min
    """
    def __init__(
        self,
        optimizer: Optimizer,
        warmup_epochs: int,
        total_epochs: int,
        eta_min: float = 1e-7,
        last_epoch: int = -1
    ):
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.eta_min = eta_min
        
        # 保存初始学习率
        self.base_lrs = [group['lr'] for group in optimizer.param_groups]
        
        def lr_lambda(epoch):
            if epoch < warmup_epochs:
                # warmup阶段：线性增加
                return (epoch + 1) / warmup_epochs
            else:
                # 余弦退火阶段
                progress = (epoch - warmup_epochs) / max(total_epochs - warmup_epochs, 1)
                cosine_decay = 0.5 * (1 + math.cos(math.pi * progress))
                # 返回相对于base_lr的比例
                return max(eta_min / self.base_lrs[0], cosine_decay)
        
        super().__init__(optimizer, lr_lambda, last_epoch)


class PyTorchModelTrainer(PyTorchTrainerInterface):
    def __init__(
        self,
        model: nn.Module,
        optimizer: Optimizer,
        criterion: nn.Module,
        device: str,
        data_convertor: PyTorchDataConvertor,
        model_meta_data: dict[str, Any] | None = None,
        window_size: int = 1,
        tb_logger: Any = None,
        **kwargs,
    ):
        """
        :param model: The PyTorch model to be trained.
        :param optimizer: The optimizer to use for training.
        :param criterion: The loss function to use for training.
        :param device: The device to use for training (e.g. 'cpu', 'cuda').
        :param init_model: A dictionary containing the initial model/optimizer
            state_dict and model_meta_data saved by self.save() method.
        :param model_meta_data: Additional metadata about the model (optional).
        :param data_convertor: converter from pd.DataFrame to torch.tensor.
        :param n_steps: used to calculate n_epochs. The number of training iterations to run.
            iteration here refers to the number of times optimizer.step() is called.
            ignored if n_epochs is set.
        :param n_epochs: The maximum number batches to use for evaluation.
        :param batch_size: The size of the batches to use during training.
        """
        if model_meta_data is None:
            model_meta_data = {}
        self.model = model
        self.optimizer = optimizer
        self.criterion = criterion
        self.model_meta_data = model_meta_data
        self.device = device
        self.n_epochs: int | None = kwargs.get("n_epochs", 10)
        self.n_steps: int | None = kwargs.get("n_steps", None)
        if self.n_steps is None and not self.n_epochs:
            raise Exception("Either `n_steps` or `n_epochs` should be set.")

        self.batch_size: int = kwargs.get("batch_size", 64)
        self.data_convertor = data_convertor
        self.window_size: int = window_size
        self.tb_logger = tb_logger
        self.test_batch_counter = 0
        
        # 新增：连续学习和性能优化参数
        self.use_amp: bool = kwargs.get("use_amp", True)  # 混合精度训练
        self.grad_clip: float = kwargs.get("grad_clip", 1.0)  # 梯度裁剪
        self.use_scheduler: bool = kwargs.get("use_scheduler", True)  # 学习率调度
        self.scheduler_type: str = kwargs.get("scheduler_type", "cosine")  # cosine/onecycle
        self.warmup_epochs: int = kwargs.get("warmup_epochs", 5)  # 预热轮数
        
        # 混合精度训练scaler - 使用新API
        if self.use_amp and device == "cuda":
            self.scaler = torch.amp.GradScaler('cuda')
        else:
            self.scaler = None
        
        # 学习率调度器（在fit时初始化）
        self.scheduler = None

    def fit(self, data_dictionary: dict[str, pd.DataFrame], splits: list[str]):
        """
        :param data_dictionary: the dictionary constructed by DataHandler to hold
        all the training and test data/labels.
        :param splits: splits to use in training, splits must contain "train",
        optional "test" could be added by setting freqai.data_split_parameters.test_size > 0
        in the config file.

         - Calculates the predicted output for the batch using the PyTorch model.
         - Calculates the loss between the predicted and actual output using a loss function.
         - Computes the gradients of the loss with respect to the model's parameters using
           backpropagation.
         - Updates the model's parameters using an optimizer.
        """
        self.model.train()

        data_loaders_dictionary = self.create_data_loaders_dictionary(data_dictionary, splits)
        n_obs = len(data_dictionary["train_features"])
        n_epochs = self.n_epochs or self.calc_n_epochs(n_obs=n_obs)
        
        # 初始化学习率调度器
        if self.use_scheduler:
            total_steps = n_epochs * len(data_loaders_dictionary["train"])
            self._init_scheduler(total_steps, n_epochs)
        
        batch_counter = 0
        for epoch in range(n_epochs):
            epoch_loss = 0.0
            n_batches = 0
            
            for _, batch_data in enumerate(data_loaders_dictionary["train"]):
                xb, yb = batch_data
                xb = xb.to(self.device)
                yb = yb.to(self.device)
                
                self.optimizer.zero_grad(set_to_none=True)
                
                # 混合精度训练
                if self.scaler is not None:
                    with torch.amp.autocast('cuda'):
                        yb_pred = self.model(xb)
                        loss = self.criterion(yb_pred, yb)
                    
                    self.scaler.scale(loss).backward()
                    
                    # 梯度裁剪
                    if self.grad_clip > 0:
                        self.scaler.unscale_(self.optimizer)
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                    
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    yb_pred = self.model(xb)
                    loss = self.criterion(yb_pred, yb)
                    loss.backward()
                    
                    # 梯度裁剪
                    if self.grad_clip > 0:
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                    
                    self.optimizer.step()
                
                # 学习率调度（每步更新）
                if self.scheduler is not None and self.scheduler_type == "onecycle":
                    self.scheduler.step()
                
                self.tb_logger.log_scalar("train_loss", loss.item(), batch_counter)
                epoch_loss += loss.item()
                n_batches += 1
                batch_counter += 1
            
            # 学习率调度（每轮更新）- 支持 cosine 和 cosine_warmup
            if self.scheduler is not None and self.scheduler_type in ("cosine", "cosine_warmup"):
                self.scheduler.step()
            
            # 记录当前学习率
            current_lr = self.optimizer.param_groups[0]['lr']
            self.tb_logger.log_scalar("learning_rate", current_lr, epoch)
            
            # 记录epoch平均loss
            avg_epoch_loss = epoch_loss / max(n_batches, 1)
            self.tb_logger.log_scalar("epoch_avg_loss", avg_epoch_loss, epoch)

            # evaluation
            if "test" in splits:
                self.estimate_loss(data_loaders_dictionary, "test")
    
    def _init_scheduler(self, total_steps: int, n_epochs: int):
        """初始化学习率调度器"""
        if self.scheduler_type == "cosine":
            # 余弦退火带热重启
            self.scheduler = CosineAnnealingWarmRestarts(
                self.optimizer,
                T_0=max(n_epochs // 3, 10),  # 重启周期
                T_mult=2,  # 周期倍增因子
                eta_min=1e-7  # 最小学习率
            )
        elif self.scheduler_type == "cosine_warmup":
            # 带warmup的余弦退火
            self.scheduler = CosineAnnealingWarmupScheduler(
                self.optimizer,
                warmup_epochs=self.warmup_epochs,
                total_epochs=n_epochs,
                eta_min=1e-7
            )
        elif self.scheduler_type == "onecycle":
            # OneCycle策略：先升后降
            self.scheduler = OneCycleLR(
                self.optimizer,
                max_lr=self.optimizer.param_groups[0]['lr'] * 10,  # 峰值是初始的10倍
                total_steps=total_steps,
                pct_start=0.1,  # 10%的步数用于预热
                anneal_strategy='cos',
                div_factor=10,  # 初始lr = max_lr / div_factor
                final_div_factor=100  # 最终lr = max_lr / final_div_factor
            )

    @torch.no_grad()
    def estimate_loss(
        self,
        data_loader_dictionary: dict[str, DataLoader],
        split: str,
    ) -> float:
        """
        计算整个数据集的平均loss，而不是逐batch记录
        这样可以得到更稳定的test loss曲线
        """
        self.model.eval()
        total_loss = 0.0
        total_samples = 0
        
        for _, batch_data in enumerate(data_loader_dictionary[split]):
            xb, yb = batch_data
            xb = xb.to(self.device)
            yb = yb.to(self.device)

            yb_pred = self.model(xb)
            loss = self.criterion(yb_pred, yb)
            
            # 累计loss和样本数
            batch_size = xb.size(0)
            total_loss += loss.item() * batch_size
            total_samples += batch_size
        
        # 计算平均loss
        avg_loss = total_loss / max(total_samples, 1)
        
        # 记录整个数据集的平均loss（每个epoch记录一次）
        self.tb_logger.log_scalar(f"{split}_loss", avg_loss, self.test_batch_counter)
        self.test_batch_counter += 1

        self.model.train()
        return avg_loss

    def create_data_loaders_dictionary(
        self, data_dictionary: dict[str, pd.DataFrame], splits: list[str]
    ) -> dict[str, DataLoader]:
        """
        Converts the input data to PyTorch tensors using a data loader.
        """
        data_loader_dictionary = {}
        for split in splits:
            x = self.data_convertor.convert_x(data_dictionary[f"{split}_features"], self.device)
            y = self.data_convertor.convert_y(data_dictionary[f"{split}_labels"], self.device)
            dataset = TensorDataset(x, y)
            data_loader = DataLoader(
                dataset,
                batch_size=self.batch_size,
                shuffle=True,
                drop_last=True,
                num_workers=0,
            )
            data_loader_dictionary[split] = data_loader

        return data_loader_dictionary

    def calc_n_epochs(self, n_obs: int) -> int:
        """
        Calculates the number of epochs required to reach the maximum number
        of iterations specified in the model training parameters.

        the motivation here is that `n_steps` is easier to optimize and keep stable,
        across different n_obs - the number of data points.
        """
        if not isinstance(self.n_steps, int):
            raise ValueError("Either `n_steps` or `n_epochs` should be set.")
        n_batches = n_obs // self.batch_size
        n_epochs = max(self.n_steps // n_batches, 1)
        if n_epochs <= 10:
            logger.warning(
                f"Setting low n_epochs: {n_epochs}. "
                f"Please consider increasing `n_steps` hyper-parameter."
            )

        return n_epochs

    def save(self, path: Path):
        """
        - Saving any nn.Module state_dict
        - Saving model_meta_data, this dict should contain any additional data that the
          user needs to store. e.g. class_names for classification models.
        """
        save_dict = {
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "model_meta_data": self.model_meta_data,
            "pytrainer": self,
        }
        
        # 保存scheduler状态（如果存在）
        if self.scheduler is not None:
            save_dict["scheduler_state_dict"] = self.scheduler.state_dict()
        
        # 保存scaler状态（如果存在）
        if self.scaler is not None:
            save_dict["scaler_state_dict"] = self.scaler.state_dict()
        
        torch.save(save_dict, path)

    def load(self, path: Path):
        checkpoint = torch.load(path)
        return self.load_from_checkpoint(checkpoint)

    def load_from_checkpoint(self, checkpoint: dict):
        """
        when using continual_learning, DataDrawer will load the dictionary
        (containing state dicts and model_meta_data) by calling torch.load(path).
        you can access this dict from any class that inherits IFreqaiModel by calling
        get_init_model method.
        """
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.model_meta_data = checkpoint["model_meta_data"]
        
        # 加载scheduler状态（如果存在）
        if "scheduler_state_dict" in checkpoint and self.scheduler is not None:
            try:
                self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
            except Exception as e:
                logger.warning(f"无法加载scheduler状态: {e}")
        
        # 加载scaler状态（如果存在）
        if "scaler_state_dict" in checkpoint and self.scaler is not None:
            try:
                self.scaler.load_state_dict(checkpoint["scaler_state_dict"])
            except Exception as e:
                logger.warning(f"无法加载scaler状态: {e}")
        
        return self


class PyTorchTransformerTrainer(PyTorchModelTrainer):
    """
    Creating a trainer for the Transformer model.
    """

    def create_data_loaders_dictionary(
        self, data_dictionary: dict[str, pd.DataFrame], splits: list[str]
    ) -> dict[str, DataLoader]:
        """
        Converts the input data to PyTorch tensors using a data loader.
        """
        data_loader_dictionary = {}
        for split in splits:
            x = self.data_convertor.convert_x(data_dictionary[f"{split}_features"], self.device)
            y = self.data_convertor.convert_y(data_dictionary[f"{split}_labels"], self.device)
            dataset = WindowDataset(x, y, self.window_size)
            data_loader = DataLoader(
                dataset,
                batch_size=self.batch_size,
                shuffle=False,
                drop_last=True,
                num_workers=0,
            )
            data_loader_dictionary[split] = data_loader

        return data_loader_dictionary
