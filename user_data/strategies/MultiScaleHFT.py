# -*- coding: utf-8 -*-
"""
Multi-Scale High-Frequency Trading Strategy
针对短线中高频交易优化的多尺度预测策略

目标：1个月20%+回报率
时间框架：5m
交易频率：每天10-20笔

Author: FreqAI Algorithm Expert
"""

import logging
import numpy as np
import pandas as pd
from pandas import DataFrame
import talib.abstract as ta
from freqtrade.strategy import IStrategy
from freqtrade.persistence import Trade
from datetime import datetime, timedelta

logger = logging.getLogger(__name__)


class MultiScaleHFT(IStrategy):
    """
    Multi-Scale High-Frequency Trading Strategy
    
    核心改进：
    1. 5m时间框架 - 更高交易频率
    2. 更低的入场阈值 - 更多交易机会
    3. 动态止盈止损 - 适应波动率
    4. 微观结构特征 - 捕捉短期机会
    5. 置信度加权 - 根据预测强度调整仓位
    """
    
    INTERFACE_VERSION = 3
    timeframe = "5m"  # 改为5分钟高频
    can_short = True
    startup_candle_count = 200  # 减少启动K线数量
    
    # ROI设置 - 更激进止盈（依靠信号出场）
    # 回测显示ROI只触发了3次，设置可以更低
    minimal_roi = {
        "0": 0.05,      # 5%止盈（更低以便更快锁定利润）
        "30": 0.035,    # 30分钟后3.5%止盈
        "60": 0.025,    # 60分钟后2.5%止盈
        "120": 0.015,   # 120分钟后1.5%止盈
        "180": 0.01     # 180分钟后1%止盈
    }
    
    stoploss = -0.08   # 8%止损（平衡：不太紧也不太松）
    
    # 完全禁用追踪止损 - 追踪止损是主要亏损来源！
    # 回测显示trailing_stop_loss造成了-742 USDT损失（1546次，19.5%胜率）
    # 而signal_exit表现良好（+60 USDT，72.9%胜率）
    trailing_stop = False
    trailing_stop_positive = 0.0
    trailing_stop_positive_offset = 0.0
    trailing_only_offset_is_reached = False
    
    # 关键改进：禁用custom_stoploss
    # 原因：custom_stoploss在Freqtrade中有"止损只紧不松"机制
    # 即使返回宽止损，之前收紧的止损不会恢复，导致追踪效果
    # 回测显示：trailing_stop_loss造成-136 USDT亏损
    use_custom_stoploss = False
    use_custom_exit = True
    
    # 仓位管理
    position_adjustment_enable = False
    max_entry_position_adjustment = 0
    
    freqai_prediction_column = "&-s_close"
    
    # ==================== 高频特征工程 ====================
    
    def feature_engineering_expand_all(self, dataframe: DataFrame, period: int,
                                       metadata: dict, **kwargs) -> DataFrame:
        """
        多周期扩展特征 - 针对高频交易优化
        """
        # ===== 1. 动量指标 =====
        dataframe[f"%-rsi-{period}"] = ta.RSI(dataframe, timeperiod=period)
        dataframe[f"%-mfi-{period}"] = ta.MFI(dataframe, timeperiod=period)
        dataframe[f"%-roc-{period}"] = ta.ROC(dataframe, timeperiod=period)
        dataframe[f"%-willr-{period}"] = ta.WILLR(dataframe, timeperiod=period)
        dataframe[f"%-cci-{period}"] = ta.CCI(dataframe, timeperiod=period)
        
        # Stochastic - 高频必备
        stoch = ta.STOCH(dataframe, fastk_period=period, slowk_period=3, slowd_period=3)
        dataframe[f"%-stoch_k-{period}"] = stoch["slowk"]
        dataframe[f"%-stoch_d-{period}"] = stoch["slowd"]
        dataframe[f"%-stoch_cross-{period}"] = stoch["slowk"] - stoch["slowd"]
        
        # ===== 2. 趋势指标 =====
        dataframe[f"%-adx-{period}"] = ta.ADX(dataframe, timeperiod=period)
        
        # EMA偏离
        ema = ta.EMA(dataframe, timeperiod=period)
        dataframe[f"%-ema_dist-{period}"] = (dataframe["close"] - ema) / ema * 100
        
        # ===== 3. 波动率指标 =====
        dataframe[f"%-atr-{period}"] = ta.ATR(dataframe, timeperiod=period)
        dataframe[f"%-atr_pct-{period}"] = dataframe[f"%-atr-{period}"] / dataframe["close"] * 100
        
        # Bollinger Bands
        bollinger = ta.BBANDS(dataframe, timeperiod=period, nbdevup=2.0, nbdevdn=2.0)
        dataframe[f"%-bb_pctb-{period}"] = (dataframe["close"] - bollinger["lowerband"]) / \
                                           (bollinger["upperband"] - bollinger["lowerband"] + 1e-10)
        dataframe[f"%-bb_width-{period}"] = (bollinger["upperband"] - bollinger["lowerband"]) / \
                                            bollinger["middleband"] * 100
        
        # Keltner Channel
        kc_mid = ta.EMA(dataframe, timeperiod=period)
        kc_atr = ta.ATR(dataframe, timeperiod=period)
        dataframe[f"%-kc_pctb-{period}"] = (dataframe["close"] - (kc_mid - 2*kc_atr)) / \
                                           (4*kc_atr + 1e-10)
        
        # ===== 4. 成交量指标 =====
        dataframe[f"%-volume_change-{period}"] = dataframe["volume"].pct_change(period)
        vol_sma = dataframe["volume"].rolling(period).mean()
        dataframe[f"%-volume_rel-{period}"] = dataframe["volume"] / (vol_sma + 1e-10)
        
        # Volume Price Trend
        dataframe[f"%-vpt-{period}"] = ((dataframe["close"] - dataframe["close"].shift(1)) / 
                                        dataframe["close"].shift(1) * dataframe["volume"]).rolling(period).sum()
        
        # ===== 5. 价格模式 =====
        dataframe[f"%-return-{period}"] = dataframe["close"].pct_change(period) * 100
        
        # 价格动量
        highest = dataframe["high"].rolling(period).max()
        lowest = dataframe["low"].rolling(period).min()
        dataframe[f"%-price_position-{period}"] = (dataframe["close"] - lowest) / (highest - lowest + 1e-10)
        
        # 价格加速度
        returns = dataframe["close"].pct_change()
        dataframe[f"%-momentum_acc-{period}"] = returns.diff(period)
        
        return dataframe
    
    def feature_engineering_expand_basic(self, dataframe: DataFrame, 
                                         metadata: dict, **kwargs) -> DataFrame:
        """
        基础特征 - 高频交易微观结构
        """
        # ===== 短期均线 =====
        dataframe["%-ema_5"] = ta.EMA(dataframe, timeperiod=5)
        dataframe["%-ema_8"] = ta.EMA(dataframe, timeperiod=8)
        dataframe["%-ema_13"] = ta.EMA(dataframe, timeperiod=13)
        dataframe["%-ema_21"] = ta.EMA(dataframe, timeperiod=21)
        dataframe["%-ema_34"] = ta.EMA(dataframe, timeperiod=34)
        dataframe["%-ema_55"] = ta.EMA(dataframe, timeperiod=55)
        
        # 均线交叉信号
        dataframe["%-ema_cross_5_13"] = (dataframe["%-ema_5"] - dataframe["%-ema_13"]) / dataframe["%-ema_13"] * 100
        dataframe["%-ema_cross_8_21"] = (dataframe["%-ema_8"] - dataframe["%-ema_21"]) / dataframe["%-ema_21"] * 100
        dataframe["%-ema_cross_13_34"] = (dataframe["%-ema_13"] - dataframe["%-ema_34"]) / dataframe["%-ema_34"] * 100
        
        # 趋势强度
        dataframe["%-trend_strength"] = (
            (dataframe["%-ema_5"] > dataframe["%-ema_8"]).astype(float) +
            (dataframe["%-ema_8"] > dataframe["%-ema_13"]).astype(float) +
            (dataframe["%-ema_13"] > dataframe["%-ema_21"]).astype(float) +
            (dataframe["%-ema_21"] > dataframe["%-ema_34"]).astype(float) +
            (dataframe["%-ema_34"] > dataframe["%-ema_55"]).astype(float)
        ) / 5.0
        
        # ===== 成交量分析 =====
        dataframe["%-volume_sma_5"] = dataframe["volume"].rolling(5).mean()
        dataframe["%-volume_sma_20"] = dataframe["volume"].rolling(20).mean()
        dataframe["%-volume_ratio_5"] = dataframe["volume"] / (dataframe["%-volume_sma_5"] + 1e-10)
        dataframe["%-volume_trend"] = dataframe["%-volume_sma_5"] / (dataframe["%-volume_sma_20"] + 1e-10)
        
        # ===== K线形态 =====
        # 实体大小
        dataframe["%-body_size"] = abs(dataframe["close"] - dataframe["open"]) / dataframe["open"] * 100
        
        # 影线比例
        body_high = dataframe[["close", "open"]].max(axis=1)
        body_low = dataframe[["close", "open"]].min(axis=1)
        dataframe["%-upper_shadow"] = (dataframe["high"] - body_high) / (dataframe["high"] - dataframe["low"] + 1e-10)
        dataframe["%-lower_shadow"] = (body_low - dataframe["low"]) / (dataframe["high"] - dataframe["low"] + 1e-10)
        
        # K线方向
        dataframe["%-candle_dir"] = (dataframe["close"] > dataframe["open"]).astype(float)
        
        # 连续K线方向
        dataframe["%-consecutive_up"] = dataframe["%-candle_dir"].rolling(3).sum()
        dataframe["%-consecutive_down"] = 3 - dataframe["%-consecutive_up"]
        
        # ===== 微观结构特征 =====
        # 价格变化速度
        dataframe["%-price_velocity"] = dataframe["close"].diff(1) / dataframe["close"].shift(1) * 100
        dataframe["%-price_velocity_5"] = dataframe["close"].diff(5) / dataframe["close"].shift(5) * 100
        
        # 价格加速度
        dataframe["%-price_acceleration"] = dataframe["%-price_velocity"].diff(1)
        
        # 高低点突破
        dataframe["%-high_break"] = (dataframe["high"] > dataframe["high"].shift(1).rolling(5).max()).astype(float)
        dataframe["%-low_break"] = (dataframe["low"] < dataframe["low"].shift(1).rolling(5).min()).astype(float)
        
        # ===== 时间特征 =====
        if "date" in dataframe.columns:
            dataframe["%-hour"] = dataframe["date"].dt.hour / 24.0
            dataframe["%-minute_of_hour"] = dataframe["date"].dt.minute / 60.0
            dataframe["%-day_of_week"] = dataframe["date"].dt.dayofweek / 7.0
            
            # 交易时段（UTC时间）
            hour = dataframe["date"].dt.hour
            # 亚洲时段 0-8 UTC
            dataframe["%-asia_session"] = ((hour >= 0) & (hour < 8)).astype(float)
            # 欧洲时段 8-16 UTC
            dataframe["%-europe_session"] = ((hour >= 8) & (hour < 16)).astype(float)
            # 美洲时段 16-24 UTC
            dataframe["%-america_session"] = ((hour >= 16) | (hour < 0)).astype(float)
        
        return dataframe
    
    def feature_engineering_standard(self, dataframe: DataFrame, 
                                     metadata: dict, **kwargs) -> DataFrame:
        """
        标准特征处理
        """
        dataframe = self.feature_engineering_expand_basic(dataframe, metadata, **kwargs)
        
        # ===== 收益率序列 =====
        dataframe["%-log_return"] = np.log(dataframe["close"] / dataframe["close"].shift(1))
        dataframe["%-log_return_5"] = np.log(dataframe["close"] / dataframe["close"].shift(5))
        
        # ===== 日内波动 =====
        dataframe["%-intraday_range"] = (dataframe["high"] - dataframe["low"]) / dataframe["open"] * 100
        
        # ===== VWAP偏离 =====
        typical_price = (dataframe["high"] + dataframe["low"] + dataframe["close"]) / 3
        vwap = (typical_price * dataframe["volume"]).rolling(20).sum() / (dataframe["volume"].rolling(20).sum() + 1e-10)
        dataframe["%-vwap_dist"] = (dataframe["close"] - vwap) / vwap * 100
        
        # ===== 支撑阻力 =====
        dataframe["%-pivot"] = (dataframe["high"].shift(1) + dataframe["low"].shift(1) + dataframe["close"].shift(1)) / 3
        dataframe["%-r1"] = 2 * dataframe["%-pivot"] - dataframe["low"].shift(1)
        dataframe["%-s1"] = 2 * dataframe["%-pivot"] - dataframe["high"].shift(1)
        dataframe["%-dist_to_r1"] = (dataframe["%-r1"] - dataframe["close"]) / dataframe["close"] * 100
        dataframe["%-dist_to_s1"] = (dataframe["close"] - dataframe["%-s1"]) / dataframe["close"] * 100
        
        return dataframe
    
    def set_freqai_targets(self, dataframe: DataFrame,
                          metadata: dict, **kwargs) -> DataFrame:
        """
        设置预测目标 - 波动率归一化版本
        
        关键改进：
        1. 使用波动率归一化的收益率作为标签
        2. 将收益率除以ATR来归一化，使不同波动率时期的信号可比
        3. 保留原始收益率用于对比
        """
        # 预测周期：12根5分钟K线 = 1小时
        label_period = self.freqai_info.get("feature_parameters", {}).get(
            "label_period_candles", 12
        )
        
        # 计算ATR用于归一化
        atr = ta.ATR(dataframe, timeperiod=label_period)
        atr_pct = atr / dataframe["close"] * 100  # ATR百分比
        
        # 手续费设置
        trading_fee_pct = 0.1  # 双边0.2%，单边0.1%
        
        # 目标1：未来N根K线的收益率（百分比）
        future_close = dataframe["close"].shift(-label_period)
        raw_return = (future_close - dataframe["close"]) / dataframe["close"] * 100
        
        # 扣除手续费的净收益
        net_return = np.where(
            raw_return > trading_fee_pct,
            raw_return - trading_fee_pct,
            np.where(
                raw_return < -trading_fee_pct,
                raw_return + trading_fee_pct,
                raw_return * 0.5 - np.sign(raw_return + 1e-10) * trading_fee_pct * 0.5
            )
        )
        
        # 主标签：波动率归一化的收益率（让模型学习的是相对于波动率的收益）
        # 这样在低波动时期，小收益也会有较大的归一化值
        volatility_normalized_return = net_return / (atr_pct + 0.01)  # 加0.01避免除零
        # 缩放到合理范围 [-5, 5]
        volatility_normalized_return = np.clip(volatility_normalized_return, -5, 5)
        
        dataframe["&-s_close"] = volatility_normalized_return
        
        # 辅助标签：原始净收益（用于对比和验证）
        dataframe["&-s_raw_return"] = net_return
        
        # 目标2：波动率归一化的最大涨幅
        future_high = dataframe["high"].rolling(label_period).max().shift(-label_period)
        raw_max_up = (future_high - dataframe["close"]) / dataframe["close"] * 100
        norm_max_up = np.maximum(0, raw_max_up - trading_fee_pct) / (atr_pct + 0.01)
        dataframe["&-s_max_up"] = np.clip(norm_max_up, 0, 5)
        
        # 目标3：波动率归一化的最大跌幅
        future_low = dataframe["low"].rolling(label_period).min().shift(-label_period)
        raw_max_down = (dataframe["close"] - future_low) / dataframe["close"] * 100
        norm_max_down = np.maximum(0, raw_max_down - trading_fee_pct) / (atr_pct + 0.01)
        dataframe["&-s_max_down"] = np.clip(norm_max_down, 0, 5)
        
        return dataframe
    
    # ==================== 策略逻辑 ====================
    
    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """计算指标并启动FreqAI"""
        # 启动FreqAI
        dataframe = self.freqai.start(dataframe, metadata, self)
        
        # 获取预测列
        pred_col = "&-s_close"
        if pred_col in dataframe.columns:
            # 短期均值和标准差用于Z-Score
            pred_mean = dataframe[pred_col].rolling(50, min_periods=10).mean()
            pred_std = dataframe[pred_col].rolling(50, min_periods=10).std()
            dataframe["pred_zscore"] = (dataframe[pred_col] - pred_mean) / (pred_std + 1e-10)
            
            # 预测强度（绝对值）
            dataframe["pred_strength"] = dataframe[pred_col].abs()
            
            # 预测方向确认
            dataframe["pred_direction"] = np.sign(dataframe[pred_col])
            
            # 短期趋势
            dataframe["trend_ema_fast"] = ta.EMA(dataframe["close"], timeperiod=8)
            dataframe["trend_ema_slow"] = ta.EMA(dataframe["close"], timeperiod=21)
            dataframe["trend_direction"] = (dataframe["trend_ema_fast"] > dataframe["trend_ema_slow"]).astype(int)
            
            # ATR用于动态止损
            dataframe["atr"] = ta.ATR(dataframe, timeperiod=14)
            dataframe["atr_pct"] = dataframe["atr"] / dataframe["close"]
            
            # RSI用于过滤
            dataframe["rsi"] = ta.RSI(dataframe, timeperiod=14)
            
            # 成交量确认
            dataframe["volume_sma"] = dataframe["volume"].rolling(20).mean()
            dataframe["volume_ratio"] = dataframe["volume"] / (dataframe["volume_sma"] + 1e-10)
        else:
            dataframe["pred_zscore"] = 0
            dataframe["pred_strength"] = 0
            dataframe["pred_direction"] = 0
            dataframe["trend_direction"] = 0
            dataframe["atr_pct"] = 0.01
            dataframe["rsi"] = 50
            dataframe["volume_ratio"] = 1
        
        return dataframe
    
    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """
        入场信号 - 波动率归一化版本
        
        核心改进：
        1. 预测值已经是波动率归一化的，范围约[-5, 5]
        2. 使用固定的归一化阈值（0.5 = 收益是ATR的0.5倍）
        3. 结合ATR过滤确保有足够波动空间
        """
        pred_col = "&-s_close"
        
        if pred_col not in dataframe.columns:
            logger.warning(f"预测列 {pred_col} 不存在")
            return dataframe
        
        # ===== 诊断信息 =====
        logger.info("=" * 60)
        logger.info(f"【诊断】{metadata.get('pair', 'Unknown')} 波动率归一化预测分析")
        logger.info("=" * 60)
        
        valid_mask = dataframe["do_predict"] == 1
        valid_preds = dataframe.loc[valid_mask, pred_col]
        
        if len(valid_preds) > 0:
            logger.info(f"有效预测统计 (波动率归一化后):")
            logger.info(f"  - 数量: {len(valid_preds)}")
            logger.info(f"  - 范围: [{valid_preds.min():.4f}, {valid_preds.max():.4f}]")
            logger.info(f"  - 均值: {valid_preds.mean():.4f}")
            logger.info(f"  - 标准差: {valid_preds.std():.4f}")
            
            # 分位数
            quantiles = valid_preds.quantile([0.05, 0.25, 0.5, 0.75, 0.95])
            logger.info(f"分位数: 5%={quantiles[0.05]:.3f}, 25%={quantiles[0.25]:.3f}, "
                       f"50%={quantiles[0.5]:.3f}, 75%={quantiles[0.75]:.3f}, 95%={quantiles[0.95]:.3f}")
        
        # ===== 自适应阈值计算 =====
        # 基础阈值：1.0 (平衡信号质量和交易频率)
        # 预测值范围是 [-5, 5]，1.0 意味着预测收益是 ATR 的 1 倍
        base_threshold = 1.0
        
        # 动态调整阈值：根据最近预测值分布
        if len(valid_preds) > 100:
            # 使用分位数来设置阈值
            q90 = valid_preds.quantile(0.90)
            q10 = valid_preds.quantile(0.10)
            
            # 选择较强信号的分位数作为参考
            upper_threshold = max(0.8, q90 * 0.65)  # 90分位的65%
            lower_threshold = min(-0.8, q10 * 0.65)  # 10分位的65%
            
            adjusted_threshold = max(0.8, min(1.5, (upper_threshold - lower_threshold) / 4))
        else:
            adjusted_threshold = base_threshold
        
        logger.info(f"入场阈值: 基础={base_threshold:.3f}, 调整后={adjusted_threshold:.3f}")
        
        # ===== ATR条件 =====
        # 确保有足够波动空间（ATR > 最低阈值）
        min_atr_pct = 0.002  # 最低0.2%的ATR
        atr_condition = dataframe["atr_pct"] > min_atr_pct
        
        # ===== RSI 过滤 - 避免极端超买超卖 =====
        rsi_long_ok = dataframe["rsi"] < 75  # 不在极端超买区做多
        rsi_short_ok = dataframe["rsi"] > 25  # 不在极端超卖区做空
        
        # ===== 成交量确认 =====
        volume_ok = dataframe["volume_ratio"] > 0.5  # 成交量不能太低
        
        # ===== 趋势确认 =====
        # 趋势一致性过滤：预测方向与EMA趋势一致时更可靠
        trend_up = dataframe["trend_ema_fast"] > dataframe["trend_ema_slow"]
        trend_down = dataframe["trend_ema_fast"] < dataframe["trend_ema_slow"]
        
        # ===== 入场条件 =====
        # Long: 归一化预测 > 阈值 且有足够波动 且不超买 且有成交量 且趋势向上
        long_conditions = (
            (dataframe["do_predict"] == 1) &
            (dataframe[pred_col] > adjusted_threshold) &
            atr_condition &
            rsi_long_ok &
            volume_ok &
            trend_up  # 趋势确认
        )
        dataframe.loc[long_conditions, ["enter_long", "enter_tag"]] = (1, "vol_norm_long")
        
        # Short: 归一化预测 < -阈值 且有足够波动 且不超卖 且有成交量 且趋势向下
        short_conditions = (
            (dataframe["do_predict"] == 1) &
            (dataframe[pred_col] < -adjusted_threshold) &
            atr_condition &
            rsi_short_ok &
            volume_ok &
            trend_down  # 趋势确认
        )
        dataframe.loc[short_conditions, ["enter_short", "enter_tag"]] = (1, "vol_norm_short")
        
        # 统计
        n_long = long_conditions.sum()
        n_short = short_conditions.sum()
        n_atr_blocked = ((dataframe["do_predict"] == 1) & ~atr_condition).sum()
        n_rsi_blocked = ((dataframe["do_predict"] == 1) & (~rsi_long_ok | ~rsi_short_ok)).sum()
        n_vol_blocked = ((dataframe["do_predict"] == 1) & ~volume_ok).sum()
        n_trend_blocked = ((dataframe["do_predict"] == 1) &
                          (dataframe[pred_col] > adjusted_threshold) & ~trend_up).sum() + \
                         ((dataframe["do_predict"] == 1) &
                          (dataframe[pred_col] < -adjusted_threshold) & ~trend_down).sum()
        
        logger.info(f"入场统计: Long={n_long}, Short={n_short}")
        logger.info(f"过滤统计: ATR={n_atr_blocked}, RSI={n_rsi_blocked}, Volume={n_vol_blocked}, Trend={n_trend_blocked}")
        logger.info("=" * 60)
        
        return dataframe
    
    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """
        出场信号 - 更积极的信号反转出场
        
        关键改进：
        1. 降低反转阈值，更快响应信号变化
        2. 添加基于原始预测值的出场条件
        """
        pred_col = "&-s_close"
        
        if pred_col not in dataframe.columns:
            return dataframe
        
        # 方法1: 基于Z-score的反转（相对于近期）
        # 方法2: 基于绝对预测值的反转
        
        # Long出场条件（更严格反转）：
        # - 更强反转信号：预测值必须显著看空
        # - 进一步提高阈值（第9轮显示signal_exit胜率仅41.7%）
        dataframe.loc[
            (dataframe["do_predict"] == 1) &
            (
                (dataframe[pred_col] < -1.2)  # 进一步提高反转阈值
            ),
            ["exit_long", "exit_tag"]
        ] = (1, "signal_exit")
        
        # Short出场条件（更严格反转）：
        # - 更强反转信号：预测值必须显著看多
        dataframe.loc[
            (dataframe["do_predict"] == 1) &
            (
                (dataframe[pred_col] > 1.2)   # 进一步提高反转阈值
            ),
            ["exit_short", "exit_tag"]
        ] = (1, "signal_exit")
        
        return dataframe
    
    def custom_exit(self, pair: str, trade: Trade, current_time: datetime,
                    current_rate: float, current_profit: float, **kwargs) -> str:
        """
        自定义出场逻辑 - 更积极的利润保护
        
        关键改进：
        1. 更积极地保护利润
        2. 信号反转时更快出场
        3. 不再使用追踪止损，而是用自定义逻辑管理
        """
        dataframe, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if dataframe.empty:
            return None
        
        last_candle = dataframe.iloc[-1]
        pred_col = "&-s_close"
        pred_value = float(last_candle.get(pred_col, 0))
        atr_pct = float(last_candle.get("atr_pct", 0.01))
        
        trade_duration = (current_time - trade.open_date_utc).total_seconds() / 60
        
        # ===== 1. 利润分级保护（替代追踪止损） =====
        if current_profit > 0.04:  # 4%以上利润
            # 高利润状态：只保留50%以上的利润
            if trade.is_short:
                if pred_value > 0.5:  # 信号明显反转
                    return "profit_protect_high"
            else:
                if pred_value < -0.5:
                    return "profit_protect_high"
        
        elif current_profit > 0.02:  # 2%-4%利润
            # 中等利润：信号显著减弱时出场
            if trade.is_short:
                if pred_value > 0.8:  # 信号反转
                    return "profit_protect_mid"
            else:
                if pred_value < -0.8:
                    return "profit_protect_mid"
        
        elif current_profit > 0.01:  # 1%-2%利润
            # 小利润：强反转信号时出场
            if trade.is_short:
                if pred_value > 1.2:  # 强反转
                    return "profit_protect_low"
            else:
                if pred_value < -1.2:
                    return "profit_protect_low"
        
        # ===== 2. 时间管理 =====
        # 超长持仓时只做微利保护，不强制止损（让固定stoploss处理）
        if trade_duration > 360:  # 6小时后
            if current_profit > 0.003:  # 微利出场
                return "time_exit_profit"
            # 不再强制止损，让固定stoploss(-8%)处理
        
        # 不再使用dynamic_stop
        # 回测显示dynamic_stop造成-310 USDT亏损（84次，0%胜率）
        # 依靠固定stoploss(-6%)作为最后防线
        
        return None
    
    def custom_stoploss(self, pair: str, trade: Trade, current_time: datetime,
                        current_rate: float, current_profit: float, **kwargs) -> float:
        """
        动态止损 - 宽松版本
        
        关键改进：
        1. 只在显著盈利（>3%）时才锁利
        2. 低利润时保持宽止损，让交易发展
        3. 避免过早触发止损
        
        问题分析（上次回测）：
        - trailing_stop_loss 触发1380次，40.1%胜率，-535 USDT
        - signal_exit 只有242次，50.8%胜率，-6 USDT
        - 说明动态止损太紧，过早平仓
        """
        trade_duration = (current_time - trade.open_date_utc).total_seconds() / 60
        
        # ===== 只在显著盈利时才锁利 =====
        # 之前的问题：1%利润就开始锁利，导致频繁触发止损
        
        if current_profit > 0.08:  # 8%以上利润 - 高利润锁定
            # 止损设在 +6% 位置（保护75%利润）
            return 0.06 - current_profit
        
        elif current_profit > 0.05:  # 5%-8%利润
            # 止损设在 +3.5% 位置（保护70%利润）
            return 0.035 - current_profit
        
        elif current_profit > 0.03:  # 3%-5%利润
            # 止损设在 +1.5% 位置（保护50%利润）
            return 0.015 - current_profit
        
        # ===== 低利润或亏损状态 - 使用宽止损 =====
        # 不要过早锁利，让信号有时间发展
        
        # 基础止损 = 策略设置的 -8%
        base_stop = self.stoploss
        
        # 只根据超长时间轻微收紧
        if trade_duration > 360:  # 6小时后
            return max(base_stop, -0.05)  # 最紧-5%
        elif trade_duration > 240:  # 4小时后
            return max(base_stop, -0.06)  # -6%
        else:
            # 前4小时保持止损
            return base_stop  # 保持 -8%
    
    def leverage(self, pair: str, current_time: datetime, current_rate: float,
                 proposed_leverage: float, max_leverage: float, entry_tag: str,
                 side: str, **kwargs) -> float:
        """
        杠杆控制 - 保守版本
        较低的杠杆配合宽止损，控制风险
        """
        dataframe, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if dataframe.empty:
            return min(2.0, max_leverage)
        
        last_candle = dataframe.iloc[-1]
        pred_col = "&-s_close"
        pred_strength = abs(float(last_candle.get(pred_col, 0)))
        
        # 根据预测强度调整杠杆 - 保守版本
        # 回测显示高杠杆配合宽止损导致更大亏损
        if pred_strength > 2.0:
            # 非常强信号 - 适中杠杆
            return min(3.0, max_leverage)
        elif pred_strength > 1.5:
            return min(2.5, max_leverage)
        elif pred_strength > 1.0:
            return min(2.0, max_leverage)
        else:
            return min(1.5, max_leverage)