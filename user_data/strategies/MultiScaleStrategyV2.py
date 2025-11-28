"""
MultiScale V2 策略 - 配合 PyTorchMultiScaleRegressorV2 使用

特征工程优化：
1. 更丰富的多时间框架特征
2. 市场微观结构特征
3. 波动率聚类特征
4. 跨资产相关性特征

作者: FreqAI 算法构建专家
版本: V2.0
"""

import logging
from functools import reduce
from typing import Optional

import numpy as np
import pandas as pd
import talib.abstract as ta
from pandas import DataFrame

from freqtrade.strategy import IStrategy, merge_informative_pair
from freqtrade.strategy.parameters import IntParameter, DecimalParameter

logger = logging.getLogger(__name__)


class MultiScaleStrategyV2(IStrategy):
    """
    MultiScale V2 策略
    
    核心改进：
    1. 更丰富的技术指标特征
    2. 市场微观结构特征（订单流、波动率）
    3. 跨资产相关性信号
    4. 自适应入场/出场条件
    """
    
    # 策略基本参数
    minimal_roi = {"0": 0.1}  # 最小ROI
    stoploss = -0.05  # 止损
    
    # 时间框架
    timeframe = '15m'
    
    # FreqAI配置
    process_only_new_candles = True
    use_exit_signal = True
    can_short = True  # 支持做空
    
    # 可优化参数
    entry_threshold_long = DecimalParameter(0.001, 0.02, default=0.005, space='buy')
    entry_threshold_short = DecimalParameter(-0.02, -0.001, default=-0.005, space='sell')
    exit_threshold_long = DecimalParameter(-0.01, 0.005, default=-0.001, space='sell')
    exit_threshold_short = DecimalParameter(-0.005, 0.01, default=0.001, space='buy')
    
    # 波动率过滤参数
    min_volatility = DecimalParameter(0.001, 0.05, default=0.005, space='buy')
    
    # FreqAI设置
    startup_candle_count: int = 200
    
    def feature_engineering_expand_all(
        self, dataframe: DataFrame, period: int, metadata: dict, **kwargs
    ) -> DataFrame:
        """
        扩展特征工程 - 在所有时间框架上应用
        """
        # ===== 基础价格特征 =====
        dataframe["%-close_pct"] = dataframe["close"].pct_change()
        dataframe["%-high_low_pct"] = (dataframe["high"] - dataframe["low"]) / dataframe["close"]
        dataframe["%-close_open_pct"] = (dataframe["close"] - dataframe["open"]) / dataframe["open"]
        
        # ===== 动量指标 =====
        dataframe["%-rsi"] = ta.RSI(dataframe, timeperiod=period) / 100.0
        dataframe["%-mfi"] = ta.MFI(dataframe, timeperiod=period) / 100.0
        dataframe["%-roc"] = ta.ROC(dataframe, timeperiod=period) / 100.0
        dataframe["%-momentum"] = ta.MOM(dataframe, timeperiod=period) / dataframe["close"]
        
        # Stochastic
        stoch = ta.STOCH(dataframe, fastk_period=period, slowk_period=3, slowd_period=3)
        dataframe["%-stoch_k"] = stoch["slowk"] / 100.0
        dataframe["%-stoch_d"] = stoch["slowd"] / 100.0
        
        # Williams %R
        dataframe["%-willr"] = ta.WILLR(dataframe, timeperiod=period) / 100.0
        
        # CCI (商品通道指数)
        dataframe["%-cci"] = ta.CCI(dataframe, timeperiod=period) / 200.0  # 归一化
        
        # ===== 趋势指标 =====
        dataframe["%-adx"] = ta.ADX(dataframe, timeperiod=period) / 100.0
        
        # MACD
        macd = ta.MACD(dataframe, fastperiod=period, slowperiod=period*2, signalperiod=period//2)
        dataframe["%-macd"] = macd["macd"] / dataframe["close"]
        dataframe["%-macd_signal"] = macd["macdsignal"] / dataframe["close"]
        dataframe["%-macd_hist"] = macd["macdhist"] / dataframe["close"]
        
        # 移动平均
        dataframe["%-sma"] = ta.SMA(dataframe, timeperiod=period) / dataframe["close"] - 1
        dataframe["%-ema"] = ta.EMA(dataframe, timeperiod=period) / dataframe["close"] - 1
        
        # TEMA (三重指数移动平均)
        dataframe["%-tema"] = ta.TEMA(dataframe, timeperiod=period) / dataframe["close"] - 1
        
        # ===== 波动率指标 =====
        dataframe["%-atr"] = ta.ATR(dataframe, timeperiod=period) / dataframe["close"]
        dataframe["%-natr"] = ta.NATR(dataframe, timeperiod=period) / 100.0  # 已归一化
        
        # 布林带
        bb = ta.BBANDS(dataframe, timeperiod=period, nbdevup=2, nbdevdn=2)
        dataframe["%-bb_upper"] = (bb["upperband"] - dataframe["close"]) / dataframe["close"]
        dataframe["%-bb_lower"] = (dataframe["close"] - bb["lowerband"]) / dataframe["close"]
        dataframe["%-bb_width"] = (bb["upperband"] - bb["lowerband"]) / dataframe["close"]
        dataframe["%-bb_pctb"] = (dataframe["close"] - bb["lowerband"]) / (bb["upperband"] - bb["lowerband"] + 1e-10)
        
        # ===== 成交量特征 =====
        dataframe["%-volume_pct"] = dataframe["volume"].pct_change()
        dataframe["%-volume_sma_ratio"] = dataframe["volume"] / (ta.SMA(dataframe["volume"], timeperiod=period) + 1)
        
        # OBV (能量潮)
        dataframe["%-obv_pct"] = ta.OBV(dataframe).pct_change()
        
        # AD (累积/派发)
        dataframe["%-ad_pct"] = ta.AD(dataframe).pct_change()
        
        # ===== 市场微观结构特征 =====
        # 价格冲击（上下影线）
        dataframe["%-upper_shadow"] = (dataframe["high"] - dataframe[["open", "close"]].max(axis=1)) / dataframe["close"]
        dataframe["%-lower_shadow"] = (dataframe[["open", "close"]].min(axis=1) - dataframe["low"]) / dataframe["close"]
        
        # 实体大小
        dataframe["%-body_size"] = abs(dataframe["close"] - dataframe["open"]) / dataframe["close"]
        
        # K线方向
        dataframe["%-candle_direction"] = (dataframe["close"] > dataframe["open"]).astype(float) - 0.5
        
        # ===== 波动率聚类特征 =====
        # 历史波动率 (滚动标准差)
        dataframe["%-hist_volatility"] = dataframe["%-close_pct"].rolling(window=period).std()
        
        # 波动率变化
        dataframe["%-volatility_change"] = dataframe["%-hist_volatility"].pct_change()
        
        # 高低价波动率
        dataframe["%-hl_volatility"] = (dataframe["high"] - dataframe["low"]).rolling(window=period).std() / dataframe["close"]
        
        # ===== 时间特征 =====
        dataframe["%-hour_sin"] = np.sin(2 * np.pi * dataframe["date"].dt.hour / 24)
        dataframe["%-hour_cos"] = np.cos(2 * np.pi * dataframe["date"].dt.hour / 24)
        dataframe["%-dayofweek_sin"] = np.sin(2 * np.pi * dataframe["date"].dt.dayofweek / 7)
        dataframe["%-dayofweek_cos"] = np.cos(2 * np.pi * dataframe["date"].dt.dayofweek / 7)
        
        # ===== 支撑阻力特征 =====
        # 价格相对于近期高低点
        dataframe["%-dist_from_high"] = (dataframe["high"].rolling(window=period).max() - dataframe["close"]) / dataframe["close"]
        dataframe["%-dist_from_low"] = (dataframe["close"] - dataframe["low"].rolling(window=period).min()) / dataframe["close"]
        
        # ===== 价格模式特征 =====
        # 价格连续上涨/下跌天数
        dataframe["%-up_streak"] = self._count_streak(dataframe["%-close_pct"] > 0)
        dataframe["%-down_streak"] = self._count_streak(dataframe["%-close_pct"] < 0)
        
        # ===== 处理缺失值 =====
        dataframe = dataframe.fillna(method='ffill').fillna(0)
        
        # 将无穷大替换为0
        dataframe = dataframe.replace([np.inf, -np.inf], 0)
        
        return dataframe
    
    def _count_streak(self, condition: pd.Series) -> pd.Series:
        """计算连续满足条件的天数"""
        # 创建分组ID
        groups = (~condition).cumsum()
        # 在每个分组内计数
        streak = condition.groupby(groups).cumsum()
        return streak / 10.0  # 归一化
    
    def feature_engineering_expand_basic(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        """
        基础特征工程 - 不随周期变化的特征
        """
        # 对数收益率
        dataframe["%-log_return"] = np.log(dataframe["close"] / dataframe["close"].shift(1))
        
        # 价格动量（多周期）
        for lag in [1, 2, 3, 5, 8, 13]:  # Fibonacci序列
            dataframe[f"%-return_lag_{lag}"] = dataframe["close"].pct_change(lag)
        
        # VWAP偏离
        typical_price = (dataframe["high"] + dataframe["low"] + dataframe["close"]) / 3
        dataframe["%-vwap"] = (typical_price * dataframe["volume"]).cumsum() / dataframe["volume"].cumsum()
        dataframe["%-vwap_deviation"] = (dataframe["close"] - dataframe["%-vwap"]) / dataframe["close"]
        
        # 价格效率 (Kaufman效率比率的简化版)
        change = abs(dataframe["close"].diff(10))
        volatility = dataframe["close"].diff().abs().rolling(10).sum()
        dataframe["%-efficiency_ratio"] = change / (volatility + 1e-10)
        
        # 趋势强度 (通过价格在通道中的位置)
        high_20 = dataframe["high"].rolling(20).max()
        low_20 = dataframe["low"].rolling(20).min()
        dataframe["%-channel_position"] = (dataframe["close"] - low_20) / (high_20 - low_20 + 1e-10)
        
        # 成交量分布
        dataframe["%-volume_zscore"] = (
            dataframe["volume"] - dataframe["volume"].rolling(50).mean()
        ) / (dataframe["volume"].rolling(50).std() + 1)
        
        # 价格加速度
        dataframe["%-price_acceleration"] = dataframe["%-close_pct"].diff()
        
        return dataframe
    
    def feature_engineering_standard(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        """
        标准特征工程 - 仅在主时间框架应用
        """
        # 相对强度（与BTC对比）
        # 这里假设informative dataframe已经包含了BTC数据
        
        # 价格位置（相对于SMA）
        for period in [10, 20, 50, 100]:
            sma = ta.SMA(dataframe, timeperiod=period)
            dataframe[f"%-price_vs_sma_{period}"] = (dataframe["close"] - sma) / sma
        
        # EMA交叉信号
        ema_fast = ta.EMA(dataframe, timeperiod=12)
        ema_slow = ta.EMA(dataframe, timeperiod=26)
        dataframe["%-ema_cross"] = (ema_fast - ema_slow) / dataframe["close"]
        
        # RSI极值区域
        rsi = ta.RSI(dataframe, timeperiod=14)
        dataframe["%-rsi_oversold"] = (rsi < 30).astype(float)
        dataframe["%-rsi_overbought"] = (rsi > 70).astype(float)
        
        # 布林带挤压
        bb = ta.BBANDS(dataframe, timeperiod=20)
        bb_width = (bb["upperband"] - bb["lowerband"]) / dataframe["close"]
        dataframe["%-bb_squeeze"] = (bb_width < bb_width.rolling(50).quantile(0.2)).astype(float)
        
        return dataframe
    
    def set_freqai_targets(self, dataframe: DataFrame, metadata: dict, **kwargs) -> DataFrame:
        """
        设置FreqAI预测目标
        
        预测：未来N根K线的收益率
        """
        # 获取配置的预测周期
        label_period = self.freqai_info["feature_parameters"].get("label_period_candles", 8)
        
        # 目标：未来收益率
        dataframe["&-future_return"] = (
            dataframe["close"].shift(-label_period) / dataframe["close"] - 1
        )
        
        # 可选：未来最大上涨/下跌（用于止盈止损参考）
        # dataframe["&-future_max_up"] = (
        #     dataframe["high"].rolling(label_period).max().shift(-label_period) / dataframe["close"] - 1
        # )
        # dataframe["&-future_max_down"] = (
        #     dataframe["low"].rolling(label_period).min().shift(-label_period) / dataframe["close"] - 1
        # )
        
        return dataframe
    
    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """
        填充指标 - FreqAI会自动调用特征工程函数
        """
        # FreqAI会自动处理特征
        dataframe = self.freqai.start(dataframe, metadata, self)
        
        # 添加波动率过滤指标
        dataframe["volatility"] = dataframe["close"].pct_change().rolling(20).std()
        
        return dataframe
    
    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """
        入场条件
        """
        # 获取预测列
        pred_col = "&-future_return"
        
        # 确保预测列存在
        if pred_col not in dataframe.columns:
            dataframe["enter_long"] = 0
            dataframe["enter_short"] = 0
            return dataframe
        
        # 波动率过滤
        volatility_ok = dataframe["volatility"] > self.min_volatility.value
        
        # 做多条件：预测收益率超过阈值
        dataframe.loc[
            (dataframe[pred_col] > self.entry_threshold_long.value) &
            (volatility_ok) &
            (dataframe["do_predict"] == 1) &
            (dataframe["volume"] > 0),
            "enter_long"
        ] = 1
        
        # 做空条件：预测收益率低于阈值
        dataframe.loc[
            (dataframe[pred_col] < self.entry_threshold_short.value) &
            (volatility_ok) &
            (dataframe["do_predict"] == 1) &
            (dataframe["volume"] > 0),
            "enter_short"
        ] = 1
        
        return dataframe
    
    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """
        出场条件
        """
        pred_col = "&-future_return"
        
        if pred_col not in dataframe.columns:
            dataframe["exit_long"] = 0
            dataframe["exit_short"] = 0
            return dataframe
        
        # 多头出场：预测收益率转负
        dataframe.loc[
            (dataframe[pred_col] < self.exit_threshold_long.value) &
            (dataframe["do_predict"] == 1),
            "exit_long"
        ] = 1
        
        # 空头出场：预测收益率转正
        dataframe.loc[
            (dataframe[pred_col] > self.exit_threshold_short.value) &
            (dataframe["do_predict"] == 1),
            "exit_short"
        ] = 1
        
        return dataframe
    
    def leverage(self, pair: str, current_time, current_rate: float,
                 proposed_leverage: float, max_leverage: float, side: str,
                 **kwargs) -> float:
        """
        动态杠杆
        """
        # 使用保守杠杆
        return min(3.0, max_leverage)
    
    def custom_stoploss(self, pair: str, trade, current_time,
                        current_rate: float, current_profit: float, **kwargs) -> float:
        """
        自定义止损
        """
        # 盈利时移动止损
        if current_profit > 0.03:
            return max(-0.01, current_profit - 0.03)
        elif current_profit > 0.02:
            return max(-0.02, current_profit - 0.025)
        elif current_profit > 0.01:
            return max(-0.03, current_profit - 0.02)
        
        return self.stoploss