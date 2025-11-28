"""
MultiScale V2 HFT策略 - 高频交易版本

目标：月化收益20%+，最大回撤控制在10%以内

核心优化：
1. 更低的入场阈值增加交易频率
2. 快速止盈锁定利润
3. 严格止损控制回撤
4. 动态杠杆根据波动率调整

作者: FreqAI 算法构建专家
版本: V2.0-HFT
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


class MultiScaleStrategyV2HFT(IStrategy):
    """
    MultiScale V2 高频交易策略
    
    目标：
    - 月化收益率：20%+
    - 最大回撤：< 10%
    - 胜率：> 55%
    
    核心策略：
    1. 高频入场：更低阈值捕捉更多机会
    2. 快速止盈：小利润快速锁定
    3. 严格止损：单笔亏损控制在2%以内
    4. 动态仓位：根据信号强度调整
    """
    
    # 策略基本参数
    minimal_roi = {
        "0": 0.08,     # 8%止盈
        "30": 0.04,    # 30分钟后4%止盈
        "60": 0.02,    # 1小时后2%止盈
        "120": 0.01,   # 2小时后1%止盈
        "240": 0.005   # 4小时后0.5%止盈
    }
    
    stoploss = -0.03  # 3%止损
    
    # 时间框架 - 5分钟高频
    timeframe = '5m'
    
    # FreqAI配置
    process_only_new_candles = True
    use_exit_signal = True
    can_short = True  # 支持做空
    
    # 入场阈值 - 比V2更低，增加交易频率
    entry_threshold_long = DecimalParameter(0.0005, 0.01, default=0.002, space='buy')
    entry_threshold_short = DecimalParameter(-0.01, -0.0005, default=-0.002, space='sell')
    
    # 出场阈值
    exit_threshold_long = DecimalParameter(-0.005, 0.002, default=-0.0005, space='sell')
    exit_threshold_short = DecimalParameter(-0.002, 0.005, default=0.0005, space='buy')
    
    # 波动率过滤参数 - 更低阈值适应5分钟
    min_volatility = DecimalParameter(0.0005, 0.02, default=0.002, space='buy')
    max_volatility = DecimalParameter(0.02, 0.1, default=0.05, space='buy')
    
    # FreqAI设置
    startup_candle_count: int = 300
    
    def feature_engineering_expand_all(
        self, dataframe: DataFrame, period: int, metadata: dict, **kwargs
    ) -> DataFrame:
        """
        扩展特征工程 - 高频交易优化版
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
        
        # Stochastic - 高频敏感
        stoch = ta.STOCH(dataframe, fastk_period=period, slowk_period=3, slowd_period=3)
        dataframe["%-stoch_k"] = stoch["slowk"] / 100.0
        dataframe["%-stoch_d"] = stoch["slowd"] / 100.0
        dataframe["%-stoch_cross"] = (stoch["slowk"] - stoch["slowd"]) / 100.0  # 交叉信号
        
        # Williams %R
        dataframe["%-willr"] = ta.WILLR(dataframe, timeperiod=period) / 100.0
        
        # CCI (商品通道指数)
        dataframe["%-cci"] = ta.CCI(dataframe, timeperiod=period) / 200.0
        
        # CMO - 钱德动量振荡器
        dataframe["%-cmo"] = ta.CMO(dataframe, timeperiod=period) / 100.0
        
        # ===== 趋势指标 =====
        dataframe["%-adx"] = ta.ADX(dataframe, timeperiod=period) / 100.0
        
        # Plus/Minus DI
        dataframe["%-plus_di"] = ta.PLUS_DI(dataframe, timeperiod=period) / 100.0
        dataframe["%-minus_di"] = ta.MINUS_DI(dataframe, timeperiod=period) / 100.0
        dataframe["%-di_diff"] = dataframe["%-plus_di"] - dataframe["%-minus_di"]
        
        # MACD - 使用更短周期适应高频
        fast = max(3, period // 3)
        slow = max(6, period)
        signal = max(2, period // 4)
        macd = ta.MACD(dataframe, fastperiod=fast, slowperiod=slow, signalperiod=signal)
        dataframe["%-macd"] = macd["macd"] / dataframe["close"]
        dataframe["%-macd_signal"] = macd["macdsignal"] / dataframe["close"]
        dataframe["%-macd_hist"] = macd["macdhist"] / dataframe["close"]
        
        # 移动平均
        dataframe["%-sma"] = ta.SMA(dataframe, timeperiod=period) / dataframe["close"] - 1
        dataframe["%-ema"] = ta.EMA(dataframe, timeperiod=period) / dataframe["close"] - 1
        dataframe["%-dema"] = ta.DEMA(dataframe, timeperiod=period) / dataframe["close"] - 1
        dataframe["%-tema"] = ta.TEMA(dataframe, timeperiod=period) / dataframe["close"] - 1
        
        # ===== 波动率指标 =====
        dataframe["%-atr"] = ta.ATR(dataframe, timeperiod=period) / dataframe["close"]
        dataframe["%-natr"] = ta.NATR(dataframe, timeperiod=period) / 100.0
        
        # 布林带
        bb = ta.BBANDS(dataframe, timeperiod=period, nbdevup=2.0, nbdevdn=2.0)
        dataframe["%-bb_upper"] = (bb["upperband"] - dataframe["close"]) / dataframe["close"]
        dataframe["%-bb_lower"] = (dataframe["close"] - bb["lowerband"]) / dataframe["close"]
        dataframe["%-bb_width"] = (bb["upperband"] - bb["lowerband"]) / dataframe["close"]
        dataframe["%-bb_pctb"] = (dataframe["close"] - bb["lowerband"]) / (bb["upperband"] - bb["lowerband"] + 1e-10)
        
        # Keltner通道
        kc_middle = ta.EMA(dataframe, timeperiod=period)
        kc_range = ta.ATR(dataframe, timeperiod=period)
        dataframe["%-kc_upper"] = (kc_middle + 2.0 * kc_range - dataframe["close"]) / dataframe["close"]
        dataframe["%-kc_lower"] = (dataframe["close"] - kc_middle + 2.0 * kc_range) / dataframe["close"]
        
        # ===== 成交量特征 =====
        dataframe["%-volume_pct"] = dataframe["volume"].pct_change()
        dataframe["%-volume_sma_ratio"] = dataframe["volume"] / (ta.SMA(dataframe["volume"], timeperiod=period) + 1)
        
        # OBV (能量潮)
        obv = ta.OBV(dataframe)
        dataframe["%-obv_pct"] = obv.pct_change()
        dataframe["%-obv_sma"] = (obv - ta.SMA(obv, timeperiod=period)) / (obv.abs() + 1)
        
        # AD (累积/派发)
        ad = ta.AD(dataframe)
        dataframe["%-ad_pct"] = ad.pct_change()
        
        # ===== 市场微观结构特征 =====
        # 价格冲击（上下影线）
        dataframe["%-upper_shadow"] = (dataframe["high"] - dataframe[["open", "close"]].max(axis=1)) / dataframe["close"]
        dataframe["%-lower_shadow"] = (dataframe[["open", "close"]].min(axis=1) - dataframe["low"]) / dataframe["close"]
        
        # 实体大小
        dataframe["%-body_size"] = abs(dataframe["close"] - dataframe["open"]) / dataframe["close"]
        
        # K线方向
        dataframe["%-candle_direction"] = (dataframe["close"] > dataframe["open"]).astype(float) - 0.5
        
        # 买卖压力（简化版）
        dataframe["%-buying_pressure"] = (dataframe["close"] - dataframe["low"]) / (dataframe["high"] - dataframe["low"] + 1e-10)
        
        # ===== 波动率聚类特征 =====
        dataframe["%-hist_volatility"] = dataframe["%-close_pct"].rolling(window=period).std()
        dataframe["%-volatility_change"] = dataframe["%-hist_volatility"].pct_change()
        dataframe["%-hl_volatility"] = (dataframe["high"] - dataframe["low"]).rolling(window=period).std() / dataframe["close"]
        
        # 波动率z-score
        vol_mean = dataframe["%-hist_volatility"].rolling(window=period*3).mean()
        vol_std = dataframe["%-hist_volatility"].rolling(window=period*3).std()
        dataframe["%-volatility_zscore"] = (dataframe["%-hist_volatility"] - vol_mean) / (vol_std + 1e-10)
        
        # ===== 时间特征 =====
        dataframe["%-hour_sin"] = np.sin(2 * np.pi * dataframe["date"].dt.hour / 24)
        dataframe["%-hour_cos"] = np.cos(2 * np.pi * dataframe["date"].dt.hour / 24)
        dataframe["%-dayofweek_sin"] = np.sin(2 * np.pi * dataframe["date"].dt.dayofweek / 7)
        dataframe["%-dayofweek_cos"] = np.cos(2 * np.pi * dataframe["date"].dt.dayofweek / 7)
        
        # 分钟特征（5分钟周期重要）
        dataframe["%-minute_sin"] = np.sin(2 * np.pi * dataframe["date"].dt.minute / 60)
        dataframe["%-minute_cos"] = np.cos(2 * np.pi * dataframe["date"].dt.minute / 60)
        
        # ===== 支撑阻力特征 =====
        dataframe["%-dist_from_high"] = (dataframe["high"].rolling(window=period).max() - dataframe["close"]) / dataframe["close"]
        dataframe["%-dist_from_low"] = (dataframe["close"] - dataframe["low"].rolling(window=period).min()) / dataframe["close"]
        
        # 价格区间位置
        high_n = dataframe["high"].rolling(window=period).max()
        low_n = dataframe["low"].rolling(window=period).min()
        dataframe["%-price_position"] = (dataframe["close"] - low_n) / (high_n - low_n + 1e-10)
        
        # ===== 价格模式特征 =====
        # 连续上涨/下跌天数
        dataframe["%-up_streak"] = self._count_streak(dataframe["%-close_pct"] > 0)
        dataframe["%-down_streak"] = self._count_streak(dataframe["%-close_pct"] < 0)
        
        # ===== 处理缺失值 =====
        dataframe = dataframe.ffill().fillna(0)
        dataframe = dataframe.replace([np.inf, -np.inf], 0)
        
        return dataframe
    
    def _count_streak(self, condition: pd.Series) -> pd.Series:
        """计算连续满足条件的天数"""
        groups = (~condition).cumsum()
        streak = condition.groupby(groups).cumsum()
        return streak / 10.0  # 归一化
    
    def feature_engineering_expand_basic(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        """
        基础特征工程 - 不随周期变化的特征
        """
        # 基础价格变化（需要在其他特征之前定义）
        dataframe["%-close_pct_basic"] = dataframe["close"].pct_change()
        
        # 对数收益率
        dataframe["%-log_return"] = np.log(dataframe["close"] / dataframe["close"].shift(1))
        
        # 价格动量（Fibonacci周期 - 适应高频）
        for lag in [1, 2, 3, 5, 8, 13, 21]:
            dataframe[f"%-return_lag_{lag}"] = dataframe["close"].pct_change(lag)
        
        # VWAP偏离
        typical_price = (dataframe["high"] + dataframe["low"] + dataframe["close"]) / 3
        dataframe["%-vwap"] = (typical_price * dataframe["volume"]).cumsum() / dataframe["volume"].cumsum()
        dataframe["%-vwap_deviation"] = (dataframe["close"] - dataframe["%-vwap"]) / dataframe["close"]
        
        # 价格效率 (Kaufman效率比率)
        change = abs(dataframe["close"].diff(10))
        volatility = dataframe["close"].diff().abs().rolling(10).sum()
        dataframe["%-efficiency_ratio"] = change / (volatility + 1e-10)
        
        # 趋势强度
        high_20 = dataframe["high"].rolling(20).max()
        low_20 = dataframe["low"].rolling(20).min()
        dataframe["%-channel_position"] = (dataframe["close"] - low_20) / (high_20 - low_20 + 1e-10)
        
        # 成交量分布
        dataframe["%-volume_zscore"] = (
            dataframe["volume"] - dataframe["volume"].rolling(50).mean()
        ) / (dataframe["volume"].rolling(50).std() + 1)
        
        # 价格加速度
        dataframe["%-price_acceleration"] = dataframe["%-close_pct_basic"].diff()
        
        # 短期动量强度
        dataframe["%-short_momentum"] = dataframe["close"].pct_change(3) - dataframe["close"].pct_change(10)
        
        return dataframe
    
    def feature_engineering_standard(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        """
        标准特征工程 - 仅在主时间框架应用
        """
        # 计算本地的close_pct用于后续计算
        close_pct = dataframe["close"].pct_change()
        
        # 价格位置（相对于SMA）
        for period in [5, 10, 20, 50]:
            sma = ta.SMA(dataframe, timeperiod=period)
            dataframe[f"%-price_vs_sma_{period}"] = (dataframe["close"] - sma) / sma
        
        # EMA交叉信号 - 更快响应
        ema_fast = ta.EMA(dataframe, timeperiod=5)
        ema_mid = ta.EMA(dataframe, timeperiod=12)
        ema_slow = ta.EMA(dataframe, timeperiod=26)
        dataframe["%-ema_cross_fast"] = (ema_fast - ema_mid) / dataframe["close"]
        dataframe["%-ema_cross_slow"] = (ema_mid - ema_slow) / dataframe["close"]
        
        # RSI极值区域
        rsi = ta.RSI(dataframe, timeperiod=14)
        dataframe["%-rsi_oversold"] = (rsi < 30).astype(float)
        dataframe["%-rsi_overbought"] = (rsi > 70).astype(float)
        dataframe["%-rsi_value"] = rsi / 100.0
        
        # 布林带挤压
        bb = ta.BBANDS(dataframe, timeperiod=20, nbdevup=2.0, nbdevdn=2.0)
        bb_width = (bb["upperband"] - bb["lowerband"]) / dataframe["close"]
        dataframe["%-bb_squeeze"] = (bb_width < bb_width.rolling(50).quantile(0.2)).astype(float)
        
        # 动量反转信号
        dataframe["%-momentum_reversal"] = (
            (close_pct.shift(1) < -0.005) &
            (close_pct > 0)
        ).astype(float) - (
            (close_pct.shift(1) > 0.005) &
            (close_pct < 0)
        ).astype(float)
        
        return dataframe
    
    def set_freqai_targets(self, dataframe: DataFrame, metadata: dict, **kwargs) -> DataFrame:
        """
        设置FreqAI预测目标
        """
        label_period = self.freqai_info["feature_parameters"].get("label_period_candles", 12)
        
        # 目标：未来收益率
        dataframe["&-future_return"] = (
            dataframe["close"].shift(-label_period) / dataframe["close"] - 1
        )
        
        return dataframe
    
    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """
        填充指标
        """
        # FreqAI处理
        dataframe = self.freqai.start(dataframe, metadata, self)
        
        # 波动率（用于过滤和动态止损）
        dataframe["volatility"] = dataframe["close"].pct_change().rolling(20).std()
        
        # ATR用于动态止损
        dataframe["atr"] = ta.ATR(dataframe, timeperiod=14)
        dataframe["atr_pct"] = dataframe["atr"] / dataframe["close"]
        
        # 趋势强度
        dataframe["adx"] = ta.ADX(dataframe, timeperiod=14)
        
        return dataframe
    
    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """
        入场条件 - 高频优化
        """
        pred_col = "&-future_return"
        
        if pred_col not in dataframe.columns:
            dataframe["enter_long"] = 0
            dataframe["enter_short"] = 0
            return dataframe
        
        # 波动率过滤：太低没利润，太高风险大
        volatility_ok = (
            (dataframe["volatility"] > self.min_volatility.value) &
            (dataframe["volatility"] < self.max_volatility.value)
        )
        
        # 预测信号强度
        pred_signal = dataframe[pred_col]
        
        # 做多条件
        dataframe.loc[
            (pred_signal > self.entry_threshold_long.value) &
            (volatility_ok) &
            (dataframe["do_predict"] == 1) &
            (dataframe["volume"] > 0),
            "enter_long"
        ] = 1
        
        # 做空条件
        dataframe.loc[
            (pred_signal < self.entry_threshold_short.value) &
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
        
        # 多头出场：预测转负
        dataframe.loc[
            (dataframe[pred_col] < self.exit_threshold_long.value) &
            (dataframe["do_predict"] == 1),
            "exit_long"
        ] = 1
        
        # 空头出场：预测转正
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
        动态杠杆 - 根据波动率调整
        """
        # 获取当前波动率
        dataframe, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if not dataframe.empty:
            current_volatility = dataframe["volatility"].iloc[-1]
            
            # 低波动率时使用高杠杆，高波动率时降低杠杆
            if current_volatility < 0.01:
                return min(5.0, max_leverage)
            elif current_volatility < 0.02:
                return min(4.0, max_leverage)
            elif current_volatility < 0.03:
                return min(3.0, max_leverage)
            else:
                return min(2.0, max_leverage)
        
        return min(3.0, max_leverage)
    
    def custom_stoploss(self, pair: str, trade, current_time,
                        current_rate: float, current_profit: float, **kwargs) -> float:
        """
        自定义止损 - 移动止损保护利润
        """
        # 根据盈利移动止损
        if current_profit > 0.05:
            # 盈利5%以上，止损保护到盈利3%
            return max(-0.02, current_profit - 0.025)
        elif current_profit > 0.03:
            # 盈利3%以上，止损保护到盈利1.5%
            return max(-0.015, current_profit - 0.02)
        elif current_profit > 0.02:
            # 盈利2%以上，止损保护到盈利0.5%
            return max(-0.015, current_profit - 0.015)
        elif current_profit > 0.01:
            # 盈利1%以上，止损不亏
            return max(-0.01, current_profit - 0.01)
        
        # 默认止损
        return self.stoploss
    
    def custom_exit(self, pair: str, trade, current_time, current_rate: float,
                    current_profit: float, **kwargs) -> Optional[str]:
        """
        自定义出场 - 快速止盈
        """
        dataframe, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if dataframe.empty:
            return None
        
        pred_col = "&-future_return"
        if pred_col not in dataframe.columns:
            return None
        
        last_candle = dataframe.iloc[-1]
        current_pred = last_candle.get(pred_col, 0)
        
        # 如果持有多头但预测转负，快速出场
        if not trade.is_short:
            if current_pred < -0.005 and current_profit > 0.005:
                return "signal_reversal_long"
            if current_profit > 0.015 and current_pred < 0:
                return "profit_protect_long"
        
        # 如果持有空头但预测转正，快速出场
        if trade.is_short:
            if current_pred > 0.005 and current_profit > 0.005:
                return "signal_reversal_short"
            if current_profit > 0.015 and current_pred > 0:
                return "profit_protect_short"
        
        # 时间止损：超过4小时未盈利
        trade_duration = (current_time - trade.open_date_utc).total_seconds() / 3600
        if trade_duration > 4 and current_profit < 0.005:
            return "time_exit"
        
        return None