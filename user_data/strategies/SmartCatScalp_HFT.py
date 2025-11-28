import logging
from typing import Dict, Optional
from functools import reduce
import numpy as np
import pandas as pd
from pandas import DataFrame
import talib.abstract as ta
from freqtrade.strategy import IStrategy
from freqtrade.persistence import Trade

logger = logging.getLogger(__name__)

class SmartCatScalp_HFT(IStrategy):
    """
    SmartCatScalp_HFT (高频激进版)
    - 移除所有趋势过滤 (EMA/ADX)
    - 极低阈值入场
    - 快速止盈止损 (Scalping)
    """

    INTERFACE_VERSION = 3
    timeframe = "5m"
    can_short = True
    
    # 启动需要的数据量
    startup_candle_count = 200

    # 极速 ROI：积少成多
    minimal_roi = {
        "0": 0.02,      # 2% 止盈
        "10": 0.01,     # 10分钟赚1%就跑
        "20": 0.005,    # 20分钟赚0.5%就跑
        "40": 0.0       # 40分钟不亏就跑
    }

    # 紧止损：高频交易不能扛单
    stoploss = -0.03 
    trailing_stop = True
    trailing_stop_positive = 0.005
    trailing_stop_positive_offset = 0.015
    
    use_custom_stoploss = True
    use_custom_exit = True
    position_mode = "single"

    freqai_prediction_column = "prediction"

    # ==================================
    # 0. 辅助函数 (纯 Pandas)
    # ==================================
    def _calculate_heikin_ashi(self, df: DataFrame) -> DataFrame:
        df['ha_close'] = (df['open'] + df['high'] + df['low'] + df['close']) / 4
        df['ha_open'] = (df['open'].shift(1) + df['close'].shift(1)) / 2
        df['ha_high'] = df[['high', 'ha_open', 'ha_close']].max(axis=1)
        df['ha_low'] = df[['low', 'ha_open', 'ha_close']].min(axis=1)
        return df

    # ==================================
    # 1. 特征工程 (Feature Engineering)
    # ==================================
    
    def feature_engineering_expand_all(self, dataframe: DataFrame, period: int,
                                       metadata: Dict, **kwargs) -> DataFrame:
        if 'ha_close' not in dataframe.columns:
            dataframe = self._calculate_heikin_ashi(dataframe)

        # 动量 (Momentum)
        dataframe[f"%-rsi-{period}"] = ta.RSI(dataframe['ha_close'], timeperiod=period)
        dataframe[f"%-roc-{period}"] = ta.ROC(dataframe['ha_close'], timeperiod=period)
        dataframe[f"%-cci-{period}"] = ta.CCI(dataframe['ha_high'], dataframe['ha_low'], dataframe['ha_close'], timeperiod=period)

        # 波动率 (Volatility)
        upper, mid, lower = ta.BBANDS(dataframe['ha_close'], timeperiod=period)
        dataframe[f"%-bb_width-{period}"] = (upper - lower) / mid
        
        # 乖离率
        ema = ta.EMA(dataframe['ha_close'], timeperiod=period)
        dataframe[f"%-dist_ema-{period}"] = (dataframe['ha_close'] - ema) / ema

        return dataframe

    def feature_engineering_expand_basic(self, dataframe: DataFrame, metadata: Dict, **kwargs) -> DataFrame:
        dataframe = self._calculate_heikin_ashi(dataframe)
        
        # 基础指标
        for p in [10, 20, 50]:
            dataframe[f"%-ema-{p}"] = ta.EMA(dataframe['ha_close'], timeperiod=p)

        dataframe["%-atr-14"] = ta.ATR(dataframe, timeperiod=14)
        dataframe["%-vol_mean_20"] = dataframe["volume"].rolling(20).mean()
        dataframe["%-vol_ratio"] = dataframe["volume"] / dataframe["%-vol_mean_20"]

        return dataframe

    def feature_engineering_standard(self, dataframe: DataFrame, metadata: Dict, **kwargs) -> DataFrame:
        return self.feature_engineering_expand_basic(dataframe, metadata, **kwargs)

    def set_freqai_targets(self, dataframe: DataFrame, metadata: Dict, **kwargs) -> DataFrame:
        """
        【极速目标】预测未来 15 分钟 (3根K线) 的价格趋势。
        """
        lookahead = 3 
        # 预测短期均价变化
        future_mean = dataframe["close"].shift(-lookahead).rolling(lookahead).mean()
        dataframe["&-s_close"] = (future_mean - dataframe["close"]) / dataframe["close"]
        return dataframe

    # ==================================
    # 2. 策略逻辑 (高频火力全开)
    # ==================================

    def populate_indicators(self, dataframe: DataFrame, metadata: Dict) -> DataFrame:
        dataframe = self.freqai.start(dataframe, metadata, self)
        return dataframe

    def populate_entry_trend(self, df: DataFrame, metadata: Dict) -> DataFrame:
        pred_col = self.freqai_info.get("freqai_prediction_column", "&-s_close_mean")
        if pred_col not in df.columns: return df

        # 【HFT 逻辑】
        # 阈值极低，只要 AI 说涨 (大于 0.02%)，就开单！
        # 不看 EMA，不看 ADX，完全信任 Transformer 的短期预测能力。
        threshold = 0.0002 

        # 多头
        long_cond = (
            (df["do_predict"] == 1) &
            (df[pred_col] > threshold) &
            (df['volume'] > 0) # 只要有量
        )
        df.loc[long_cond, ["enter_long", "enter_tag"]] = (1, "hft_long")

        # 空头
        short_cond = (
            (df["do_predict"] == 1) &
            (df[pred_col] < -threshold) &
            (df['volume'] > 0)
        )
        df.loc[short_cond, ["enter_short", "enter_tag"]] = (1, "hft_short")

        return df

    def populate_exit_trend(self, df: DataFrame, metadata: Dict) -> DataFrame:
        df["exit_long"] = 0
        df["exit_short"] = 0
        return df

    def custom_exit(self, pair: str, trade: Trade, current_time, current_rate: float,
                    current_profit: float, **kwargs) -> Optional[str]:
        
        dataframe, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if dataframe.empty: return None
        last_candle = dataframe.iloc[-1]
        pred_col = self.freqai_info.get("freqai_prediction_column", "&-s_close_mean")
        if pred_col not in last_candle: return None
        
        pred = float(last_candle[pred_col])

        # 【极速反手】
        # 如果预测方向变了，立刻平仓，不要等止损
        if trade.is_short:
            if pred > 0.0005: return "ai_flip_long"
        else:
            if pred < -0.0005: return "ai_flip_short"

        # 【保本止盈】如果赚了一点点但势头不对，快跑
        if current_profit > 0.005 and abs(pred) < 0.0001:
            return "profit_secure"

        return None

    def custom_stoploss(self, pair: str, trade: Trade, current_time,
                        current_rate: float, current_profit: float, **kwargs) -> float:
        return self.stoploss