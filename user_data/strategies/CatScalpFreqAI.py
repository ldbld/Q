import logging
import numpy as np
import pandas as pd
from pandas import DataFrame
from functools import reduce
import talib.abstract as ta

from freqtrade.strategy import IStrategy, IntParameter, DecimalParameter, CategoricalParameter
# 【关键】确保导入 Trade
from freqtrade.persistence import Trade 

logger = logging.getLogger(__name__)

# 【关键修复】类名必须和你的文件名/命令行参数一致
class SmartCatScalp(IStrategy):
    """
    SmartCatScalp (原 FreqAI_Adaptive_Alpha 逻辑)
    核心逻辑：基于 Z-Score 的自适应入场 + Kalman Filter 趋势过滤
    """
    INTERFACE_VERSION = 3
    timeframe = "5m"
    can_short = True
    startup_candle_count = 200

    # 基础 ROI (仅作为保底，主要靠 AI 离场)
    minimal_roi = {
        "0": 0.10,
        "30": 0.03,
        "60": 0.01,
        "120": 0.0
    }

    stoploss = -0.05  # 宽止损，给 AI 容错空间
    trailing_stop = False
    use_custom_stoploss = True
    use_custom_exit = True
    position_mode = "single"

    freqai_prediction_column = "prediction"

    # ==================================
    # 1. 特征工程
    # ==================================
    
    def feature_engineering_expand_all(self, dataframe: DataFrame, period: int,
                                       metadata: dict, **kwargs) -> DataFrame:
        """
        生成多周期特征，喂给 CatBoost
        """
        # 动量
        dataframe[f"%-rsi-{period}"] = ta.RSI(dataframe, timeperiod=period)
        dataframe[f"%-mfi-{period}"] = ta.MFI(dataframe, timeperiod=period)
        dataframe[f"%-roc-{period}"] = ta.ROC(dataframe, timeperiod=period)
        
        # 波动率
        dataframe[f"%-atr-{period}"] = ta.ATR(dataframe, timeperiod=period)
        
        # 布林带宽度 (衡量变盘)
        bollinger = ta.BBANDS(dataframe, timeperiod=period)
        dataframe[f"%-bb_width-{period}"] = (
            (bollinger["upperband"] - bollinger["lowerband"]) / bollinger["middleband"]
        )
        
        # 均线乖离
        ema = ta.EMA(dataframe, timeperiod=period)
        dataframe[f"%-dist_ema-{period}"] = (dataframe["close"] - ema) / ema

        return dataframe

    def feature_engineering_expand_basic(self, dataframe: DataFrame, metadata: dict, **kwargs) -> DataFrame:
        """
        基础特征
        """
        # 基础均线
        dataframe["%-ema-200"] = ta.EMA(dataframe, timeperiod=200)
        
        # 成交量状态
        dataframe["%-vol_mean_20"] = dataframe["volume"].rolling(20).mean()
        
        return dataframe

    def feature_engineering_standard(self, dataframe: DataFrame, metadata: dict, **kwargs) -> DataFrame:
        dataframe = self.feature_engineering_expand_basic(dataframe, metadata, **kwargs)
        return dataframe

    def set_freqai_targets(self, dataframe: DataFrame, metadata: dict, **kwargs) -> DataFrame:
        """
        预测目标：未来 12 根 K 线 (1小时) 的均价涨跌幅
        """
        lookahead = 12
        # 使用 rolling mean 平滑目标，去除单根K线噪音
        future_mean = dataframe["close"].shift(-lookahead).rolling(lookahead).mean()
        dataframe["&-s_close"] = (future_mean - dataframe["close"]) / dataframe["close"]
        return dataframe

    # ==================================
    # 2. 策略逻辑 (核心黑科技)
    # ==================================

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        # 1. 启动 FreqAI
        dataframe = self.freqai.start(dataframe, metadata, self)
        
        # 2. 计算 Z-Score 自适应阈值 (关键逻辑)
        # 获取预测列
        pred_col = self.freqai_info.get("freqai_prediction_column", "&-s_close_mean")
        
        # 兼容性处理：如果列名不匹配，尝试 fallback
        if pred_col not in dataframe.columns and "prediction" in dataframe.columns:
            pred_col = "prediction"

        if pred_col in dataframe.columns:
            # 计算过去 200 根 K 线预测值的均值和标准差
            pred_mean = dataframe[pred_col].rolling(200).mean()
            pred_std = dataframe[pred_col].rolling(200).std()
            
            # Z-Score = (当前预测 - 均值) / 标准差
            dataframe["pred_zscore"] = (dataframe[pred_col] - pred_mean) / pred_std
        else:
            dataframe["pred_zscore"] = 0

        # 3. Kalman Filter 趋势过滤器 (这里用加权移动平均模拟，为了性能)
        dataframe['kalman_trend'] = ta.WMA(dataframe['close'], timeperiod=50)

        return dataframe

    def populate_entry_trend(self, df: DataFrame, metadata: dict) -> DataFrame:
        
        # 门槛：Z-Score > 1.5 意味着这是前 6.7% 强的信号
        zscore_threshold = 1.5 

        # --- 多头入场 ---
        long_cond = (
            (df["do_predict"] == 1) &
            # 逻辑：预测值不仅要是正的，而且要是近期最强的正值
            (df["pred_zscore"] > zscore_threshold) &
            # 趋势：价格在趋势线之上
            (df["close"] > df["kalman_trend"])
        )
        df.loc[long_cond, ["enter_long", "enter_tag"]] = (1, "zscore_long")

        # --- 空头入场 ---
        short_cond = (
            (df["do_predict"] == 1) &
            # 逻辑：预测值是负的，且是近期最强的负值
            (df["pred_zscore"] < -zscore_threshold) &
            # 趋势：价格在趋势线之下
            (df["close"] < df["kalman_trend"])
        )
        df.loc[short_cond, ["enter_short", "enter_tag"]] = (1, "zscore_short")

        return df

    def populate_exit_trend(self, df: DataFrame, metadata: dict) -> DataFrame:
        df["exit_long"] = 0
        df["exit_short"] = 0
        return df

    def custom_exit(self, pair: str, trade: Trade, current_time, current_rate: float,
                    current_profit: float, **kwargs) -> object:
        
        dataframe, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if dataframe.empty: return None
        last_candle = dataframe.iloc[-1]
        
        zscore = float(last_candle.get("pred_zscore", 0))

        # --- 智能离场 ---
        # 如果做多，但 AI 信号突然变成极度看空 (Z-Score < -1.0)，立刻跑
        if trade.is_short:
            if zscore > 1.0: 
                return "ai_reversal_long"
        else:
            if zscore < -1.0:
                return "ai_reversal_short"

        # --- 盈利保护 ---
        # 赚了 1% 且信号转弱，就止盈
        if current_profit > 0.01 and abs(zscore) < 0.5:
            return "profit_secure"

        return None

    def custom_stoploss(self, pair: str, trade: Trade, current_time,
                        current_rate: float, current_profit: float, **kwargs) -> float:
        # 动态移动止损
        if current_profit > 0.03: return 0.01
        if current_profit > 0.01: return 0.002
        return self.stoploss