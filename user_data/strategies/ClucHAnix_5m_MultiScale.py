from typing import Optional, Dict, List, Any
import numpy as np
import talib.abstract as ta
import freqtrade.vendor.qtpylib.indicators as qtpylib
from pandas import DataFrame, Series
from datetime import datetime

from freqtrade.persistence import Trade
from freqtrade.strategy import (
    IStrategy,
    merge_informative_pair,
    DecimalParameter,
    RealParameter,
    stoploss_from_open,
)

# ---------------------- 工具函数 ---------------------- #

def bollinger_bands(stock_price, window_size: int, num_of_std: int):
    rolling_mean = stock_price.rolling(window=window_size).mean()
    rolling_std = stock_price.rolling(window=window_size).std()
    lower_band = rolling_mean - (rolling_std * num_of_std)
    return np.nan_to_num(rolling_mean), np.nan_to_num(lower_band)

def ha_typical_price(bars: DataFrame) -> Series:
    res = (bars["ha_high"] + bars["ha_low"] + bars["ha_close"]) / 3.0
    return Series(index=bars.index, data=res)

# ================================================================
#  ClucHAnix_5m + MultiScale 神经网络 适配版本 V2
# ================================================================
class ClucHAnix_5m_MultiScale(IStrategy):
    """
    适配 PyTorchMultiScaleRegressorV2 的 FreqAI 策略。
    包含完整的特征工程和目标设定。
    """

    # ========= 基本设置 ========= #
    timeframe = "5m"
    
    # 这里的 startup_candle_count 会被 FreqAI 自动根据 indicator_periods 覆盖
    # 但为了保险，设一个基础值
    startup_candle_count = 200

    process_only_new_candles = True
    use_exit_signal = True
    exit_profit_only = False
    ignore_roi_if_entry_signal = False

    # ROI：完全交给止损 / 自定义止损处理
    minimal_roi = {"0": 100}

    # 总体止损
    stoploss = -0.99
    use_custom_stoploss = True

    # 订单类型 (已修正为新版命名)
    order_types = {
        "entry": "limit",
        "exit": "limit",
        "emergency_exit": "limit",
        "force_entry": "limit",
        "force_exit": "limit",
        "stoploss": "limit",
        "stoploss_on_exchange": False,
        "stoploss_on_exchange_interval": 60,
        "stoploss_on_exchange_limit_ratio": 0.99,
    }

    # DCA 设置
    position_adjustment_enable = True
    max_rebuy_orders = 1
    max_rebuy_multiplier = 2

    # ========= FreqAI 参数 ========= #
    
    prediction_col: str = "prediction" 

    # 预测阈值：模型预测未来涨幅大于此值（例如 0.2%）才尝试入场
    # 范围可以根据你的 Target 定义来调整
    prediction_long_threshold = RealParameter(0.001, 0.020, default=0.003, space="buy", optimize=True)

    # ========= Cluc 过滤参数 ========= #
    rocr_1h = RealParameter(0.5, 1.0, default=0.79492, space="buy", optimize=True)
    bbdelta_close = RealParameter(0.0005, 0.02, default=0.01889, space="buy", optimize=True)
    closedelta_close = RealParameter(0.0005, 0.02, default=0.00916, space="buy", optimize=True)
    bbdelta_tail = RealParameter(0.7, 1.0, default=0.72235, space="buy", optimize=True)
    close_bblower = RealParameter(0.0005, 0.02, default=0.0127, space="buy", optimize=True)

    # 卖出参数
    sell_fisher = RealParameter(0.1, 0.5, default=0.39075, space="sell", optimize=True)
    sell_bbmiddle_close = RealParameter(0.97, 1.1, default=0.99754, space="sell", optimize=True)

    # 止损参数
    pHSL = DecimalParameter(-0.500, -0.040, default=-0.08, decimals=3, space="sell", load=True)
    pPF_1 = DecimalParameter(0.008, 0.020, default=0.016, decimals=3, space="sell", load=True)
    pSL_1 = DecimalParameter(0.008, 0.020, default=0.011, decimals=3, space="sell", load=True)
    pPF_2 = DecimalParameter(0.040, 0.100, default=0.080, decimals=3, space="sell", load=True)
    pSL_2 = DecimalParameter(0.020, 0.070, default=0.040, decimals=3, space="sell", load=True)

    # ========= FreqAI 特征工程 (关键修复部分) ========= #

    def feature_engineering_expand_all(self, dataframe: DataFrame, period: int, metadata: Dict, **kwargs) -> DataFrame:
        """
        *必须*：在这个函数中，定义你要扩展的特征。
        FreqAI 会自动对这里产生的列名加上 `%` 前缀，作为训练特征。
        """
        # 1. 基础指标扩展 (RSI, MFI, ADX, Bollinger Bands Width 等)
        dataframe["%-rsi-" + str(period)] = ta.RSI(dataframe, timeperiod=period)
        dataframe["%-mfi-" + str(period)] = ta.MFI(dataframe, timeperiod=period)
        dataframe["%-adx-" + str(period)] = ta.ADX(dataframe, timeperiod=period)
        
        # 2. 波动率特征
        # 标准差归一化
        dataframe["%-std-" + str(period)] = dataframe["close"].rolling(period).std() / dataframe["close"]
        
        # BB Width
        bollinger = qtpylib.bollinger_bands(qtpylib.typical_price(dataframe), window=period, stds=2.2)
        dataframe["%-bb_width-" + str(period)] = (bollinger["upper"] - bollinger["lower"]) / bollinger["mid"]

        # 3. 动量特征 (ROC)
        dataframe["%-roc-" + str(period)] = ta.ROC(dataframe, timeperiod=period)

        return dataframe

    def feature_engineering_expand_basic(self, dataframe: DataFrame, metadata: Dict, **kwargs) -> DataFrame:
        """
        *必须*：定义不需要按周期扩展的基础特征。
        """
        # 加入时间特征（小时、星期），帮助模型捕捉周期性
        dataframe["%-date_hour"] = dataframe["date"].dt.hour
        dataframe["%-date_dayofweek"] = dataframe["date"].dt.dayofweek
        
        # 加入成交量变化
        dataframe["%-volume"] = dataframe["volume"] / dataframe["volume"].rolling(20).mean()
        
        return dataframe

    def feature_engineering_standard(self, dataframe: DataFrame, metadata: Dict, **kwargs) -> DataFrame:
        """
        *必须*：标准特征工程入口，保持原样即可，FreqAI 会调用上述两个函数。
        """
        # 保持 Cluc 策略所需的 HEIKIN ASHI 计算
        # 注意：这些不带 % 前缀的列不会被 FreqAI 自动作为特征，除非你显式加 %
        heikinashi = qtpylib.heikinashi(dataframe)
        dataframe["ha_open"] = heikinashi["open"]
        dataframe["ha_close"] = heikinashi["close"]
        dataframe["ha_high"] = heikinashi["high"]
        dataframe["ha_low"] = heikinashi["low"]
        
        return dataframe

    def set_freqai_targets(self, dataframe: DataFrame, metadata: Dict, **kwargs) -> DataFrame:
        """
        *必须*：定义预测目标 (Labels)。
        对于回归模型 (Regressor)，我们需要预测连续值。
        """
        # 定义目标：预测未来 N 根 K 线的价格变化率
        # &s- 前缀是 FreqAI 的标准，表示 "Label"
        
        # 这里的 20 可以根据 config.json 中的 "label_period_candles" 调整
        # 如果 config 中写了 label_period_candles: 20，这里会自动处理
        # 简单起见，我们直接硬编码一个通用的目标逻辑：
        
        # 目标：未来 20 根 K 线的最大涨幅 (或者收盘价涨幅)
        # 这是一个示例，PyTorchMultiScaleRegressorV2 默认需要预测未来的某种收益
        
        # 使用 close 价格预测未来 20 根 K 线的 return
        target_period = 20 
        dataframe["&s-close_return"] = (
            dataframe["close"].shift(-target_period) - dataframe["close"]
        ) / dataframe["close"]
        
        # 可选：归一化或平滑目标，但这通常由 FreqAI DataKitchen 处理
        
        return dataframe

    # ========= 数据源 ========= #

    def informative_pairs(self):
        pairs = self.dp.current_whitelist()
        informative_pairs = [(pair, "1h") for pair in pairs]
        return informative_pairs

    # ========= 自定义止损 ========= #

    def custom_stoploss(self, pair: str, trade: Trade, current_time: datetime,
                        current_rate: float, current_profit: float, **kwargs) -> float:
        HSL = self.pHSL.value
        PF_1 = self.pPF_1.value
        SL_1 = self.pSL_1.value
        PF_2 = self.pPF_2.value
        SL_2 = self.pSL_2.value

        if current_profit > PF_2:
            sl_profit = SL_2 + (current_profit - PF_2)
        elif current_profit > PF_1:
            sl_profit = SL_1 + ((current_profit - PF_1) * (SL_2 - SL_1) / (PF_2 - PF_1))
        else:
            sl_profit = HSL

        if sl_profit >= current_profit:
            return -0.99

        return stoploss_from_open(sl_profit, current_profit)

    # ========= 指标计算 (Cluc 逻辑) ========= #

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        # 这里仅计算策略过滤逻辑需要的指标（Cluc逻辑）
        # 训练特征已在 feature_engineering_* 中定义
        
        # 确保 HA 数据存在 (在 feature_engineering_standard 中已计算，但为了回测流程稳健再检查一次)
        if "ha_close" not in dataframe.columns:
            heikinashi = qtpylib.heikinashi(dataframe)
            dataframe["ha_open"] = heikinashi["open"]
            dataframe["ha_close"] = heikinashi["close"]
            dataframe["ha_high"] = heikinashi["high"]
            dataframe["ha_low"] = heikinashi["low"]

        # BB
        mid, lower = bollinger_bands(ha_typical_price(dataframe), window_size=40, num_of_std=2)
        dataframe["lower"] = lower
        dataframe["mid"] = mid

        dataframe["bbdelta"] = (mid - dataframe["lower"]).abs()
        dataframe["closedelta"] = (dataframe["ha_close"] - dataframe["ha_close"].shift()).abs()
        dataframe["tail"] = (dataframe["ha_close"] - dataframe["ha_low"]).abs()

        dataframe["bb_lowerband"] = dataframe["lower"]
        dataframe["bb_middleband"] = dataframe["mid"]

        dataframe["ema_fast"] = ta.EMA(dataframe["ha_close"], timeperiod=3)
        dataframe["ema_slow"] = ta.EMA(dataframe["ha_close"], timeperiod=50)
        
        # Fisher RSI
        rsi = ta.RSI(dataframe, timeperiod=14)
        dataframe["rsi"] = rsi
        rsi_fisher = 0.1 * (rsi - 50)
        dataframe["fisher"] = (np.exp(2 * rsi_fisher) - 1) / (np.exp(2 * rsi_fisher) + 1)
        
        # ROCR
        dataframe["rocr"] = ta.ROCR(dataframe["ha_close"], timeperiod=28)

        # 1h 信息合并
        inf_tf = "1h"
        informative = self.dp.get_pair_dataframe(pair=metadata["pair"], timeframe=inf_tf)
        inf_heikinashi = qtpylib.heikinashi(informative)
        informative["ha_close"] = inf_heikinashi["close"]
        informative["rocr"] = ta.ROCR(informative["ha_close"], timeperiod=168)
        
        dataframe = merge_informative_pair(dataframe, informative, self.timeframe, inf_tf, ffill=True)

        return dataframe

    # ========= 入场逻辑 (FreqAI + Cluc) ========= #

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe["enter_long"] = 0
        dataframe["enter_tag"] = None

        # 检查预测列是否存在
        if self.prediction_col not in dataframe.columns:
            return dataframe

        # 1. FreqAI 预测条件
        # prediction 列通常是 set_freqai_targets 中定义的 label 的预测值
        # 比如我们预测的是收益率，那么值 > 0.003 代表预测涨幅超过 0.3%
        ai_long = dataframe[self.prediction_col] > self.prediction_long_threshold.value

        # 2. Cluc 原始过滤条件 (作为保护层)
        cluc_long = (
            dataframe["rocr_1h"].gt(self.rocr_1h.value)
            & (
                (
                    (dataframe["lower"].shift().gt(0))
                    & (dataframe["bbdelta"].gt(dataframe["ha_close"] * self.bbdelta_close.value))
                    & (dataframe["closedelta"].gt(dataframe["ha_close"] * self.closedelta_close.value))
                    & (dataframe["tail"].lt(dataframe["bbdelta"] * self.bbdelta_tail.value))
                    & (dataframe["ha_close"].lt(dataframe["lower"].shift()))
                    & (dataframe["ha_close"].le(dataframe["ha_close"].shift()))
                )
                | (
                    (dataframe["ha_close"] < dataframe["ema_slow"])
                    & (dataframe["ha_close"] < self.close_bblower.value * dataframe["bb_lowerband"])
                )
            )
        )

        # 3. 综合信号
        cond = ai_long & cluc_long & (dataframe["volume"] > 0)

        dataframe.loc[cond, "enter_long"] = 1
        dataframe.loc[cond, "enter_tag"] = "ClucMS_MultiScale"

        return dataframe

    # ========= 退出逻辑 (Cluc) ========= #

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe["exit_long"] = 0

        cond = (
            (dataframe["fisher"] > self.sell_fisher.value)
            & (dataframe["ha_high"].le(dataframe["ha_high"].shift(1)))
            & (dataframe["ha_high"].shift(1).le(dataframe["ha_high"].shift(2)))
            & (dataframe["ha_close"].le(dataframe["ha_close"].shift(1)))
            & (dataframe["ema_fast"] > dataframe["ha_close"])
            & ((dataframe["ha_close"] * self.sell_bbmiddle_close.value) > dataframe["bb_middleband"])
            & (dataframe["volume"] > 0)
        )

        dataframe.loc[cond, "exit_long"] = 1
        return dataframe

    # ========= DCA 仓位调整 ========= #

    def custom_stake_amount(self, pair: str, current_time: datetime, current_rate: float,
                            proposed_stake: float, min_stake: float, max_stake: float,
                            entry_tag: Optional[str], **kwargs) -> float:
        if (self.config.get("position_adjustment_enable", False) is True) and (
            self.config.get("stake_amount") == "unlimited"
        ):
            return proposed_stake / self.max_rebuy_multiplier
        return proposed_stake

    def adjust_trade_position(self, trade: Trade, current_time: datetime, current_rate: float,
                              current_profit: float, min_stake: float, max_stake: float,
                              **kwargs) -> Optional[float]:

        if (self.config.get("position_adjustment_enable", False) is False) or (current_profit > -0.08):
            return None

        filled_buys = trade.select_filled_orders("buy")
        count_of_buys = len(filled_buys)

        if 0 < count_of_buys <= self.max_rebuy_orders:
            try:
                stake_amount = filled_buys[0].cost
                return stake_amount
            except Exception:
                return None

        return None