# XgbScalpFreqAI.py

import logging
from typing import Dict, Any

import numpy as np
import talib.abstract as ta
from pandas import DataFrame
from technical import qtpylib

from freqtrade.strategy import (
    IStrategy,
    IntParameter,
    DecimalParameter,
)

logger = logging.getLogger(__name__)


class XgbScalpFreqAI(IStrategy):
    """
    FreqAI + XGBoost 5m 高频剥头皮策略骨架
    - 通过 FreqAI 的 XGBoostRegressor 预测未来收益率
    - 5m 基础周期，适合合约小资金高频交易
    - 多空双向，结合 EMA 结构 + RSI + 预测置信度(do_predict)
    用法：
      1. config.json 中启用 freqai，并将 freqaimodel 设置为 "XGBoostRegressor"
      2. include_timeframes 至少包含 ["5m"]
      3. label_period_candles 例如 12 或 24（对应 1 小时 / 2 小时预测）
    """

    # ===== 基本配置 =====
    timeframe = "5m"
    can_short = True
    process_only_new_candles = True

    # 使用 FreqAI 时，startup_candle_count 会被自动放大，这里只要保证常规指标够用
    startup_candle_count = 240

    # ROI / 止损交给出场逻辑 + FreqAI 控制，ROI 设得极大基本不生效
    minimal_roi = {
        "0": 100.0
    }

    stoploss = -0.05

    trailing_stop = True
    trailing_stop_positive = 0.004     # 0.4%
    trailing_stop_positive_offset = 0.01
    trailing_only_offset_is_reached = True

    use_exit_signal = True
    exit_profit_only = False
    ignore_roi_if_entry_signal = True

    # 订单类型
    order_types = {
        "entry": "limit",
        "exit": "limit",
        "stoploss": "market",
        "stoploss_on_exchange": False,
    }

    order_time_in_force = {
        "entry": "GTC",
        "exit": "GTC",
    }

    # ===== 可超参数化阈值（支持 hyperopt） =====
    # FreqAI 预测未来收益阈值（多头 / 空头）
    buy_pred_threshold = DecimalParameter(
        0.001, 0.02, default=0.006, decimals=4, space="buy"
    )
    sell_pred_threshold = DecimalParameter(
        0.001, 0.02, default=0.006, decimals=4, space="sell"
    )

    # 过滤 RSI 区间
    rsi_long_max = IntParameter(60, 85, default=75, space="buy")
    rsi_short_min = IntParameter(15, 40, default=25, space="sell")

    # 最小波动过滤（ATR 相对收盘价）
    atr_vol_filter = DecimalParameter(
        0.001, 0.03, default=0.006, decimals=4, space="buy"
    )

    plot_config = {
        "main_plot": {
            "ema_fast": {"color": "blue"},
            "ema_slow": {"color": "orange"},
        },
        "subplots": {
            "RSI": {
                "rsi": {"color": "purple"},
            },
            "FreqAI": {
                "&-s_future_close": {"color": "green"},
                "do_predict": {"color": "red"},
            },
        },
    }

    def __init__(self, config: Dict[str, Any]) -> None:
        super().__init__(config)
        # FreqAI 会在运行时把 freqai_info 注入到策略实例中
        self.freqai_info: Dict[str, Any] = getattr(self, "freqai_info", {})

    # =====================================================================
    # FreqAI 特征工程：所有以 '%' 开头的列会被当作特征
    # =====================================================================

    def feature_engineering_expand_all(
        self,
        dataframe: DataFrame,
        period: int,
        metadata: dict,
        **kwargs,
    ) -> DataFrame:
        """
        会按照 FreqAI 配置中的 indicator_periods_candles / include_timeframes /
        include_shifted_candles / include_corr_pairs 自动展开。
        """

        # 经典动量 + 趋势 + 量能
        dataframe["%-rsi-period"] = ta.RSI(dataframe, timeperiod=period)
        dataframe["%-mfi-period"] = ta.MFI(dataframe, timeperiod=period)
        dataframe["%-adx-period"] = ta.ADX(dataframe, timeperiod=period)
        dataframe["%-cci-period"] = ta.CCI(dataframe, timeperiod=period)
        dataframe["%-sma-period"] = ta.SMA(dataframe, timeperiod=period)
        dataframe["%-ema-period"] = ta.EMA(dataframe, timeperiod=period)

        # 布林带宽度 / 相对位置
        bb = qtpylib.bollinger_bands(
            qtpylib.typical_price(dataframe), window=period, stds=2.2
        )
        dataframe["bb_lower-period"] = bb["lower"]
        dataframe["bb_mid-period"] = bb["mid"]
        dataframe["bb_upper-period"] = bb["upper"]

        dataframe["%-bb_width-period"] = (
            (dataframe["bb_upper-period"] - dataframe["bb_lower-period"])
            / dataframe["bb_mid-period"].replace(0, np.nan)
        )
        dataframe["%-close_over_bb_low-period"] = (
            dataframe["close"]
            / dataframe["bb_lower-period"].replace(0, np.nan)
        )

        # 价格动量 / 相对量能
        dataframe["%-roc-period"] = ta.ROC(dataframe, timeperiod=period)
        dataframe["%-rel_volume-period"] = (
            dataframe["volume"]
            / dataframe["volume"].rolling(period).mean().replace(0, np.nan)
        )

        return dataframe

    def feature_engineering_expand_basic(
        self,
        dataframe: DataFrame,
        metadata: dict,
        **kwargs,
    ) -> DataFrame:
        """
        只按 include_timeframes / include_shifted_candles / include_corr_pairs 展开。
        """

        dataframe["%-pct_change"] = dataframe["close"].pct_change()
        dataframe["%-log_ret"] = np.log(
            dataframe["close"] / dataframe["close"].shift(1)
        )
        dataframe["%-raw_volume"] = dataframe["volume"]
        dataframe["%-raw_price"] = dataframe["close"]

        return dataframe

    def feature_engineering_standard(
        self,
        dataframe: DataFrame,
        metadata: dict,
        **kwargs,
    ) -> DataFrame:
        """
        只在基础周期上调用一次，适合做“不会被自动展开”的特征。
        """

        # 一周中的第几天 / 一天中的第几小时（归一化）
        if "date" in dataframe.columns:
            dataframe["%-day_of_week"] = (
                dataframe["date"].dt.dayofweek + 1
            ) / 7.0
            dataframe["%-hour_of_day"] = (
                dataframe["date"].dt.hour + 1
            ) / 25.0

        # 近 N 根的波动率特征
        win = 48  # 约 4 小时
        ret = dataframe["close"].pct_change()
        dataframe["%-vol_4h"] = (
            ret.rolling(win).std().replace(0, np.nan)
        )

        return dataframe

    # =====================================================================
    # FreqAI 目标：所有以 '&' 开头的列会被当作 label / 预测输出
    # =====================================================================

    def set_freqai_targets(
        self,
        dataframe: DataFrame,
        metadata: dict,
        **kwargs,
    ) -> DataFrame:
        """
        用于 XGBoostRegressor 的回归目标：未来 N 根收益率。
        """

        # 从 freqai_config 中读取 label_period_candles，缺失时回退默认值
        fi = getattr(self, "freqai_info", {}) or {}
        fp = fi.get("feature_parameters", {}) or {}
        horizon = int(fp.get("label_period_candles", 12))

        # 未来 N 根收益率 (close_{t+N} / close_t - 1)
        future_close = dataframe["close"].shift(-horizon)
        dataframe["&-s_future_close"] = (
            future_close / dataframe["close"] - 1.0
        )

        # 也可以让 XGBoost 同时学极端风险（可在后续版本中使用）
        # 未来 N 根内最低价 / 最高价 相对当前收盘的极端回撤 / 拉升
        rolling_low = dataframe["low"].rolling(horizon).min().shift(-horizon + 1)
        rolling_high = dataframe["high"].rolling(horizon).max().shift(-horizon + 1)

        dataframe["&-s_future_dd"] = (
            rolling_low / dataframe["close"] - 1.0
        )
        dataframe["&-s_future_ru"] = (
            rolling_high / dataframe["close"] - 1.0
        )

        return dataframe

    # =====================================================================
    # 常规指标（供入场 / 出场逻辑使用，注意不要以 '%' / '&' 开头）
    # =====================================================================

    def populate_indicators(
        self,
        dataframe: DataFrame,
        metadata: dict,
    ) -> DataFrame:
        """
        这里调用 FreqAI，并计算交易决策用到的常规指标。
        """

        # FreqAI 管道（训练 / 预测）
        dataframe = self.freqai.start(dataframe, metadata, self)

        # 结构 EMA
        dataframe["ema_fast"] = ta.EMA(dataframe, timeperiod=21)
        dataframe["ema_slow"] = ta.EMA(dataframe, timeperiod=55)

        # RSI & ATR
        dataframe["rsi"] = ta.RSI(dataframe, timeperiod=14)
        dataframe["atr"] = ta.ATR(
            dataframe, timeperiod=14
        )
        dataframe["atr_pct"] = (
            dataframe["atr"] / dataframe["close"]
        )

        return dataframe

    # =====================================================================
    # 入场逻辑：使用 FreqAI 预测 + 结构过滤
    # =====================================================================

    def populate_entry_trend(
        self,
        dataframe: DataFrame,
        metadata: dict,
    ) -> DataFrame:

        dataframe["enter_long"] = 0
        dataframe["enter_short"] = 0

        # FreqAI 预测值（经过 DataDrawer 还原后的值）
        pred = dataframe["&-s_future_close"]
        do_pred = dataframe.get("do_predict", 1)

        # 波动过滤
        vol_ok = dataframe["atr_pct"] > self.atr_vol_filter.value

        # ===== 多头 =====
        long_cond = (
            (do_pred == 1)
            & vol_ok
            & (pred > self.buy_pred_threshold.value)
            & (dataframe["ema_fast"] > dataframe["ema_slow"])
            & (dataframe["rsi"] < self.rsi_long_max.value)
        )

        dataframe.loc[long_cond, "enter_long"] = 1

        # ===== 空头 =====
        if self.can_short:
            short_cond = (
                (do_pred == 1)
                & vol_ok
                & (pred < -self.sell_pred_threshold.value)
                & (dataframe["ema_fast"] < dataframe["ema_slow"])
                & (dataframe["rsi"] > self.rsi_short_min.value)
            )
            dataframe.loc[short_cond, "enter_short"] = 1

        return dataframe

    # =====================================================================
    # 出场逻辑：预测反转 + 保护
    # =====================================================================

    def populate_exit_trend(
        self,
        dataframe: DataFrame,
        metadata: dict,
    ) -> DataFrame:

        dataframe["exit_long"] = 0
        dataframe["exit_short"] = 0

        pred = dataframe["&-s_future_close"]
        do_pred = dataframe.get("do_predict", 1)

        # 多头：预测未来收益接近 0 或转负，或者结构跌破
        exit_long_cond = (
            (do_pred == 1)
            & (
                (pred < self.buy_pred_threshold.value / 4)
                | (dataframe["ema_fast"] < dataframe["ema_slow"])
            )
        )

        dataframe.loc[exit_long_cond, "exit_long"] = 1

        # 空头：预测未来收益接近 0 或转正，或者结构突破
        if self.can_short:
            exit_short_cond = (
                (do_pred == 1)
                & (
                    (pred > -self.sell_pred_threshold.value / 4)
                    | (dataframe["ema_fast"] > dataframe["ema_slow"])
                )
            )
            dataframe.loc[exit_short_cond, "exit_short"] = 1

        return dataframe
