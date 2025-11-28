# -*- coding: utf-8 -*-
"""
Multi-Scale Financial Time Series Forecasting Strategy

Works with PyTorchMultiScaleRegressor for FreqAI
Focus on feature engineering for multi-scale model

Author: FreqAI Algorithm Expert
"""

import logging
import numpy as np
import pandas as pd
from pandas import DataFrame
import talib.abstract as ta
from freqtrade.strategy import IStrategy

logger = logging.getLogger(__name__)


class MultiScaleStrategy(IStrategy):
    """
    Multi-Scale Prediction Strategy
    
    Design Philosophy:
    1. Multi-timeframe features: provide different scale inputs for short/long-term modules
    2. Multi-dimensional features: price, volume, volatility, momentum, etc.
    3. Cross-asset features: utilize correlated asset information
    4. Window-based input: use conv_width window instead of shifted_candles
    
    Recommended Config:
    - conv_width: 64 (time window)
    - include_timeframes: ["15m", "4h", "1d"]
    - label_period_candles: 8 (predict changes over next 8 candles)
    """
    
    INTERFACE_VERSION = 3
    timeframe = "15m"
    can_short = True
    startup_candle_count = 300
    
    minimal_roi = {
        "0": 0.15,
        "60": 0.05,
        "120": 0.02,
        "240": 0.0
    }
    
    stoploss = -0.05
    trailing_stop = False
    use_custom_stoploss = True
    use_custom_exit = True
    
    freqai_prediction_column = "&-s_close"
    
    # ==================== Feature Engineering ====================
    
    def feature_engineering_expand_all(self, dataframe: DataFrame, period: int,
                                       metadata: dict, **kwargs) -> DataFrame:
        """
        Generate multi-period expanded features
        These features will be automatically expanded to multiple periods by FreqAI
        
        :param dataframe: OHLCV data
        :param period: current period parameter
        :param metadata: pair metadata
        """
        # ===== 1. Momentum Indicators =====
        # RSI - Relative Strength Index
        dataframe[f"%-rsi-{period}"] = ta.RSI(dataframe, timeperiod=period)
        
        # MFI - Money Flow Index
        dataframe[f"%-mfi-{period}"] = ta.MFI(dataframe, timeperiod=period)
        
        # ROC - Rate of Change
        dataframe[f"%-roc-{period}"] = ta.ROC(dataframe, timeperiod=period)
        
        # WILLR - Williams %R
        dataframe[f"%-willr-{period}"] = ta.WILLR(dataframe, timeperiod=period)
        
        # CCI - Commodity Channel Index
        dataframe[f"%-cci-{period}"] = ta.CCI(dataframe, timeperiod=period)
        
        # ===== 2. Trend Indicators =====
        # ADX - Average Directional Index
        dataframe[f"%-adx-{period}"] = ta.ADX(dataframe, timeperiod=period)
        
        # AROON - Aroon Indicator
        aroon = ta.AROON(dataframe, timeperiod=period)
        dataframe[f"%-aroon_up-{period}"] = aroon["aroonup"]
        dataframe[f"%-aroon_down-{period}"] = aroon["aroondown"]
        dataframe[f"%-aroon_osc-{period}"] = aroon["aroonup"] - aroon["aroondown"]
        
        # EMA deviation
        ema = ta.EMA(dataframe, timeperiod=period)
        dataframe[f"%-ema_dist-{period}"] = (dataframe["close"] - ema) / ema
        
        # SMA deviation
        sma = ta.SMA(dataframe, timeperiod=period)
        dataframe[f"%-sma_dist-{period}"] = (dataframe["close"] - sma) / sma
        
        # ===== 3. Volatility Indicators =====
        # ATR - Average True Range
        dataframe[f"%-atr-{period}"] = ta.ATR(dataframe, timeperiod=period)
        dataframe[f"%-atr_pct-{period}"] = dataframe[f"%-atr-{period}"] / dataframe["close"]
        
        # Bollinger Bands
        bollinger = ta.BBANDS(dataframe, timeperiod=period)
        dataframe[f"%-bb_upper-{period}"] = (bollinger["upperband"] - dataframe["close"]) / dataframe["close"]
        dataframe[f"%-bb_lower-{period}"] = (dataframe["close"] - bollinger["lowerband"]) / dataframe["close"]
        dataframe[f"%-bb_width-{period}"] = (bollinger["upperband"] - bollinger["lowerband"]) / bollinger["middleband"]
        dataframe[f"%-bb_pctb-{period}"] = (dataframe["close"] - bollinger["lowerband"]) / (bollinger["upperband"] - bollinger["lowerband"] + 1e-10)
        
        # Standard Deviation
        dataframe[f"%-stddev-{period}"] = ta.STDDEV(dataframe, timeperiod=period)
        dataframe[f"%-stddev_pct-{period}"] = dataframe[f"%-stddev-{period}"] / dataframe["close"]
        
        # ===== 4. Volume Indicators =====
        # OBV - On Balance Volume
        obv = ta.OBV(dataframe)
        dataframe[f"%-obv_slope-{period}"] = obv.diff(period) / period
        
        # Volume change
        dataframe[f"%-volume_change-{period}"] = dataframe["volume"].pct_change(period)
        
        # Volume relative to moving average
        vol_sma = dataframe["volume"].rolling(period).mean()
        dataframe[f"%-volume_rel-{period}"] = dataframe["volume"] / (vol_sma + 1e-10)
        
        # ===== 5. MACD Series =====
        if period >= 12:
            macd = ta.MACD(dataframe, fastperiod=period//2, slowperiod=period, signalperiod=period//4)
            dataframe[f"%-macd-{period}"] = macd["macd"] / dataframe["close"]
            dataframe[f"%-macd_signal-{period}"] = macd["macdsignal"] / dataframe["close"]
            dataframe[f"%-macd_hist-{period}"] = macd["macdhist"] / dataframe["close"]
        
        # ===== 6. Price Pattern Features =====
        # Returns
        dataframe[f"%-return-{period}"] = dataframe["close"].pct_change(period)
        
        # Distance from high/low
        highest = dataframe["high"].rolling(period).max()
        lowest = dataframe["low"].rolling(period).min()
        dataframe[f"%-dist_high-{period}"] = (highest - dataframe["close"]) / dataframe["close"]
        dataframe[f"%-dist_low-{period}"] = (dataframe["close"] - lowest) / dataframe["close"]
        
        # Price position (0-1 range)
        dataframe[f"%-price_position-{period}"] = (dataframe["close"] - lowest) / (highest - lowest + 1e-10)
        
        return dataframe
    
    def feature_engineering_expand_basic(self, dataframe: DataFrame, 
                                         metadata: dict, **kwargs) -> DataFrame:
        """
        Basic features (not varying with period)
        """
        # ===== Basic Moving Averages =====
        dataframe["%-ema_20"] = ta.EMA(dataframe, timeperiod=20)
        dataframe["%-ema_50"] = ta.EMA(dataframe, timeperiod=50)
        dataframe["%-ema_100"] = ta.EMA(dataframe, timeperiod=100)
        dataframe["%-ema_200"] = ta.EMA(dataframe, timeperiod=200)
        
        # MA alignment state
        dataframe["%-ema_trend"] = (
            (dataframe["%-ema_20"] > dataframe["%-ema_50"]).astype(int) +
            (dataframe["%-ema_50"] > dataframe["%-ema_100"]).astype(int) +
            (dataframe["%-ema_100"] > dataframe["%-ema_200"]).astype(int)
        ) / 3.0
        
        # ===== Volume Analysis =====
        dataframe["%-volume_sma_20"] = dataframe["volume"].rolling(20).mean()
        dataframe["%-volume_ratio"] = dataframe["volume"] / (dataframe["%-volume_sma_20"] + 1e-10)
        
        # ===== Candlestick Patterns =====
        # Body size
        dataframe["%-body_size"] = abs(dataframe["close"] - dataframe["open"]) / dataframe["open"]
        
        # Upper/lower shadows
        dataframe["%-upper_shadow"] = (dataframe["high"] - dataframe[["close", "open"]].max(axis=1)) / dataframe["open"]
        dataframe["%-lower_shadow"] = (dataframe[["close", "open"]].min(axis=1) - dataframe["low"]) / dataframe["open"]
        
        # Candle direction
        dataframe["%-candle_dir"] = (dataframe["close"] > dataframe["open"]).astype(float)
        
        # ===== Time Features =====
        if "date" in dataframe.columns:
            dataframe["%-hour"] = dataframe["date"].dt.hour / 24.0
            dataframe["%-day_of_week"] = dataframe["date"].dt.dayofweek / 7.0
        
        return dataframe
    
    def feature_engineering_standard(self, dataframe: DataFrame, 
                                     metadata: dict, **kwargs) -> DataFrame:
        """
        Standard feature processing
        """
        dataframe = self.feature_engineering_expand_basic(dataframe, metadata, **kwargs)
        
        # ===== Price Normalized Features =====
        # Log returns
        dataframe["%-log_return"] = np.log(dataframe["close"] / dataframe["close"].shift(1))
        
        # Intraday range
        dataframe["%-intraday_range"] = (dataframe["high"] - dataframe["low"]) / dataframe["open"]
        
        # ===== VWAP Deviation =====
        typical_price = (dataframe["high"] + dataframe["low"] + dataframe["close"]) / 3
        vwap = (typical_price * dataframe["volume"]).rolling(20).sum() / dataframe["volume"].rolling(20).sum()
        dataframe["%-vwap_dist"] = (dataframe["close"] - vwap) / vwap
        
        return dataframe
    
    def set_freqai_targets(self, dataframe: DataFrame, 
                          metadata: dict, **kwargs) -> DataFrame:
        """
        Set prediction targets
        
        Target: predict price change direction and magnitude over future N candles
        """
        label_period = self.freqai_info.get("feature_parameters", {}).get(
            "label_period_candles", 8
        )
        
        # Target 1: Returns over next N candles
        future_close = dataframe["close"].shift(-label_period)
        dataframe["&-s_close"] = (future_close - dataframe["close"]) / dataframe["close"]
        
        # Target 2: Max upside over next N candles (optional)
        future_high = dataframe["high"].rolling(label_period).max().shift(-label_period)
        dataframe["&-s_max_up"] = (future_high - dataframe["close"]) / dataframe["close"]
        
        # Target 3: Max downside over next N candles (optional)
        future_low = dataframe["low"].rolling(label_period).min().shift(-label_period)
        dataframe["&-s_max_down"] = (dataframe["close"] - future_low) / dataframe["close"]
        
        return dataframe
    
    # ==================== Strategy Logic ====================
    
    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """Calculate indicators and start FreqAI"""
        # Start FreqAI
        dataframe = self.freqai.start(dataframe, metadata, self)
        
        # Get prediction column
        pred_col = "&-s_close"
        if pred_col in dataframe.columns:
            # Calculate Z-Score of prediction signal
            pred_mean = dataframe[pred_col].rolling(100).mean()
            pred_std = dataframe[pred_col].rolling(100).std()
            dataframe["pred_zscore"] = (dataframe[pred_col] - pred_mean) / (pred_std + 1e-10)
            
            # Trend filter
            dataframe["trend_ema"] = ta.EMA(dataframe["close"], timeperiod=50)
        else:
            dataframe["pred_zscore"] = 0
            dataframe["trend_ema"] = dataframe["close"]
        
        return dataframe
    
    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """Entry signals"""
        # Z-Score threshold
        zscore_threshold = 1.5
        
        # Long entry
        long_conditions = (
            (dataframe["do_predict"] == 1) &
            (dataframe["pred_zscore"] > zscore_threshold) &
            (dataframe["close"] > dataframe["trend_ema"])
        )
        dataframe.loc[long_conditions, ["enter_long", "enter_tag"]] = (1, "multiscale_long")
        
        # Short entry
        short_conditions = (
            (dataframe["do_predict"] == 1) &
            (dataframe["pred_zscore"] < -zscore_threshold) &
            (dataframe["close"] < dataframe["trend_ema"])
        )
        dataframe.loc[short_conditions, ["enter_short", "enter_tag"]] = (1, "multiscale_short")
        
        return dataframe
    
    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """Exit signals"""
        dataframe["exit_long"] = 0
        dataframe["exit_short"] = 0
        return dataframe
    
    def custom_exit(self, pair: str, trade, current_time, current_rate: float,
                    current_profit: float, **kwargs):
        """Custom exit logic"""
        dataframe, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if dataframe.empty:
            return None
        
        last_candle = dataframe.iloc[-1]
        zscore = float(last_candle.get("pred_zscore", 0))
        
        # Signal reversal exit
        if trade.is_short:
            if zscore > 1.0:
                return "signal_reversal"
        else:
            if zscore < -1.0:
                return "signal_reversal"
        
        # Signal decay exit
        if current_profit > 0.01 and abs(zscore) < 0.5:
            return "profit_protect"
        
        return None
    
    def custom_stoploss(self, pair: str, trade, current_time, current_rate: float,
                        current_profit: float, **kwargs) -> float:
        """Dynamic stoploss"""
        if current_profit > 0.03:
            return 0.01
        if current_profit > 0.015:
            return 0.005
        return self.stoploss