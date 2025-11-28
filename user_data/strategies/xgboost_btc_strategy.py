import logging
from functools import reduce
import numpy as np
import pandas as pd
from pandas import DataFrame
import talib.abstract as ta
from scipy import stats
from scipy.signal import find_peaks
from scipy.stats import entropy
import pywt
from datetime import datetime

from freqtrade.strategy import IStrategy, merge_informative_pair
from freqtrade.strategy import CategoricalParameter, DecimalParameter, IntParameter

logger = logging.getLogger(__name__)


class XGBoostAdvancedFreqAI(IStrategy):
    """
    FreqAI驱动的XGBoost策略 - 使用最先进的市场微观结构指标
    
    核心创新指标：
    1. 订单流失衡 (Order Flow Imbalance)
    2. VPIN - 成交量同步概率
    3. 小波变换特征
    4. 赫斯特指数 (趋势强度)
    5. 分形维度
    6. 市场微观结构噪音
    7. Kyle's Lambda (价格影响)
    8. 流动性指标
    9. 挤压动量
    10. 状态检测 (Regime Detection)
    """

    # 策略基础配置
    minimal_roi = {"0": 0.05, "30": 0.03, "60": 0.015, "120": 0}
    stoploss = -0.05
    trailing_stop = True
    trailing_stop_positive = 0.01
    trailing_stop_positive_offset = 0.02
    
    # FreqAI配置
    process_only_new_candles = True
    use_exit_signal = True
    startup_candle_count = 10000
    can_short = True

    # 时间框架
    timeframe = '5m'
    informative_timeframes = ['15m', '1h']

    # FreqAI特定参数
    freqai_info = {
        "enabled": True,
        "purge_old_models": 2,
        "train_period_days": 30,
        "backtest_period_days": 7,
        "identifier": "XGBoostAdvanced",
        "feature_parameters": {
            "include_timeframes": ['5m', '15m', '1h'],
            "include_corr_pairlist": [],
            "label_period_candles": 24,
            "include_shifted_candles": 2,
            "DI_threshold": 0.9,
            "weight_factor": 0.9,
            "principal_component_analysis": False,
            "use_SVM_to_remove_outliers": True,
            "svm_params": {
                "shuffle": False,
                "nu": 0.1
            },
            "stratify_training_data": 0,
            "indicator_max_period_candles": 20,
            "indicator_periods_candles": [10, 20, 50]
        },
        "model_training_parameters": {
            "n_estimators": 500,
            "max_depth": 8,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "gamma": 0.1,
            "reg_alpha": 0.1,
            "reg_lambda": 1.0,
            "random_state": 42,
            "tree_method": "hist"
        }
    }

    def feature_engineering_expand_all(self, dataframe: DataFrame, period: int,
                                       metadata: dict, **kwargs) -> DataFrame:
        """
        FreqAI会为每个周期调用此函数
        在这里计算最先进的技术指标
        """
        df = dataframe.copy()
        
        # ===== 1. 订单流失衡 (Order Flow Imbalance) =====
        df[f'buy_volume_{period}'] = df['volume'] * (df['close'] > df['open']).astype(int)
        df[f'sell_volume_{period}'] = df['volume'] * (df['close'] <= df['open']).astype(int)
        df[f'order_flow_imbalance_{period}'] = (
            (df[f'buy_volume_{period}'] - df[f'sell_volume_{period}']) / 
            (df[f'buy_volume_{period}'] + df[f'sell_volume_{period}'] + 1e-10)
        )
        
        # ===== 2. VPIN (Volume-Synchronized Probability of Informed Trading) =====
        volume_bucket = df['volume'].rolling(window=period).sum() / period
        df[f'vpin_{period}'] = abs(df[f'order_flow_imbalance_{period}']).rolling(window=period).mean()
        
        # ===== 3. 市场Delta (买卖压力) =====
        df[f'market_delta_{period}'] = (
            (df['close'] - df['open']) / (df['high'] - df['low'] + 1e-10)
        ).rolling(window=period).mean()
        
        # ===== 4. VWAP偏离度 =====
        df[f'vwap_{period}'] = (df['close'] * df['volume']).rolling(window=period).sum() / \
                                df['volume'].rolling(window=period).sum()
        df[f'vwap_deviation_{period}'] = (df['close'] - df[f'vwap_{period}']) / df[f'vwap_{period}']
        
        vwap_std = ((df['close'] - df[f'vwap_{period}'])**2 * df['volume']).rolling(window=period).sum()
        vwap_std = np.sqrt(vwap_std / df['volume'].rolling(window=period).sum())
        df[f'vwap_z_score_{period}'] = (df['close'] - df[f'vwap_{period}']) / (vwap_std + 1e-10)
        
        # ===== 5. Kyle's Lambda (价格影响系数) =====
        returns = df['close'].pct_change()
        signed_volume = df['volume'] * np.sign(df['close'] - df['open'])
        df[f'kyles_lambda_{period}'] = (
            returns.rolling(window=period).cov(signed_volume) / 
            signed_volume.rolling(window=period).var()
        )
        
        # ===== 6. Amihud流动性指标 =====
        df[f'amihud_illiquidity_{period}'] = (
            abs(returns) / (df['volume'] + 1e-10)
        ).rolling(window=period).mean()
        
        # ===== 7. 赫斯特指数 (Hurst Exponent) - 趋势强度 =====
        def hurst_exponent(ts, max_lag=20):
            lags = range(2, max_lag)
            tau = [np.std(np.subtract(ts[lag:], ts[:-lag])) for lag in lags]
            return np.polyfit(np.log(lags), np.log(tau), 1)[0]
        
        df[f'hurst_{period}'] = df['close'].rolling(window=period).apply(
            lambda x: hurst_exponent(x.values) if len(x) >= 20 else np.nan,
            raw=False
        )
        
        # ===== 8. 分形维度 (Fractal Dimension) =====
        def fractal_dimension(ts):
            n = len(ts)
            if n < 2:
                return np.nan
            max_val = np.max(ts)
            min_val = np.min(ts)
            if max_val == min_val:
                return 1.0
            length = np.sum(np.abs(np.diff(ts)))
            return np.log(length) / np.log(2 * (max_val - min_val) / n)
        
        df[f'fractal_dim_{period}'] = df['close'].rolling(window=period).apply(
            lambda x: fractal_dimension(x.values),
            raw=False
        )
        
        # ===== 9. 信息熵 (Entropy) =====
        def price_entropy(prices, bins=10):
            if len(prices) < bins:
                return np.nan
            hist, _ = np.histogram(prices, bins=bins)
            hist = hist / np.sum(hist)
            return entropy(hist + 1e-10)
        
        df[f'entropy_{period}'] = df['close'].rolling(window=period).apply(
            lambda x: price_entropy(x.values),
            raw=False
        )
        
        # ===== 10. Choppiness Index (震荡指数) =====
        tr = pd.DataFrame()
        tr['h-l'] = df['high'] - df['low']
        tr['h-pc'] = abs(df['high'] - df['close'].shift())
        tr['l-pc'] = abs(df['low'] - df['close'].shift())
        true_range = tr.max(axis=1)
        
        atr_sum = true_range.rolling(window=period).sum()
        high_low_range = df['high'].rolling(window=period).max() - df['low'].rolling(window=period).min()
        df[f'choppiness_{period}'] = 100 * np.log10(atr_sum / high_low_range) / np.log10(period)
        
        # ===== 11. Squeeze Momentum (挤压动量) =====
        # 布林带
        basis = df['close'].rolling(window=20).mean()
        std = df['close'].rolling(window=20).std()
        upper_bb = basis + 2 * std
        lower_bb = basis - 2 * std
        
        # Keltner通道
        atr = true_range.rolling(window=20).mean()
        upper_kc = df['close'].rolling(window=20).mean() + 1.5 * atr
        lower_kc = df['close'].rolling(window=20).mean() - 1.5 * atr
        
        # 挤压条件
        squeeze_on = (lower_bb > lower_kc) & (upper_bb < upper_kc)
        
        # 动量
        highest = df['high'].rolling(window=period).max()
        lowest = df['low'].rolling(window=period).min()
        avg_hl = (highest + lowest) / 2
        avg_close = df['close'].rolling(window=period).mean()
        df[f'squeeze_momentum_{period}'] = df['close'] - (avg_hl + avg_close) / 2
        df[f'squeeze_on_{period}'] = squeeze_on.astype(int)
        
        # ===== 12. 市场状态检测 (Regime Detection) =====
        # 基于波动率聚类
        volatility = returns.rolling(window=period).std()
        vol_ma = volatility.rolling(window=period).mean()
        df[f'volatility_regime_{period}'] = (volatility / vol_ma).apply(
            lambda x: 2 if x > 1.5 else (1 if x > 0.5 else 0)  # 2=高波动, 1=正常, 0=低波动
        )
        
        # ===== 13. Roll测度 (价差估计) =====
        price_changes = df['close'].diff()
        df[f'roll_measure_{period}'] = -price_changes.rolling(window=period).apply(
            lambda x: np.sqrt(-np.cov(x[:-1], x[1:])[0, 1]) if len(x) > 1 else np.nan,
            raw=False
        )
        
        # ===== 14. Corwin-Schultz价差估计 =====
        high_low_ratio = np.log(df['high'] / df['low'])**2
        beta = high_low_ratio.rolling(window=2).sum()
        gamma = np.log((df['high'].rolling(2).max() / df['low'].rolling(2).min()))**2
        alpha = (np.sqrt(2 * beta) - np.sqrt(beta)) / (3 - 2*np.sqrt(2))
        df[f'spread_estimate_{period}'] = 2 * (np.exp(alpha) - 1) / (1 + np.exp(alpha))
        
        # ===== 15. 趋势强度指数 =====
        price_diff = df['close'] - df['close'].shift(period)
        abs_price_change = abs(df['close'].diff()).rolling(window=period).sum()
        df[f'trend_intensity_{period}'] = abs(price_diff) / abs_price_change
        
        # ===== 16. Z-Score标准化价格 =====
        price_mean = df['close'].rolling(window=period).mean()
        price_std = df['close'].rolling(window=period).std()
        df[f'price_z_score_{period}'] = (df['close'] - price_mean) / (price_std + 1e-10)
        
        # ===== 17. 成交量异常检测 =====
        vol_mean = df['volume'].rolling(window=period).mean()
        vol_std = df['volume'].rolling(window=period).std()
        df[f'volume_z_score_{period}'] = (df['volume'] - vol_mean) / (vol_std + 1e-10)
        
        # ===== 18. 价格加速度 =====
        velocity = df['close'].diff()
        df[f'acceleration_{period}'] = velocity.diff().rolling(window=period).mean()
        
        # ===== 19. 相对强度 (多时间框架) =====
        df[f'relative_strength_{period}'] = (
            df['close'] / df['close'].rolling(window=period).mean() - 1
        )
        
        # ===== 20. Efficiency Ratio (效率比率) =====
        net_change = abs(df['close'] - df['close'].shift(period))
        total_change = abs(df['close'].diff()).rolling(window=period).sum()
        df[f'efficiency_ratio_{period}'] = net_change / (total_change + 1e-10)
        
        return df

    def feature_engineering_expand_basic(self, dataframe: DataFrame, metadata: dict, **kwargs) -> DataFrame:
        """
        基础特征 - 只计算一次
        """
        df = dataframe.copy()
        
        # ===== 小波变换特征 (Wavelet Transform) =====
        try:
            coeffs = pywt.wavedec(df['close'].ffill().values, 'db4', level=3) # <-- 移除 method='ffill'
            # 提取近似系数和细节系数
            df['wavelet_approx'] = np.pad(coeffs[0], (0, len(df) - len(coeffs[0])), 'edge')
            df['wavelet_detail_1'] = np.pad(coeffs[1], (0, len(df) - len(coeffs[1])), 'edge')
            df['wavelet_detail_2'] = np.pad(coeffs[2], (0, len(df) - len(coeffs[2])), 'edge')
        except:
            df['wavelet_approx'] = 0
            df['wavelet_detail_1'] = 0
            df['wavelet_detail_2'] = 0
        
        # ===== 高低点检测 =====
        peaks_high, _ = find_peaks(df['high'].values, distance=5)
        peaks_low, _ = find_peaks(-df['low'].values, distance=5)
        
        df['is_peak_high'] = 0
        df['is_peak_low'] = 0
        df.loc[df.index[peaks_high], 'is_peak_high'] = 1
        df.loc[df.index[peaks_low], 'is_peak_low'] = 1
        
        # ===== 时间特征 =====
        df['hour'] = df['date'].dt.hour
        df['day_of_week'] = df['date'].dt.dayofweek
        df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
        df['dow_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
        df['dow_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
        
        return df

    def feature_engineering_standard(self, dataframe: DataFrame, metadata: dict, **kwargs) -> DataFrame:
        """
        标准特征工程 - FreqAI会自动调用
        """
        df = dataframe.copy()
        
        # 基础特征
        df = self.feature_engineering_expand_basic(df, metadata, **kwargs)
        
        # 为每个周期计算高级指标
        for period in self.freqai_info["feature_parameters"]["indicator_periods_candles"]:
            df = self.feature_engineering_expand_all(df, period, metadata, **kwargs)
        
        return df

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """
        添加所有指标 - FreqAI会使用这些特征
        """
        # 修正后的标准 FreqAI 调用，先执行特征工程，再启动模型
        dataframe = self.feature_engineering_standard(dataframe, metadata) # <-- 确保先生成特征
        dataframe = self.freqai.start(dataframe, metadata, self)          # <-- 启动 FreqAI 核心
        
        return dataframe

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """
        定义入场条件
        """
        # 使用FreqAI的预测
        dataframe.loc[
            (
                (dataframe['do_predict'] == 1) &
                (dataframe['&-s_close'] > 0)  # FreqAI预测上涨
            ),
            ['enter_long', 'enter_tag']
        ] = (1, 'long_signal')

        dataframe.loc[
            (
                (dataframe['do_predict'] == 1) &
                (dataframe['&-s_close'] < 0)  # FreqAI预测下跌
            ),
            ['enter_short', 'enter_tag']
        ] = (1, 'short_signal')

        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """
        定义出场条件
        """
        dataframe.loc[
            (
                (dataframe['do_predict'] == 1) &
                (dataframe['&-s_close'] < 0)
            ),
            ['exit_long', 'exit_tag']
        ] = (1, 'exit_long_signal')

        dataframe.loc[
            (
                (dataframe['do_predict'] == 1) &
                (dataframe['&-s_close'] > 0)
            ),
            ['exit_short', 'exit_tag']
        ] = (1, 'exit_short_signal')

        return dataframe
    def leverage(self, pair: str, current_time: datetime, current_rate: float,
                 proposed_leverage: float, max_leverage: float, entry_tag: str, 
                 side: str, **kwargs) -> float:
        """
        动态杠杆 - 根据市场状态调整
        """
        return 1.0  # 保守起见使用1倍杠杆
        return 1.0  # 保守起见使用1倍杠杆


# ================ 配置文件模板 ================
"""
将以下配置添加到你的 config.json 中:

{
    "strategy": "XGBoostAdvancedFreqAI",
    "timeframe": "5m",
    "freqai": {
        "enabled": true,
        "purge_old_models": 2,
        "train_period_days": 30,
        "backtest_period_days": 7,
        "identifier": "XGBoostAdvanced",
        "feature_parameters": {
            "include_timeframes": ["5m", "15m", "1h"],
            "include_corr_pairlist": [],
            "label_period_candles": 24,
            "include_shifted_candles": 2,
            "DI_threshold": 0.9,
            "weight_factor": 0.9,
            "principal_component_analysis": false,
            "use_SVM_to_remove_outliers": true,
            "svm_params": {
                "shuffle": false,
                "nu": 0.1
            },
            "stratify_training_data": 0,
            "indicator_max_period_candles": 20,
            "indicator_periods_candles": [10, 20, 50]
        },
        "data_split_parameters": {
            "test_size": 0.25,
            "shuffle": false
        },
        "model_training_parameters": {
            "n_estimators": 500,
            "max_depth": 8,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "gamma": 0.1,
            "reg_alpha": 0.1,
            "reg_lambda": 1.0
        }
    }
}

运行命令:
# 回测
freqtrade backtesting --strategy XGBoostAdvancedFreqAI --timerange 20240101-20241130 --freqai-model XGBoostRegressor

# 实时交易
freqtrade trade --strategy XGBoostAdvancedFreqAI --freqai-model XGBoostRegressor

依赖安装:
pip install freqtrade[freqai]
pip install xgboost catboost lightgbm
pip install PyWavelets scipy
"""