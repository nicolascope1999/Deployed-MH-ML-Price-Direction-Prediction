# Engineered Features — Pseudocode Reference

Below is concise pseudocode grouped by feature category. Each actual feature name is highlighted in **bold**.

## 1. Basic Price Transformations
- **Percentage_Change** = Close.pct_change()
- **Log_Return** = log(Close / Close.shift(1))
- **Price_Diff** = Close.diff()
- **Open_Close_Diff** = Close - Open
- **High_Low_Diff** = High - Low
- **High_Close_Ratio** = High / Close
- **Low_Close_Ratio** = Low / Close
- **Open_Close_Ratio** = Open / Close
- **Candle_Range** = High - Low
- **Body_Size** = abs(Close - Open)
- **Upper_Shadow** = High - max(Open, Close)
- **Lower_Shadow** = min(Open, Close) - Low
- **Body_To_Range_Ratio** = Body_Size / Candle_Range

## 2. Moving Averages & Derivatives
For period in [5, 10, 20, 50, 100]:
- **SMA_{period}** = rolling_mean(Close, period)
- **SMA_Dist_{period}** = (Close - SMA_{period}) / SMA_{period} * 100
- **EMA_{period}** = ewm_mean(Close, span=period)
- **EMA_Dist_{period}** = (Close - EMA_{period}) / EMA_{period} * 100

MACD:
- **MACD_Line** = EMA(close,12) - EMA(close,26)
- **MACD_Signal** = EMA(MACD_Line,9)
- **MACD_Histogram** = MACD_Line - MACD_Signal
- **MACD_CrossAbove** = (MACD_Line > MACD_Signal) and cross_from_below -> 1/0
- **MACD_CrossBelow** = (MACD_Line < MACD_Signal) and cross_from_above -> 1/0

Crossovers:
- **SMA_5_10_Cross**, **SMA_10_20_Cross** = detect_simple_crossovers(SMA_x, SMA_y)

TEMA for period in [10,20,50]:
- **TEMA_{period}** = 3*EMA1 - 3*EMA2 + EMA3
- **TEMA_Dist_{period}** = (Close - TEMA_{period}) / TEMA_{period} * 100

Bollinger (period=20):
- **BB_Middle_20** = rolling_mean(Close,20)
- **BB_Std_20** = rolling_std(Close,20)
- **BB_Upper_20**, **BB_Lower_20**, **BB_Width_20**, **BB_Pct_B_20**

## 3. Volatility Indicators
ATR for period in [14,20]:
- compute true_range = max(High-Low, abs(High-Close.shift(1)), abs(Low-Close.shift(1)))
- **ATR_{period}** = rolling_mean(true_range, period)
- **ATR_Ratio_{period}** = ATR_{period} / Close * 100

Volatility:
For period in [5,10,20,50]:
- **Volatility_{period}** = rolling_std(pct_change(Close), period) * sqrt(period)
- **Normalized_Vol_{period}** = Volatility_{period} / rolling_mean(Volatility_{period},100)

Other:
- **GK_Volatility** = Garman-Klass estimator (using log(High/Low), log(Close/Open))
- **Parkinson_Vol** = Parkinson estimator
- **Chaikin_Vol_{period}** for period in [10,20]

## 4. Momentum Indicators
RSI for period in [2,7,14,21]:
- delta = Close.diff()
- avg_gain = rolling_mean(max(delta,0), period)
- avg_loss = rolling_mean(max(-delta,0), period)
- **RSI_{period}** = 100 - 100/(1 + avg_gain/avg_loss)

Stochastic for period in [14,21]:
- **Stoch_K_{period}** = 100 * (Close - rolling_min(Low,period)) / (rolling_max(High,period) - rolling_min(Low,period))
- **Stoch_D_{period}** = rolling_mean(Stoch_K_{period}, 3)

ROC:
For period in [5,10,20]:
- **ROC_{period}** = (Close / Close.shift(period) - 1) * 100

Williams %R:
For period in [14,20]:
- **Williams_R_{period}** = -100 * (rolling_max(High,period) - Close) / (rolling_max(High,period) - rolling_min(Low,period))

CCI (period=20):
- **CCI_20** = (typical_price - rolling_mean(tp,20)) / (0.015 * mad(tp,20))

## 5. Trend Indicators
ADX (period=14) and DMI:
- compute plus_di, minus_di via directional movement smoothing
- **ADX_14**, **Plus_DI_14**, **Minus_DI_14**, **DI_Diff_14**
- **DMI_14** = abs(Plus_DI_14 - Minus_DI_14) / (Plus_DI_14 + Minus_DI_14) * 100

## 6. Volume Indicators (two modes)

If tick-volume mode (volume_type_ticker = True):
- **Tick_Volume** = Volume
- **Partial_Bar_Flag** = Tick_Volume < EXPECTED_TICKS_PER_HOUR
- **TickVol_RollMean_20**, **TickVol_RollStd_20**, **TickVol_Z_20**
- **TickVol_Relative_24** = Tick_Volume / rolling_mean(Tick_Volume,24)
- **TickVol_Log1p** = log1p(Tick_Volume)
- **OBV_TickDev** = cumsum(sign(Close.diff()) * (Tick_Volume - TickVol_RollMean_20))
- **CMF_20_tick**, **Volume_Osc_tick_{s}_{l}**, **Volume_ROC_tick_{period}**
- **TickVol_Clipped** = clip(Tick_Volume, lower=1, upper=quantile(0.99))

Else (trading volume):
- **OBV_Change**, **OBV**
- **CMF_20**
- **Volume_Osc_{s}_{l}**, **Volume_ROC_{period}**
- **PSAR**, **PSAR_Dist**, **PSAR_Bull** (via psar algorithm)

## 7. Statistical & Pattern Features
For period in [20,50]:
- **Returns_Skewness_{period}** = rolling_skew(Percentage_Change, period)
- **Returns_Kurtosis_{period}** = rolling_kurt(Percentage_Change, period)
- **Price_Z_Score_{period}** = (Close - rolling_mean(Close,period)) / rolling_std(Close,period)
- **Returns_Z_Score_{period}** = (Percentage_Change - rolling_mean(Percentage_Change,period)) / rolling_std(Percentage_Change,period)

Autocorrelation:
For period in [5,10]:
- **Autocorr_{period}** = rolling(window=period*2).apply(autocorr_lag(period))

## Target Rule (as used in training)
Inputs: lookback = 20, prediction_horizon = 5, multiplier = 1
- vol = rolling_std(Percentage_Change, lookback)
- future_return = Close.pct_change(prediction_horizon).shift(-prediction_horizon)
- upper = vol * multiplier
- lower = -vol * multiplier
- Initialize **Target** = 2  # sideways
- If future_return > upper: **Target** = 1  # up
- If future_return < lower: **Target** = 0  # down
- Drop last prediction_horizon rows to avoid lookahead bias

# Notes
- Feature name patterns use placeholders like **SMA_{period}** to indicate repeated features created in loops.
- Use min_periods and safe division (replace 0 with nan) in rolling operations as in code to avoid divide-by-zero.
- This file is a compact reference — refer to MH_feature_engineering_baseline.py for exact implementation details.
