"""
Preprocessing module for cleaning and feature engineering
"""
import pandas as pd
import numpy as np
from typing import List, Optional


def create_target(df: pd.DataFrame, shift: int = -1) -> pd.DataFrame:
    """
    Create target variable (Tomorrow's price and binary target)
    
    Args:
        df: DataFrame with stock data
        shift: Number of periods to shift (default -1 for tomorrow)
    
    Returns:
        DataFrame with 'Tomorrow' and 'Target' columns added
    """
    df = df.copy()
    df["Tomorrow"] = df["Close"].shift(shift)
    df["Target"] = (df["Tomorrow"] > df["Close"]).astype(int)
    return df


def create_rolling_features(
    df: pd.DataFrame,
    horizons: List[int] = [2, 5, 60, 250, 1000]
) -> pd.DataFrame:
    """
    Create rolling average features and trend features
    
    Args:
        df: DataFrame with stock data and Target column
        horizons: List of rolling window sizes
    
    Returns:
        DataFrame with new predictor columns added
    """
    df = df.copy()
    new_predictors = []
    
    for horizon in horizons:
        rolling_averages = df.rolling(horizon).mean()
        
        # Close ratio feature
        ratio_column = f"Close_Ratio_{horizon}"
        df[ratio_column] = df["Close"] / rolling_averages["Close"]
        
        # Trend feature (sum of targets over rolling window)
        trend_column = f"Trend_{horizon}"
        df[trend_column] = df.shift(1).rolling(horizon).sum()["Target"]
        
        new_predictors += [ratio_column, trend_column]
    
    return df, new_predictors


def create_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create additional technical indicators
    
    Args:
        df: DataFrame with stock data
    
    Returns:
        DataFrame with technical indicators added
    """
    df = df.copy()
    
    # Moving averages
    df['MA_5'] = df['Close'].rolling(window=5).mean()
    df['MA_20'] = df['Close'].rolling(window=20).mean()
    df['MA_50'] = df['Close'].rolling(window=50).mean()
    df['MA_200'] = df['Close'].rolling(window=200).mean()
    
    # RSI (Relative Strength Index)
    delta = df['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df['RSI'] = 100 - (100 / (1 + rs))
    
    # MACD
    exp1 = df['Close'].ewm(span=12, adjust=False).mean()
    exp2 = df['Close'].ewm(span=26, adjust=False).mean()
    df['MACD'] = exp1 - exp2
    df['MACD_Signal'] = df['MACD'].ewm(span=9, adjust=False).mean()
    df['MACD_Hist'] = df['MACD'] - df['MACD_Signal']
    
    # Bollinger Bands
    df['BB_Middle'] = df['Close'].rolling(window=20).mean()
    bb_std = df['Close'].rolling(window=20).std()
    df['BB_Upper'] = df['BB_Middle'] + (bb_std * 2)
    df['BB_Lower'] = df['BB_Middle'] - (bb_std * 2)
    df['BB_Width'] = df['BB_Upper'] - df['BB_Lower']
    df['BB_Position'] = (df['Close'] - df['BB_Lower']) / (df['BB_Upper'] - df['BB_Lower'])
    
    # Volume indicators
    df['Volume_MA'] = df['Volume'].rolling(window=20).mean()
    df['Volume_Ratio'] = df['Volume'] / df['Volume_MA']
    
    # Price change features
    df['Price_Change'] = df['Close'].pct_change()
    df['High_Low_Ratio'] = df['High'] / df['Low']
    df['Close_Open_Ratio'] = df['Close'] / df['Open']
    
    return df


def prepare_features(
    df: pd.DataFrame,
    predictors: Optional[List[str]] = None
) -> tuple:
    """
    Prepare features for model training (matches notebook exactly)
    
    Args:
        df: DataFrame with stock data
        predictors: List of predictor column names (if None, will use default)
    
    Returns:
        Tuple of (DataFrame with features, list of predictor names)
    """
    df = df.copy()
    
    # Create target
    df = create_target(df)
    
    # Create rolling features (matches notebook Cell 26)
    df, rolling_predictors = create_rolling_features(df)
    
    # Default predictors if not specified (matches notebook)
    if predictors is None:
        predictors = ["Close", "Volume", "Open", "High", "Low"]
        predictors.extend(rolling_predictors)
    
    # Remove rows with NaN values (matches notebook Cell 27)
    df = df.dropna()
    
    return df, predictors


def filter_date_range(df: pd.DataFrame, start_date: str, end_date: Optional[str] = None) -> pd.DataFrame:
    """
    Filter DataFrame by date range
    
    Args:
        df: DataFrame with datetime index
        start_date: Start date in YYYY-MM-DD format
        end_date: End date in YYYY-MM-DD format (optional)
    
    Returns:
        Filtered DataFrame
    """
    df = df.copy()
    # Ensure index is timezone-naive DatetimeIndex
    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index, utc=True)
    
    # Remove timezone if present (convert to UTC first if needed, then remove)
    if df.index.tz is not None:
        df.index = df.index.tz_convert('UTC').tz_localize(None)
    else:
        # Ensure it's properly formatted as DatetimeIndex
        df.index = pd.DatetimeIndex(df.index)
    
    # Create timezone-naive comparison timestamps
    start_ts = pd.Timestamp(start_date)
    if start_ts.tz is not None:
        start_ts = start_ts.tz_localize(None)
    
    # Use boolean indexing
    mask = df.index >= start_ts
    if end_date:
        end_ts = pd.Timestamp(end_date)
        if end_ts.tz is not None:
            end_ts = end_ts.tz_localize(None)
        mask = mask & (df.index <= end_ts)
    return df[mask]
