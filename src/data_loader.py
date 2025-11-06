"""
Data loader module for fetching stock data using yfinance
"""
import yfinance as yf
import pandas as pd
import os
from typing import Optional, Tuple
from datetime import datetime


def fetch_stock_data(
    ticker: str,
    period: str = "max",
    start: Optional[str] = None,
    end: Optional[str] = None,
    save_path: Optional[str] = None
) -> pd.DataFrame:
    """
    Fetch stock data from Yahoo Finance
    
    Args:
        ticker: Stock ticker symbol (e.g., 'AAPL', '^GSPC' for S&P 500)
        period: Valid periods: 1d, 5d, 1mo, 3mo, 6mo, 1y, 2y, 5y, 10y, ytd, max
        start: Start date in YYYY-MM-DD format (optional, overrides period)
        end: End date in YYYY-MM-DD format (optional)
        save_path: Path to save the data as CSV (optional)
    
    Returns:
        DataFrame with stock data (Open, High, Low, Close, Volume, Dividends, Stock Splits)
    """
    try:
        stock = yf.Ticker(ticker)
        
        if start and end:
            data = stock.history(start=start, end=end)
        elif start:
            data = stock.history(start=start)
        else:
            data = stock.history(period=period)
        
        if data.empty:
            raise ValueError(f"No data retrieved for ticker {ticker}")
        
        # Remove Dividends and Stock Splits columns if they exist
        if "Dividends" in data.columns:
            data = data.drop(columns=["Dividends"])
        if "Stock Splits" in data.columns:
            data = data.drop(columns=["Stock Splits"])
        
        # Save to file if path provided
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            data.to_csv(save_path)
            print(f"Data saved to {save_path}")
        
        return data
    
    except Exception as e:
        print(f"Error fetching data for {ticker}: {str(e)}")
        raise


def load_stock_data(file_path: str) -> pd.DataFrame:
    """
    Load stock data from CSV file
    
    Args:
        file_path: Path to CSV file
    
    Returns:
        DataFrame with stock data
    """
    try:
        data = pd.read_csv(file_path, index_col=0, parse_dates=True)
        return data
    except Exception as e:
        print(f"Error loading data from {file_path}: {str(e)}")
        raise


def get_multiple_stocks(
    tickers: list,
    period: str = "max",
    start: Optional[str] = None,
    end: Optional[str] = None
) -> pd.DataFrame:
    """
    Fetch data for multiple stocks
    
    Args:
        tickers: List of ticker symbols
        period: Valid periods: 1d, 5d, 1mo, 3mo, 6mo, 1y, 2y, 5y, 10y, ytd, max
        start: Start date in YYYY-MM-DD format (optional)
        end: End date in YYYY-MM-DD format (optional)
    
    Returns:
        DataFrame with multi-index columns (ticker, metric)
    """
    try:
        if start and end:
            data = yf.download(tickers, start=start, end=end, group_by='ticker')
        elif start:
            data = yf.download(tickers, start=start, group_by='ticker')
        else:
            data = yf.download(tickers, period=period, group_by='ticker')
        
        return data
    except Exception as e:
        print(f"Error fetching data for multiple tickers: {str(e)}")
        raise
