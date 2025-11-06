# Quick Start Guide 🚀

## Run the Web UI

1. **Start Streamlit app:**
   ```bash
   streamlit run app.py
   ```

2. **Open your browser:**
   - The app will automatically open at `http://localhost:8501`
   - Or manually navigate to that URL

3. **Use the app:**
   - Enter a stock ticker (e.g., `^GSPC` for S&P 500, `AAPL` for Apple)
   - Adjust model parameters in the sidebar
   - Click "Fetch Data & Train Model" to train and see predictions
   - Use the "Backtest" tab to test on historical data

## Run from Command Line

**Train a model:**
```bash
python main.py --ticker ^GSPC --start-date 1990-01-01 --train
```

**Run backtest:**
```bash
python main.py --ticker ^GSPC --start-date 1990-01-01 --backtest
```

**Make predictions:**
```bash
python main.py --ticker ^GSPC --predict
```

## Example Tickers

- `^GSPC` - S&P 500 Index
- `AAPL` - Apple Inc.
- `MSFT` - Microsoft
- `GOOGL` - Alphabet (Google)
- `TSLA` - Tesla
- `AMZN` - Amazon

## Troubleshooting

**If Streamlit doesn't start:**
- Make sure you installed dependencies: `pip install -r requirements.txt`
- Check if port 8501 is available

**If data fetch fails:**
- Check your internet connection
- Verify the ticker symbol is correct
- Some tickers may not be available on Yahoo Finance

**If model training is slow:**
- Reduce `n_estimators` in the sidebar
- Use a shorter date range
- The first run will be slower (downloading data)

