# Stock Price Predictor 📈

A machine learning application that predicts whether stock prices will go up or down using Random Forest Classifier.

## Features

- 📊 Fetch stock data from Yahoo Finance
- 🔄 Create rolling average and trend features
- 🤖 Train Random Forest model
- 📈 Make predictions with probability threshold
- 🔍 Backtest on historical data
- 🎨 Simple web UI with Streamlit

## Installation

1. Clone the repository:
```bash
git clone https://github.com/yourusername/stock-predictor-python.git
cd stock-predictor-python
```

2. Create a virtual environment (recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Web UI (Recommended)

Launch the Streamlit app:
```bash
streamlit run app.py
```

Then open your browser to `http://localhost:8501`

### Command Line

Train a model:
```bash
python main.py --ticker ^GSPC --start-date 1990-01-01 --train
```

Run backtest:
```bash
python main.py --ticker ^GSPC --start-date 1990-01-01 --backtest
```

Make predictions:
```bash
python main.py --ticker ^GSPC --predict
```

## Project Structure

```
stock-predictor-python/
├── app.py                 # Streamlit web UI
├── main.py                # Command-line interface
├── requirements.txt       # Python dependencies
├── README.md             # This file
├── config/
│   └── config.yaml       # Configuration file
├── src/
│   ├── data_loader.py    # Fetch stock data
│   ├── preprocess.py     # Feature engineering
│   ├── model.py          # Model training and prediction
│   ├── evaluate.py       # Evaluation metrics
│   └── utils.py          # Helper functions
├── data/
│   ├── raw/              # Raw stock data
│   └── processed/        # Processed data
├── saved_models/         # Trained models
└── logs/                 # Log files
```

## How It Works

1. **Data Collection**: Fetches historical stock data from Yahoo Finance
2. **Feature Engineering**: Creates rolling average and trend features
3. **Model Training**: Trains a Random Forest Classifier
4. **Prediction**: Uses probability threshold to make binary predictions (up/down)
5. **Backtesting**: Tests model performance on historical data

## Model Details

- **Algorithm**: Random Forest Classifier
- **Features**: Close, Volume, Open, High, Low, and rolling features (2, 5, 60, 250, 1000 day windows)
- **Target**: Binary classification (1 = price goes up tomorrow, 0 = price goes down)
- **Default Parameters**: 
  - n_estimators: 200
  - min_samples_split: 50
  - probability threshold: 0.6

## Example Usage

```python
from src.data_loader import fetch_stock_data
from src.preprocess import prepare_features
from src.model import train_model, predict

# Fetch data
data = fetch_stock_data("AAPL", period="max")

# Prepare features
data, predictors = prepare_features(data)

# Train model
model = train_model(data, predictors)

# Make predictions
predictions = predict(model, data.tail(100), predictors, use_proba=True, threshold=0.6)
```

## Requirements

- Python 3.8+
- pandas
- numpy
- scikit-learn
- yfinance
- matplotlib
- streamlit (for UI)
- pyyaml

See `requirements.txt` for complete list.

## License

MIT License

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## Disclaimer

This project is for educational purposes only. Stock market predictions are inherently uncertain, and past performance does not guarantee future results. Do not use this for actual trading decisions without proper risk management.
