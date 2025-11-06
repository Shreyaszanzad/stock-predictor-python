"""
Main entry point for Stock Predictor
"""
import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.data_loader import fetch_stock_data, load_stock_data
from src.preprocess import prepare_features, filter_date_range
from src.model import train_model, predict, backtest, save_model, load_model, train_test_split_data
from src.evaluate import evaluate_backtest, print_metrics, plot_predictions
from src.utils import load_config, ensure_directories, log_message
import pandas as pd
import argparse


def main():
    """Main function to run the stock predictor"""
    parser = argparse.ArgumentParser(description='Stock Price Predictor')
    parser.add_argument('--ticker', type=str, default='^GSPC', help='Stock ticker symbol (default: ^GSPC for S&P 500)')
    parser.add_argument('--period', type=str, default='max', help='Time period for data (default: max)')
    parser.add_argument('--start-date', type=str, default='1990-01-01', help='Start date (YYYY-MM-DD)')
    parser.add_argument('--train', action='store_true', help='Train a new model')
    parser.add_argument('--predict', action='store_true', help='Make predictions')
    parser.add_argument('--backtest', action='store_true', help='Run backtest')
    parser.add_argument('--model-path', type=str, default='saved_models/model.pkl', help='Path to model file')
    parser.add_argument('--data-path', type=str, default='data/raw/stock_data.csv', help='Path to data file')
    
    args = parser.parse_args()
    
    # Load configuration
    config = load_config()
    model_path = config.get('model_path', args.model_path)
    data_path = config.get('data_path', args.data_path)
    
    # Ensure directories exist
    ensure_directories('data/raw', 'data/processed', 'saved_models', 'logs')
    
    print('Stock Predictor starting...')
    log_message("Stock Predictor started")
    
    # Load or fetch data
    if os.path.exists(data_path):
        print(f"Loading data from {data_path}...")
        data = load_stock_data(data_path)
        log_message(f"Data loaded from {data_path}")
    else:
        print(f"Fetching data for {args.ticker}...")
        data = fetch_stock_data(
            ticker=args.ticker,
            period=args.period,
            save_path=data_path
        )
        log_message(f"Data fetched for {args.ticker}")
    
    # Filter by start date
    if args.start_date:
        data = filter_date_range(data, args.start_date)
        print(f"Filtered data from {args.start_date}")
    
    print(f"Data shape: {data.shape}")
    print(f"Data date range: {data.index[0]} to {data.index[-1]}")
    
    # Prepare features
    print("\nPreparing features...")
    data, predictors = prepare_features(data)
    print(f"Number of predictors: {len(predictors)}")
    print(f"Predictors: {predictors[:10]}...")  # Show first 10
    log_message(f"Features prepared with {len(predictors)} predictors")
    
    # Train model
    if args.train or (not args.predict and not args.backtest):
        print("\n" + "="*50)
        print("TRAINING MODEL")
        print("="*50)
        
        # Split data
        train_data, test_data = train_test_split_data(data, test_size=0.2)
        print(f"Training set size: {len(train_data)}")
        print(f"Test set size: {len(test_data)}")
        
        # Train model
        model = train_model(
            train_data,
            predictors,
            n_estimators=200,
            min_samples_split=50,
            random_state=1
        )
        
        # Save model
        save_model(model, model_path)
        log_message(f"Model trained and saved to {model_path}")
        
        # Evaluate on test set
        print("\nEvaluating on test set...")
        # Use probability threshold like in notebook Cell 30
        # First check what probabilities the model is outputting
        proba = model.predict_proba(test_data[predictors])[:, 1]
        print(f"\nProbability statistics:")
        print(f"  Min: {proba.min():.4f}, Max: {proba.max():.4f}, Mean: {proba.mean():.4f}")
        print(f"  Std: {proba.std():.4f}")
        print(f"  Probabilities >= 0.5: {(proba >= 0.5).sum()} out of {len(proba)} ({(proba >= 0.5).sum()/len(proba)*100:.1f}%)")
        print(f"  Probabilities >= 0.6: {(proba >= 0.6).sum()} out of {len(proba)} ({(proba >= 0.6).sum()/len(proba)*100:.1f}%)")
        
        # Try with 0.5 threshold for better balance
        test_predictions = predict(model, test_data, predictors, use_proba=True, threshold=0.5)
        print("\n" + "="*50)
        print("TEST SET RESULTS (Threshold: 0.5)")
        print("="*50)
        print_metrics(test_data["Target"], test_predictions)
        
        # Show class distribution
        print("\nClass Distribution:")
        print(f"  Actual - Up (1): {(test_data['Target'] == 1).sum()} ({(test_data['Target'] == 1).sum()/len(test_data)*100:.1f}%)")
        print(f"  Actual - Down (0): {(test_data['Target'] == 0).sum()} ({(test_data['Target'] == 0).sum()/len(test_data)*100:.1f}%)")
        print(f"  Predicted - Up (1): {(test_predictions == 1).sum()} ({(test_predictions == 1).sum()/len(test_predictions)*100:.1f}%)")
        print(f"  Predicted - Down (0): {(test_predictions == 0).sum()} ({(test_predictions == 0).sum()/len(test_predictions)*100:.1f}%)")
        
        # Plot predictions
        test_results = pd.concat([test_data["Target"], test_predictions], axis=1)
        fig = plot_predictions(test_results, title="Test Set Predictions")
        import matplotlib.pyplot as plt
        plt.show()
    
    # Backtest
    if args.backtest:
        print("\n" + "="*50)
        print("RUNNING BACKTEST")
        print("="*50)
        
        from sklearn.ensemble import RandomForestClassifier
        
        # Create model instance for backtesting
        backtest_model = RandomForestClassifier(
            n_estimators=200,
            min_samples_split=50,
            random_state=1
        )
        
        # Run backtest
        backtest_predictions = backtest(
            data,
            backtest_model,
            predictors,
            start=2500,
            step=250,
            use_proba=True,
            threshold=0.5
        )
        
        if not backtest_predictions.empty:
            # Evaluate backtest
            evaluate_backtest(backtest_predictions, save_plots=True)
            log_message("Backtest completed")
        else:
            print("Backtest produced no predictions")
    
    # Make predictions on latest data
    if args.predict:
        print("\n" + "="*50)
        print("MAKING PREDICTIONS")
        print("="*50)
        
        # Load model
        if os.path.exists(model_path):
            model = load_model(model_path)
        else:
            print(f"Model not found at {model_path}. Please train a model first.")
            return
        
        # Use last portion of data for prediction
        latest_data = data.iloc[-100:].copy()
        predictions = predict(model, latest_data, predictors, use_proba=True, threshold=0.6)
        
        # Combine with actual targets if available
        if "Target" in latest_data.columns:
            results = pd.concat([latest_data["Target"], predictions], axis=1)
            print_metrics(latest_data["Target"], predictions)
            plot_predictions(results, title="Latest Predictions")
        else:
            print("\nPredictions:")
            print(predictions.tail(10))
        
        log_message("Predictions made")
    
    print("\nStock Predictor completed!")
    log_message("Stock Predictor completed")


if __name__ == '__main__':
    main()
