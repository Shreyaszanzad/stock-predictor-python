"""
Simple Streamlit UI for Stock Predictor
"""
import streamlit as st
import pandas as pd
import sys
import os
import matplotlib.pyplot as plt
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.data_loader import fetch_stock_data
from src.preprocess import prepare_features, filter_date_range
from src.model import train_model, predict, backtest, save_model, load_model, train_test_split_data
from src.evaluate import print_metrics, plot_predictions, calculate_metrics
from src.utils import ensure_directories
from sklearn.ensemble import RandomForestClassifier

# Page config
st.set_page_config(page_title="Stock Predictor", page_icon="📈", layout="wide")

st.title("📈 Stock Price Predictor")
st.markdown("Predict whether stock prices will go up or down using Machine Learning")

# Sidebar for inputs
st.sidebar.header("Settings")

ticker = st.sidebar.text_input("Stock Ticker", value="^GSPC", help="Use ^GSPC for S&P 500, AAPL for Apple, etc.")
start_date = st.sidebar.text_input("Start Date", value="1990-01-01", help="Format: YYYY-MM-DD")
n_estimators = st.sidebar.slider("Number of Trees", 100, 500, 200)
min_samples_split = st.sidebar.slider("Min Samples Split", 10, 100, 50)
threshold = st.sidebar.slider("Probability Threshold", 0.0, 1.0, 0.5, 0.05)

# Main content
tab1, tab2, tab3 = st.tabs(["Train & Predict", "Backtest", "About"])

with tab1:
    st.header("Train Model and Make Predictions")
    
    if st.button("Fetch Data & Train Model"):
        with st.spinner("Fetching data and training model..."):
            try:
                # Ensure directories exist
                ensure_directories('data/raw', 'data/processed', 'saved_models', 'logs')
                
                # Fetch data
                st.info(f"Fetching data for {ticker}...")
                data = fetch_stock_data(ticker=ticker, period="max")
                
                # Filter by start date
                data = filter_date_range(data, start_date)
                st.success(f"Data loaded: {len(data)} rows from {data.index[0].date()} to {data.index[-1].date()}")
                
                # Prepare features
                st.info("Preparing features...")
                data, predictors = prepare_features(data)
                st.success(f"Features prepared: {len(predictors)} predictors")
                
                # Split data
                train_data, test_data = train_test_split_data(data, test_size=0.2)
                st.info(f"Training set: {len(train_data)} rows, Test set: {len(test_data)} rows")
                
                # Train model
                st.info("Training model...")
                model = train_model(
                    train_data,
                    predictors,
                    n_estimators=n_estimators,
                    min_samples_split=min_samples_split,
                    random_state=1
                )
                
                # Save model
                model_path = "saved_models/model.pkl"
                save_model(model, model_path)
                st.success("Model trained and saved!")
                
                # Make predictions
                st.info("Making predictions on test set...")
                test_predictions = predict(model, test_data, predictors, use_proba=True, threshold=threshold)
                
                # Show probability statistics
                proba = model.predict_proba(test_data[predictors])[:, 1]
                st.subheader("Probability Statistics")
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Min", f"{proba.min():.4f}")
                with col2:
                    st.metric("Max", f"{proba.max():.4f}")
                with col3:
                    st.metric("Mean", f"{proba.mean():.4f}")
                with col4:
                    st.metric("Std", f"{proba.std():.4f}")
                
                st.info(f"Predictions >= {threshold}: {(proba >= threshold).sum()} out of {len(proba)} ({(proba >= threshold).sum()/len(proba)*100:.1f}%)")
                
                # Show metrics
                st.subheader("Model Performance")
                metrics_text = []
                metrics = calculate_metrics(test_data["Target"], test_predictions)
                for metric, value in metrics.items():
                    metrics_text.append(f"**{metric.upper()}**: {value:.4f}")
                st.markdown(" | ".join(metrics_text))
                
                # Show prediction distribution
                col1, col2 = st.columns(2)
                with col1:
                    st.write("**Prediction Distribution:**")
                    st.write(test_predictions.value_counts())
                    st.write(f"Up (1): {(test_predictions == 1).sum()} ({(test_predictions == 1).sum()/len(test_predictions)*100:.1f}%)")
                    st.write(f"Down (0): {(test_predictions == 0).sum()} ({(test_predictions == 0).sum()/len(test_predictions)*100:.1f}%)")
                with col2:
                    st.write("**Actual Target Distribution:**")
                    st.write(test_data["Target"].value_counts())
                    st.write(f"Up (1): {(test_data['Target'] == 1).sum()} ({(test_data['Target'] == 1).sum()/len(test_data)*100:.1f}%)")
                    st.write(f"Down (0): {(test_data['Target'] == 0).sum()} ({(test_data['Target'] == 0).sum()/len(test_data)*100:.1f}%)")
                
                # Plot
                st.subheader("Predictions vs Actual")
                test_results = pd.concat([test_data["Target"], test_predictions], axis=1)
                fig = plot_predictions(test_results, title="Test Set Predictions", save_path=None)
                st.pyplot(fig)
                
            except Exception as e:
                st.error(f"Error: {str(e)}")
                st.exception(e)

with tab2:
    st.header("Backtest Model")
    
    if st.button("Run Backtest"):
        with st.spinner("Running backtest..."):
            try:
                # Load or fetch data
                ensure_directories('data/raw', 'data/processed', 'saved_models', 'logs')
                
                data = fetch_stock_data(ticker=ticker, period="max")
                data = filter_date_range(data, start_date)
                data, predictors = prepare_features(data)
                
                # Create model for backtesting
                backtest_model = RandomForestClassifier(
                    n_estimators=n_estimators,
                    min_samples_split=min_samples_split,
                    random_state=1
                )
                
                # Run backtest
                st.info("Running backtest...")
                backtest_predictions = backtest(
                    data,
                    backtest_model,
                    predictors,
                    start=2500,
                    step=250,
                    use_proba=True,
                    threshold=threshold
                )
                
                if not backtest_predictions.empty:
                    st.success(f"Backtest completed: {len(backtest_predictions)} predictions")
                    
                    # Show metrics
                    st.subheader("Backtest Results")
                    metrics = calculate_metrics(backtest_predictions["Target"], backtest_predictions["Predictions"])
                    metrics_text = []
                    for metric, value in metrics.items():
                        metrics_text.append(f"**{metric.upper()}**: {value:.4f}")
                    st.markdown(" | ".join(metrics_text))
                    
                    # Show distributions
                    col1, col2 = st.columns(2)
                    with col1:
                        st.write("**Prediction Distribution:**")
                        st.write(backtest_predictions["Predictions"].value_counts())
                    with col2:
                        st.write("**Target Distribution:**")
                        st.write(backtest_predictions["Target"].value_counts())
                    
                    # Plot
                    st.subheader("Backtest Predictions")
                    fig = plot_predictions(backtest_predictions, title="Backtest Results", save_path=None)
                    st.pyplot(fig)
                else:
                    st.warning("Backtest produced no predictions")
                    
            except Exception as e:
                st.error(f"Error: {str(e)}")
                st.exception(e)

with tab3:
    st.header("About")
    st.markdown("""
    ## Stock Price Predictor
    
    This application predicts whether stock prices will go up or down using a Random Forest Classifier.
    
    ### Features:
    - Fetch stock data from Yahoo Finance
    - Create rolling average and trend features
    - Train Random Forest model
    - Make predictions with probability threshold
    - Backtest on historical data
    
    ### How it works:
    1. Enter a stock ticker (e.g., ^GSPC for S&P 500, AAPL for Apple)
    2. Set the start date for historical data
    3. Adjust model parameters (number of trees, min samples split)
    4. Set probability threshold (higher = more conservative predictions)
    5. Click "Fetch Data & Train Model" to train and see predictions
    
    ### Model:
    - **Algorithm**: Random Forest Classifier
    - **Features**: Close, Volume, Open, High, Low, and rolling features
    - **Target**: Binary (1 = price goes up tomorrow, 0 = price goes down)
    """)

