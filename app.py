import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from keras.models import load_model
from flask import Flask, render_template, request, send_from_directory
import datetime as dt
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
import os
plt.style.use("fivethirtyeight")
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    mean_absolute_percentage_error,
    r2_score
)
import re

app = Flask(__name__)


@app.route("/health")
def health():
    """Lightweight health check for the hosting platform."""
    return {"status": "ok"}, 200

# Define project directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Define project and static folder paths
STATIC_DIR = os.path.join(BASE_DIR, "static")

# Create static folder if it does not exist
os.makedirs(STATIC_DIR, exist_ok=True)

# Load the model (make sure your model is in the correct path)
model_path = os.path.join(BASE_DIR, 'stock_dl_model.h5')
model = load_model(model_path, compile=False)

print("Model loaded from:", model_path)
print("Model input shape:", model.input_shape)


@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        stock = (request.form.get('stock') or 'AAPL').strip().upper()
        if not re.fullmatch(r'[A-Z0-9.^=-]{1,20}', stock):
            return "Invalid stock ticker.", 400
        
        # Define the start and end dates for stock data
        start = dt.datetime(2000, 1, 1)
        # Dynamic ending date (tomorrow, exclusive, to include today's data)
        end = dt.datetime.now().date() + dt.timedelta(days=1)
        # Format dates for UI
        date_range = f"{start.strftime('%B %Y')} to {(end - dt.timedelta(days=1)).strftime('%B %Y')}"

               
        # Fetch stock data from Yahoo Finance
        print(f"Starting stock download: {stock}", flush=True)
        
        try:
            df = yf.download(
                stock,
                start=start,
                end=end,
                progress=False,
                auto_adjust=True,
                threads=False,
                timeout=15
            )
        
            print("Stock download completed.", flush=True)
        
        except Exception as e:
            print(f"Yahoo Finance error: {repr(e)}", flush=True)
            return "Unable to fetch stock data. Please try again later.", 503
        
        if df is None or df.empty:
            return "No stock data received. Please check the ticker symbol.", 400
        
        if len(df) < 334:
            return "Insufficient historical stock data.", 400
        
        # Descriptive Data
        data_desc = df.describe()

        # Extract Close price
        close_data = df['Close']

        # Handle yfinance returning a DataFrame for Close
        if isinstance(close_data, pd.DataFrame):
            close_data = close_data.iloc[:, 0]

        
        # Exponential Moving Averages
        ema20 = close_data.ewm(span=20, adjust=False).mean()
        ema50 = close_data.ewm(span=50, adjust=False).mean()
        ema100 = close_data.ewm(span=100, adjust=False).mean()
        ema200 = close_data.ewm(span=200, adjust=False).mean()
        

        # Data splitting: chronological 70:30

        data_training = pd.DataFrame(
            close_data.iloc[:int(len(close_data) * 0.70)]
        )

        data_testing = pd.DataFrame(
            close_data.iloc[int(len(close_data) * 0.70):]
        )

        # Fit scaler ONLY on training data
        scaler = MinMaxScaler(feature_range=(0, 1))
        scaler.fit(data_training)


        #===== SCALER DEBUG =====
        print("\n===== SCALER DEBUG =====", flush=True)
        print("Training data shape:", data_training.shape, flush=True)
        print("Testing data shape:", data_testing.shape, flush=True)
        print("Scaler feature range:", scaler.feature_range, flush=True)
        print("Scaler data minimum:", scaler.data_min_, flush=True)
        print("Scaler data maximum:", scaler.data_max_, flush=True)
        print("Scaler scale:", scaler.scale_, flush=True)

        # Add the previous 100 training days to test data
        past_100_days = data_training.tail(100)

        final_df = pd.concat(
            [past_100_days, data_testing],
            ignore_index=True
        )

        # Transform test data using the already-fitted scaler
        input_data = scaler.fit_transform(final_df)
        

        print("Training maximum:", data_training.max().values, flush=True)
        print("Testing maximum:", data_testing.max().values, flush=True)
        print("Final data maximum:", final_df.max().values, flush=True)
        print("Scaler maximum:", scaler.data_max_, flush=True)

        print("Transformed input minimum:", np.min(input_data), flush=True)
        print("Transformed input maximum:", np.max(input_data), flush=True)

        # Prepare X_test and y_test
        x_test = []
        y_test = []

        for i in range(100, input_data.shape[0]):
            x_test.append(input_data[i - 100:i])
            y_test.append(input_data[i, 0])

        x_test = np.array(x_test)
        y_test = np.array(y_test).reshape(-1, 1)


        # Generate predictions
        print(f"Starting test prediction: {x_test.shape}", flush=True)

        prediction_batches = []
        batch_size = 128

        for start_index in range(0, len(x_test), batch_size):

            end_index = min(start_index + batch_size, len(x_test))

            print(
                f"Predicting batch: {start_index} to {end_index}",
                flush=True
            )

            batch = x_test[start_index:end_index].astype(
                np.float32, copy=False
            )

            batch_prediction = model(
                batch,
                training=False
            ).numpy()

            prediction_batches.append(batch_prediction)

            print(
                f"Completed batch: {start_index} to {end_index}",
                flush=True
            )

        y_predicted = np.concatenate(prediction_batches, axis=0)

        print(
            f"Test prediction completed: {y_predicted.shape}",
            flush=True
        )


        # Debug normalized predictions BEFORE inverse scaling
        print("\n===== MODEL OUTPUT DEBUG =====")
        print("Model output shape:", y_predicted.shape)
        print("Model output minimum:", np.min(y_predicted))
        print("Model output maximum:", np.max(y_predicted))
        print("Model output mean:", np.mean(y_predicted))

        print("Actual normalized minimum:", np.min(y_test))
        print("Actual normalized maximum:", np.max(y_test))

        print("Scaler minimum:", scaler.data_min_)
        print("Scaler maximum:", scaler.data_max_)

        # Convert predictions and actual values back to stock prices
        y_predicted = scaler.inverse_transform(y_predicted)
        y_test = scaler.inverse_transform(y_test.reshape(-1, 1))

        print("\n===== AFTER INVERSE SCALING =====")
        print("Actual price range:", np.min(y_test), np.max(y_test))
        print("Predicted price range:", np.min(y_predicted), np.max(y_predicted))

        # ==========================================
        # NEXT TRADING DAY STOCK PRICE PREDICTION
        # ==========================================

        # Get the latest 100 closing prices
        # Keep the same column name used during scaler fitting
        latest_100_days = pd.DataFrame(
        close_data.tail(100).to_numpy().reshape(-1, 1),
        columns=data_training.columns
        )

        # Transform using the SAME training scaler
        latest_100_scaled = scaler.transform(latest_100_days)

        # Prepare LSTM input: (1, 100, 1)
        next_day_input = np.array(latest_100_scaled, dtype=np.float32).reshape(1, 100, 1)

        # Generate next-day prediction
        print("Starting next-day prediction...", flush=True)
        next_day_scaled_prediction = model(
            next_day_input,
            training=False
        ).numpy()

        print("Next-day prediction completed.", flush=True)


        # Convert normalized prediction to actual stock price
        next_day_price = scaler.inverse_transform(
            next_day_scaled_prediction
        )[0][0]

        next_day_price = round(float(next_day_price), 2)

        # Get last available trading date
        last_trading_date = pd.Timestamp(close_data.index[-1])

        # Get closing price of last available trading date
        last_closing_price = round(float(close_data.iloc[-1]), 2)

        # Estimate next weekday
        next_prediction_date = last_trading_date + pd.offsets.BDay(1)

        # Format dates for the UI
        last_trading_date_display = last_trading_date.strftime('%d %B %Y')
        next_prediction_date_display = next_prediction_date.strftime('%d %B %Y')

        print("\n===== NEXT DAY PREDICTION =====")
        print("Last trading date:", last_trading_date_display)
        print("Predicted date:", next_prediction_date_display)
        print("Predicted closing price:", next_day_price)

        # Flatten arrays
        actual = y_test.flatten()
        predicted = y_predicted.flatten()

        # Get dates corresponding to the test dataset
        test_dates = data_testing.index

        # Verify that dates and prediction arrays have equal lengths
        print("Test dates length:", len(test_dates))
        print("Actual values length:", len(actual))
        print("Predicted values length:", len(predicted))

        if not (
            len(test_dates) == len(actual) == len(predicted)
        ):
            raise ValueError("Mismatch between test dates and prediction values")

        # Calculate evaluation metrics
        print("Starting evaluation metrics calculation...", flush=True)

        mae = mean_absolute_error(actual, predicted)

        mse = mean_squared_error(actual, predicted)

        rmse = np.sqrt(mse)

        mape = mean_absolute_percentage_error(
            actual, predicted
        ) * 100

        r2 = r2_score(actual, predicted)

        # Calculate Directional Accuracy
        previous_actual = np.concatenate((
            data_training.iloc[-1:].values.flatten(),
            data_testing.iloc[:-1].values.flatten()
        ))

        actual_direction = np.sign(actual - previous_actual)
        predicted_direction = np.sign(predicted - previous_actual)

        directional_accuracy = np.mean(
            actual_direction == predicted_direction
        ) * 100

        # Store metrics for the frontend
        metrics = {
            "MAE": round(float(mae), 4),
            "MSE": round(float(mse), 4),
            "RMSE": round(float(rmse), 4),
            "MAPE": round(float(mape), 4),
            "R2": round(float(r2), 4),
            "Directional Accuracy": round(float(directional_accuracy), 2)
        }

        print("Evaluation metrics completed.", flush=True)

        print("Model Evaluation Results:", metrics, flush=True)


        print("Starting chart generation...", flush=True)

        # Plot 1: Closing Price vs Time Chart with 20 & 50 Days EMA
        fig1, ax1 = plt.subplots(figsize=(12, 6))
        ax1.plot(close_data, 'y', label='Closing Price')
        ax1.plot(ema20, 'g', label='EMA 20')
        ax1.plot(ema50, 'r', label='EMA 50')
        ax1.set_title("Closing Price vs Time (20 & 50 Days EMA)")
        ax1.set_xlabel("Time")
        ax1.set_ylabel("Price")
        ax1.legend()
        fig1.tight_layout()
        ema_chart_path = os.path.join(STATIC_DIR, "ema_20_50.png")
        fig1.savefig(ema_chart_path,dpi=100,bbox_inches="tight")
        plt.close(fig1)
        
        # Plot 2: Closing Price vs Time Chart with 100 & 200 Days EMA
        fig2, ax2 = plt.subplots(figsize=(12, 6))
        ax2.plot(close_data, 'y', label='Closing Price')
        ax2.plot(ema100, 'g', label='EMA 100')
        ax2.plot(ema200, 'r', label='EMA 200')
        ax2.set_title("Closing Price vs Time (100 & 200 Days EMA)")
        ax2.set_xlabel("Time")
        ax2.set_ylabel("Price")
        ax2.legend()
        fig2.tight_layout()
        ema_chart_path_100_200 = os.path.join(STATIC_DIR, "ema_100_200.png") 
        fig2.savefig(ema_chart_path_100_200,dpi=100,bbox_inches="tight")
        plt.close(fig2)
        

        # Plot 3: Prediction vs Original Trend
        fig3, ax3 = plt.subplots(figsize=(12, 6))
        ax3.plot(test_dates, actual, color='green', label="Original Price", linewidth=1)
        ax3.plot(test_dates, predicted, color='red', label="Predicted Price", linewidth=1)
        ax3.set_title("Prediction vs Original Trend")
        ax3.set_xlabel("Time")
        ax3.set_ylabel("Stock Price")
        ax3.legend()
        fig3.tight_layout()
        prediction_chart_path = os.path.join(STATIC_DIR, "stock_prediction.png")
        fig3.savefig(prediction_chart_path,dpi=100,bbox_inches="tight")
        plt.close(fig3)

        print("All three charts generated successfully.", flush=True)
        
        # Save dataset as CSV    
        csv_filename = f"{stock}_dataset.csv"
        csv_file_path = os.path.join(STATIC_DIR,csv_filename)

        df.to_csv(csv_file_path)
        print("CSV saved successfully:", csv_file_path, flush=True)
        print("CSV filename:", csv_filename, flush=True)


        
        print("Preparing final webpage response...", flush=True)
        # Return the rendered template with charts and dataset                
        return render_template('index.html',
                                plot_path_ema_20_50=ema_chart_path,
                                plot_path_ema_100_200=ema_chart_path_100_200,
                                plot_path_prediction=prediction_chart_path,
                                data_desc=data_desc.to_html(classes='table table-bordered'),
                                dataset_link=csv_filename,
                                metrics=metrics,
                                date_range=date_range,
                                # Next-day prediction details
                                stock=stock.upper(),
                                next_day_price=next_day_price,
                                last_trading_date=last_trading_date_display,
                                last_closing_price=last_closing_price,
                                next_prediction_date=next_prediction_date_display
)
    
    return render_template('index.html')

@app.route('/download/<filename>')
def download_file(filename):
    return send_from_directory(STATIC_DIR,filename,as_attachment=True)

if __name__ == '__main__':
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port, debug=False, use_reloader=False)
