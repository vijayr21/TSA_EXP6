# Ex.No: 6               HOLT WINTERS METHOD
### Date: 21/11/2026



### AIM:
To implement the Holt-Winters Exponential Smoothing method using the Tesla (TSLA) stock price dataset to analyze historical closing prices, perform seasonal decomposition, evaluate the model using MAE and RMSE, and forecast future stock price

### ALGORITHM:

1.Import the necessary Python libraries such as Pandas, NumPy, Matplotlib, Statsmodels, and Scikit-learn.

2.Load the Tesla (TSLA) stock price dataset from a CSV file into a Pandas DataFrame.

3.Convert the Date column into datetime format, set it as the index, and sort the data chronologically.

4.Extract the daily closing prices (Close) and resample the data to business-day frequency. Fill missing values using forward filling.

5.Plot the historical Tesla daily closing prices to visualize the time series.

6.Perform seasonal decomposition using the additive model with a seasonal period of 5 to identify trend, seasonal, and residual components.

7.Split the dataset into training data (80%) and testing data (20%).

8.Build and fit the Holt-Winters Exponential Smoothing model using additive trend and additive seasonality.

9.Forecast the closing prices for the testing dataset and plot the actual and predicted values.

10.Evaluate the model performance using Mean Absolute Error (MAE) and Root Mean Squared Error (RMSE).

11.Fit the final Holt-Winters model using the entire Tesla dataset.

12.Forecast the next 30 business-day closing prices and visualize the future predictions.
### PROGRAM:
```
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.seasonal import seasonal_decompose
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Load TSLA stock price dataset
data = pd.read_csv("/content/TSLA.csv")

print(data.head())
print(data.info())

# Fix column name from 'Month' to 'Date'
data['Date'] = pd.to_datetime(
    data['Date'],
    format='%Y-%m-%d'
)
data.set_index('Date', inplace=True)
data.sort_index(inplace=True)

# We will use 'Close' price for TSLA instead of '#Passengers'
# Resampling to business day frequency and filling missing values for time series analysis
data_tsla = data['Close'].asfreq('B').ffill()

print("\nTSLA Closing Price Data:")
print(data_tsla.head())

print("\nNumber of available observations:")
print(len(data_tsla))

plt.figure(figsize=(12, 5))

plt.plot(
    data_tsla,
    label='TSLA Close Price'
)

plt.title('TSLA Daily Closing Price')
plt.xlabel('Date')
plt.ylabel('Stock Price ($)')
plt.legend()
plt.grid()

plt.show()


# ---------------------------------------------------
# SEASONAL DECOMPOSITION
# ---------------------------------------------------

# Using a period of 5 for weekly trading cycle patterns
decomposition = seasonal_decompose(
    data_tsla,
    model='additive',
    period=5
)

decomposition.plot()

plt.suptitle(
    "Seasonal Decomposition of TSLA Closing Price",
    y=1.02
)

plt.show()


# ---------------------------------------------------
# SPLIT TRAIN AND TEST DATA
# ---------------------------------------------------

train_size = int(len(data_tsla) * 0.8)

train_data = data_tsla.iloc[:train_size]
test_data = data_tsla.iloc[train_size:]

print("Training data size:", len(train_data))
print("Testing data size:", len(test_data))


# ---------------------------------------------------
# CREATE HOLT-WINTERS MODEL
# ---------------------------------------------------

# Using additive seasonality for stock prices instead of multiplicative
model = ExponentialSmoothing(
    train_data,
    trend='add',
    seasonal='add',
    seasonal_periods=5
).fit()


# ---------------------------------------------------
# PREDICT TEST DATA
# ---------------------------------------------------

test_predictions = model.forecast(
    steps=len(test_data)
)


# ---------------------------------------------------
# VISUAL EVALUATION
# ---------------------------------------------------

plt.figure(figsize=(12, 5))

plt.plot(
    train_data,
    label='Training Data'
)

plt.plot(
    test_data,
    label='Actual Test Data'
)

plt.plot(
    test_predictions,
    label='Predicted Test Data'
)

plt.title('Holt-Winters Model - TSLA Price Prediction')
plt.xlabel('Date')
plt.ylabel('Price ($)')

plt.legend()
plt.grid()

plt.show()


# ---------------------------------------------------
# MODEL PERFORMANCE METRICS
# ---------------------------------------------------

mae = mean_absolute_error(
    test_data,
    test_predictions
)

rmse = np.sqrt(
    mean_squared_error(
        test_data,
        test_predictions
    )
)

print("MAE:", mae)
print("RMSE:", rmse)


# ---------------------------------------------------
# CREATE FINAL MODEL USING ALL AVAILABLE DATA
# ---------------------------------------------------

final_model = ExponentialSmoothing(
    data_tsla,
    trend='add',
    seasonal='add',
    seasonal_periods=5
).fit()


# ---------------------------------------------------
# PREDICT FUTURE DATA
# ---------------------------------------------------

future_steps = 30

final_predictions = final_model.forecast(
    steps=future_steps
)


# ---------------------------------------------------
# PLOT FINAL PREDICTION
# ---------------------------------------------------

plt.figure(figsize=(12, 5))

plt.plot(
    data_tsla,
    label='Actual TSLA Price'
)

plt.plot(
    final_predictions,
    label='Future Prediction'
)

plt.title('Holt-Winters TSLA Price Forecast')
plt.xlabel('Date')
plt.ylabel('Price ($)')

plt.legend()
plt.grid()

plt.show()


# ---------------------------------------------------
# DISPLAY FUTURE PREDICTIONS
# ---------------------------------------------------

future_forecast = pd.DataFrame({
    'Predicted_Price': final_predictions
})

print("\nFuture TSLA Price Predictions:")
print(future_forecast)
```

### OUTPUT:

<img width="455" height="412" alt="image" src="https://github.com/user-attachments/assets/1d64fc42-049f-4211-84ab-020c861367c8" />

<img width="853" height="378" alt="image" src="https://github.com/user-attachments/assets/1338a04a-13d6-428a-8828-80107cb847ea" />

<img width="656" height="416" alt="image" src="https://github.com/user-attachments/assets/d60b3246-2747-408a-b7c1-4184c0d73335" />

<img width="865" height="384" alt="image" src="https://github.com/user-attachments/assets/3e463e00-9405-4512-8551-37d069ae1e15" />

<img width="827" height="356" alt="image" src="https://github.com/user-attachments/assets/1621d92c-a911-4f8b-a447-23eb99b908e5" />

<img width="270" height="447" alt="image" src="https://github.com/user-attachments/assets/f5fe9408-2cf2-4de1-a0ed-f98b1b6dc2c4" />















### RESULT:
Thus, the Holt-Winters Exponential Smoothing method was successfully implemented using the Tesla (TSLA) stock price dataset. The historical closing prices were analyzed, seasonal decomposition was performed, and the model was evaluated using MAE and RMSE. Finally, future Tesla stock closing prices were forecasted for the next 30 business days.
