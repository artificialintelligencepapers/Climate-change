
# climate_analysis.py

"""
 Climate Analysis Script using GISTEMP v4 Dataset
- Highly modularized
- Step-by-step breakdown
- Includes all processing, analysis, and visualization logic
"""

# -------------------------------
# 1. Import Required Libraries
# -------------------------------
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from scipy.stats import zscore
import ruptures as rpt

# -------------------------------
# 2. Load and Inspect Data
# -------------------------------
def load_csv_data(filepath):
    """Loads CSV data from the provided filepath."""
    return pd.read_csv(filepath)

def display_basic_info(df):
    """Prints summary of data."""
    print("Head:")
    print(df.head())
    print("Shape:", df.shape)
    print("Data Types:")
    print(df.dtypes)
    print("Missing Values:")
    print(df.isnull().sum())

# -------------------------------
# 3. Data Cleaning Functions
# -------------------------------
def handle_missing_values(df):
    """Interpolates and backward-fills missing values."""
    df_interpolated = df.interpolate(method='linear')
    df_filled = df_interpolated.fillna(method='bfill')
    return df_filled

def remove_duplicates(df):
    """Removes duplicate records."""
    return df.drop_duplicates()

def full_data_cleaning_pipeline(df):
    """Applies all cleaning functions."""
    df = remove_duplicates(df)
    df = handle_missing_values(df)
    return df

# -------------------------------
# 4. Feature Selection
# -------------------------------
def select_seasonal_features(df):
    """Selects required features from dataset."""
    columns = ['Year', 'J-D', 'DJF', 'MAM', 'JJA', 'SON']
    return df[columns].dropna()

# -------------------------------
# 5. Correlation Analysis
# -------------------------------
def compute_correlation(df):
    return df.corr()

def plot_correlation_heatmap(corr_matrix):
    plt.figure(figsize=(8, 6))
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm')
    plt.title('Correlation Heatmap')
    plt.savefig('correlation_heatmap.png')
    plt.close()

# -------------------------------
# 6. Regression Analysis
# -------------------------------
def fit_linear_regression(X, y):
    model = LinearRegression()
    model.fit(X, y)
    return model

def predict_trend(model, X):
    return model.predict(X)

def plot_regression(df, column, predictions):
    plt.figure(figsize=(10, 5))
    plt.plot(df['Year'], df[column], 'o', label='Observed')
    plt.plot(df['Year'], predictions, 'r-', label='Trend Line')
    plt.title(f'Linear Trend - {column}')
    plt.xlabel('Year')
    plt.ylabel('Anomaly (°C)')
    plt.legend()
    plt.savefig(f'{column}_linear_trend.png')
    plt.close()

# -------------------------------
# 7. Smoothing
# -------------------------------
def compute_moving_average(series, window=10):
    return series.rolling(window=window).mean()

def plot_smoothed_series(df, column, smoothed_series):
    plt.figure(figsize=(10, 5))
    plt.plot(df['Year'], df[column], color='lightblue', label='Original')
    plt.plot(df['Year'], smoothed_series, color='orange', label='Smoothed')
    plt.title(f'{column} - {len(smoothed_series)} Year Moving Average')
    plt.xlabel('Year')
    plt.ylabel('Anomaly (°C)')
    plt.legend()
    plt.savefig(f'{column}_moving_average.png')
    plt.close()

# -------------------------------
# 8. Change Point Detection
# -------------------------------
def run_change_point_detection(series, breakpoints=4):
    model = rpt.Binseg(model="l2").fit(series)
    return model.predict(n_bkps=breakpoints)

def plot_change_points(series, breakpoints, column):
    rpt.display(series, breakpoints)
    plt.title(f'Change Points - {column}')
    plt.savefig(f'{column}_change_points.png')
    plt.close()

# -------------------------------
# 9. Save Results
# -------------------------------
def export_to_csv(df, path):
    df.to_csv(path, index=False)

# -------------------------------
# 10. Master Pipeline
# -------------------------------
def run_full_pipeline(filepath):
    df = load_csv_data(filepath)
    display_basic_info(df)

    df_cleaned = full_data_cleaning_pipeline(df)
    df_selected = select_seasonal_features(df_cleaned)

    corr_matrix = compute_correlation(df_selected[['J-D', 'DJF', 'MAM', 'JJA', 'SON']])
    plot_correlation_heatmap(corr_matrix)

    for column in ['J-D', 'DJF', 'MAM', 'JJA', 'SON']:
        X = df_selected[['Year']]
        y = df_selected[column]

        model = fit_linear_regression(X, y)
        predictions = predict_trend(model, X)
        plot_regression(df_selected, column, predictions)

        smoothed = compute_moving_average(df_selected[column])
        plot_smoothed_series(df_selected, column, smoothed)

        breakpoints = run_change_point_detection(y.dropna().values)
        plot_change_points(y.dropna().values, breakpoints, column)

    export_to_csv(df_selected, 'cleaned_climate_data.csv')
    print("Pipeline completed successfully.")

# -------------------------------
# 11. Entry Point
# -------------------------------
if __name__ == "__main__":
    run_full_pipeline("GISTEMP_v4.csv")  # Replace with your actual file path
