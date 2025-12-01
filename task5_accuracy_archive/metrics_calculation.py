import pandas as pd
import numpy as np

def calculate_metrics(csv_path: str) -> None:
    data = pd.read_csv(csv_path)

    if not {'y_actual', 'y_forecast'}.issubset(data.columns):
        raise ValueError("У файлі мають бути стовпці 'y_actual' та 'y_forecast'.")

    y_actual = data['y_actual'].astype(float)
    y_forecast = data['y_forecast'].astype(float)

    abs_error = (y_actual - y_forecast).abs()

    mae = abs_error.mean()
    mape = (abs_error / y_actual.replace(0, np.nan)).mean() * 100
    wmape = abs_error.sum() / y_actual.sum() * 100

    print("MAE:", round(mae, 4))
    print("MAPE, %:", round(mape, 4))
    print("WMAPE, %:", round(wmape, 4))

if __name__ == "__main__":
    csv_path = "pcs_forecast_accuracy_calculation.csv"
    calculate_metrics(csv_path)