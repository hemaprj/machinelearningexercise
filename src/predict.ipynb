import joblib
import numpy as np
import pandas as pd

def predict_house_price(input_dict, model_path='src/model_rf.joblib', scaler_path='src/scaler.pkl'):
    model = joblib.load(model_path)
    scaler = pd.read_pickle(scaler_path)
    # Convert input dict to DataFrame
    input_df = pd.DataFrame([input_dict])
    input_scaled = scaler.transform(input_df)
    prediction = model.predict(input_scaled)
    return float(prediction[0])

if __name__ == "__main__":
    # Example usage
    example_input = {
        'CRIM': 0.1, 'ZN': 0.0, 'INDUS': 8.0, 'CHAS': 0, 'NOX': 0.5, 'RM': 6.0,
        'AGE': 65.0, 'DIS': 4.0, 'RAD': 4, 'TAX': 300, 'PTRATIO': 16.0, 'B': 390.0, 'LSTAT': 5.0
    }
    price = predict_house_price(example_input)
    print("Predicted house price:", price)
