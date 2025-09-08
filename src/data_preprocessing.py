import pandas as pd
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# Load the dataset
def load_data(file_path):
    return pd.read_csv(file_path)

# Clean the data
def clean_data(df):
    # Example cleaning steps (modify as needed)
    df.dropna(inplace=True)  # Drop missing values
    return df

# Preprocess the data
def preprocess_data(df):
    # Identify categorical and numerical columns
    categorical_cols = df.select_dtypes(include=['object']).columns
    numerical_cols = df.select_dtypes(exclude=['object']).columns

    # Create a ColumnTransformer
    preprocessor = ColumnTransformer(
        transformers=[
            ('cat', OneHotEncoder(), categorical_cols),
            ('num', StandardScaler(), numerical_cols)
        ]
    )

    # Fit and transform the data
    X = preprocessor.fit_transform(df)
    return X

if __name__ == "__main__":
    # File path to the housing dataset
    file_path = 'housing.csv'
    
    # Load, clean, and preprocess the data
    df = load_data(file_path)
    df = clean_data(df)
    X = preprocess_data(df)

    print("Data preprocessing completed.")
