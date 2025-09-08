import joblib
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from data_preprocessing import load_and_preprocess_data

if __name__ == "__main__":
    X_train, X_test, y_train, y_test = load_and_preprocess_data('data/housing.csv')

    # Linear Regression
    lr = LinearRegression()
    lr.fit(X_train, y_train)
    lr_score = lr.score(X_test, y_test)
    print(f"Linear Regression test R^2: {lr_score:.3f}")

    joblib.dump(lr, 'src/model_lr.joblib')

    # Random Forest
    rf = RandomForestRegressor(random_state=42)
    rf.fit(X_train, y_train)
    rf_score = rf.score(X_test, y_test)
    print(f"Random Forest test R^2: {rf_score:.3f}")

    joblib.dump(rf, 'src/model_rf.joblib')
