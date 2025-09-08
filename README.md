# House Price Prediction: End-to-End ML Project

## Project Structure
- `data/housing.csv`: Sample dataset
- `src/data_preprocessing.py`: Data cleaning and scaling
- `src/train_model.py`: Model training and evaluation
- `src/predict.py`: Predict house prices from new data
- `src/app.py`: Flask REST API for production deployment

## How To Run

1. **Install dependencies**
   ```
   pip install -r requirements.txt
   ```

2. **Preprocess & Train**
   ```
   python src/data_preprocessing.py
   python src/train_model.py
   ```

3. **Test Prediction**
   ```
   python src/predict.py
   ```

4. **Run API**
   ```
   python src/app.py
   ```

5. **Sample API Request**
   ```
   curl -X POST http://localhost:5000/predict -H "Content-Type: application/json" -d '{"CRIM":0.1,"ZN":0.0,"INDUS":8.0,"CHAS":0,"NOX":0.5,"RM":6.0,"AGE":65.0,"DIS":4.0,"RAD":4,"TAX":300,"PTRATIO":16.0,"B":390.0,"LSTAT":5.0}'
   ```