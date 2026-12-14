# House Price Prediction Using Linear Regression

## Project Overview

This project implements a Machine Learning model using Linear Regression to predict house prices based on different property characteristics.

The model is trained using the Housing Prices Dataset obtained from Kaggle. It analyzes property features such as area, bedrooms, bathrooms, stories, parking facilities, and furnishing status to estimate house prices.

## Dataset

Source: Kaggle – Housing Prices Dataset

https://www.kaggle.com/datasets/yasserh/housing-prices-dataset

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn

## Project Workflow

1. Loaded and explored the housing dataset.
2. Checked and handled missing values.
3. Converted categorical variables into numerical format using One-Hot Encoding.
4. Separated independent and dependent variables.
5. Split the dataset into training and testing sets.
6. Trained a Linear Regression model.
7. Generated house price predictions.
8. Evaluated model performance using R² Score, MAE, MSE, and RMSE.
9. Visualized actual versus predicted house prices.
10. Exported prediction results into a CSV file.

## Model Evaluation

The model is evaluated using:

- R² Score
- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)

Actual evaluation results are generated when the Python script is executed.

## Project Structure


House-Price-Prediction/
│
├── data/
├── output/
├── visualizations/
├── house_price_prediction.py
├── requirements.txt
└── README.md


## How to Run

1. Clone the repository.
2. Install the required libraries:

```bash
pip install -r requirements.txt
```

3. Place Housing.csv inside the data folder.
4. Execute the Python file:

```bash
python house_price_prediction.py
```

## Output

- Trained Linear Regression model.
- Predicted house prices.
- Model evaluation metrics.
- Actual vs Predicted visualization.
- Prediction results in CSV format.

## Learning Outcomes

This project provided practical experience in Machine Learning, regression analysis, feature encoding, model training, prediction, performance evaluation, and data visualization.

## Author

Machine Learning Project – House Price Prediction