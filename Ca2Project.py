# -*- coding: utf-8 -*-
"""
Created on Sun Dec 14 13:49:30 2025

@author: DELL
"""


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


#load dataset
df = pd.read_csv("C:/Users/DELL/Downloads/3b01bcb8-0b14-4abf-b6f2-c1bfd384ba69.csv")

print("Initial Dataset Shape:", df.shape)
print(df.head())



df = df.drop(['country', 'station', 'last_update'], axis=1)

le = LabelEncoder()
df['state'] = le.fit_transform(df['state'])
df['city'] = le.fit_transform(df['city'])
df['pollutant_id'] = le.fit_transform(df['pollutant_id'])


#handling missing values
print("\nMissing values before cleaning:")
print(df.isnull().sum())

df = df.dropna()

print("\nMissing values after cleaning:")
print(df.isnull().sum())
print("Dataset Shape after cleaning:", df.shape)


#correlation heatmap(eda)
plt.figure(figsize=(8,6))
corr_matrix = df[['pollutant_min', 'pollutant_max',
                  'pollutant_avg', 'latitude', 'longitude']].corr()
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm')
plt.title("Correlation Heatmap of Air Quality Features")
plt.show()


#defining features and target
y = df['pollutant_avg']

X_simple = df[['pollutant_max']]
X_multiple = df[['pollutant_min', 'pollutant_max', 'state', 'city']]


#train test split
X_train_s, X_test_s, y_train_s, y_test_s = train_test_split(
    X_simple, y, test_size=0.2, random_state=42
)

X_train_m, X_test_m, y_train_m, y_test_m = train_test_split(
    X_multiple, y, test_size=0.2, random_state=42
)



#Model 1: Simple LInear regression
slr = LinearRegression()
slr.fit(X_train_s, y_train_s)

y_pred_slr = slr.predict(X_test_s)

print("\n----- SIMPLE LINEAR REGRESSION -----")
print("MAE:", mean_absolute_error(y_test_s, y_pred_slr))
print("MSE:", mean_squared_error(y_test_s, y_pred_slr))
print("RMSE:", np.sqrt(mean_squared_error(y_test_s, y_pred_slr)))
print("R2 Score:", r2_score(y_test_s, y_pred_slr))



# Simple LR Graph 
plt.figure(figsize=(6,4))
plt.scatter(X_test_s, y_test_s, color='blue', label='Actual Values')
plt.plot(X_test_s, y_pred_slr, color='red', label='Regression Line')
plt.xlabel("Pollutant Max")
plt.ylabel("Pollutant Avg")
plt.title("Simple Linear Regression")
plt.legend()
plt.show()


#Multiple linear regression
mlr = LinearRegression()
mlr.fit(X_train_m, y_train_m)

y_pred_mlr = mlr.predict(X_test_m)

print("\n----- MULTIPLE LINEAR REGRESSION -----")
print("MAE:", mean_absolute_error(y_test_m, y_pred_mlr))
print("MSE:", mean_squared_error(y_test_m, y_pred_mlr))
print("RMSE:", np.sqrt(mean_squared_error(y_test_m, y_pred_mlr)))
print("R2 Score:", r2_score(y_test_m, y_pred_mlr))

#  Multiple LR Graph (Actual vs Predicted)
plt.figure(figsize=(6,4))
plt.scatter(y_test_m, y_pred_mlr)
plt.xlabel("Actual Pollutant Avg")
plt.ylabel("Predicted Pollutant Avg")
plt.title("Multiple Linear Regression: Actual vs Predicted")
plt.show()


#Polynomial regression
poly = PolynomialFeatures(degree=2)
X_poly = poly.fit_transform(X_simple)

X_train_p, X_test_p, y_train_p, y_test_p = train_test_split(
    X_poly, y, test_size=0.2, random_state=42
)

pr = LinearRegression()
pr.fit(X_train_p, y_train_p)

y_pred_pr = pr.predict(X_test_p)

print("\n----- POLYNOMIAL REGRESSION -----")
print("MAE:", mean_absolute_error(y_test_p, y_pred_pr))
print("MSE:", mean_squared_error(y_test_p, y_pred_pr))
print("RMSE:", np.sqrt(mean_squared_error(y_test_p, y_pred_pr)))
print("R2 Score:", r2_score(y_test_p, y_pred_pr))

# Polynomial Regression Curve
sort_idx = X_test_s.values.flatten().argsort()
X_sorted = X_test_s.values.flatten()[sort_idx]
y_sorted = y_test_p.values[sort_idx]
y_pred_sorted = y_pred_pr[sort_idx]

plt.figure(figsize=(6,4))
plt.scatter(X_sorted, y_sorted, color='blue', label='Actual Values')
plt.plot(X_sorted, y_pred_sorted, color='green', label='Polynomial Curve')
plt.xlabel("Pollutant Max")
plt.ylabel("Pollutant Avg")
plt.title("Polynomial Regression (Degree 2)")
plt.legend()
plt.show()


#Model comaprison (R2 Score)
models = ['Simple LR', 'Multiple LR', 'Polynomial LR']
r2_scores = [
    r2_score(y_test_s, y_pred_slr),
    r2_score(y_test_m, y_pred_mlr),
    r2_score(y_test_p, y_pred_pr)
]

plt.figure(figsize=(6,4))
plt.bar(models, r2_scores)
plt.xlabel("Regression Models")
plt.ylabel("R² Score")
plt.title("Model Performance Comparison")
plt.show()


