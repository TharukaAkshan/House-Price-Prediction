# -*- coding: utf-8 -*-


"""**Data Loading**
"""

import pandas as pd
import numpy as np

Dataset = pd.read_csv("D:/04_Personal_Files/Python/House Price Prediction/Dataset/train.csv")

"""**Data Visualization**"""

import seaborn as sns
import matplotlib.pyplot as plt

Dataset.head(5)

print(Dataset.columns)
print(Dataset.shape)

Dataset.info()

Dataset.hist(bins = 50,figsize = (20,20))

"""**Data Preprocessing**"""

from sklearn.preprocessing import LabelEncoder

# Drop Unwanted Columns
Dataset = Dataset.drop(columns=['Alley','PoolQC','Fence','MiscFeature'])

# Identify Categorical Columns
cols = Dataset.columns
numCols = Dataset._get_numeric_data().columns
categorical_cols  = list(set(cols) - set(numCols))

# Fill NA/NaN with 0 (Numerical Cols)
Dataset[numCols] = Dataset[numCols].fillna(0)

# Fill NA/NaN with empty string (Categorical Cols)
Dataset[categorical_cols] = Dataset[categorical_cols].fillna('')

# Encode Categorical Columns
le = LabelEncoder()
Dataset[categorical_cols] = Dataset[categorical_cols].apply(lambda col: le.fit_transform(col))

Dataset.head(5)

Dataset.shape

"""**Difine X and Y**"""

x = Dataset.drop(['SalePrice'], axis=1)
y = Dataset['SalePrice']

"""**Split Data**"""

from sklearn.model_selection import train_test_split

x_train, x_test, y_train, y_test = train_test_split(x,y,test_size=0.25, random_state=111)

print(x_train.shape)
print(y_train.shape)

"""**Train Model**"""

import xgboost
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor

# Random Forest

model_01 = RandomForestRegressor()
model_01.fit(x_train, y_train)

# Decision Tree

model_02 = DecisionTreeRegressor()
model_02.fit(x_train, y_train)

# xgboost

model_03 = xgboost.XGBRegressor()
model_03.fit(x_train, y_train)

"""**Model Accuracy**"""

from sklearn.metrics import mean_squared_error
import math

Prediction01 = model_01.predict(x_test)
Prediction02 = model_02.predict(x_test)
Prediction03 = model_03.predict(x_test)

print("Accuracy for Random Forest Model -")
print("MSE: ",mean_squared_error(y_test, Prediction01))
print("RMSE: ",math.sqrt(mean_squared_error(y_test, Prediction01)))
print('\n')
print("Accuracy for Decision Tree Model -")
print("MSE: ",mean_squared_error(y_test, Prediction02))
print("RMSE: ",math.sqrt(mean_squared_error(y_test, Prediction02)))
print('\n')
print("Accuracy for XG Boost Model -")
print("MSE: ",mean_squared_error(y_test, Prediction03))
print("RMSE: ",math.sqrt(mean_squared_error(y_test, Prediction03)))

"""* Because of lower values in MSE and RMSE, **Random Forest** model has best accuracy

**Hyper Parameter Tuning**

*GridSearch CV*
"""

from sklearn.model_selection import GridSearchCV

grid_search = GridSearchCV(estimator=model_01,
                           param_grid= {
    'max_depth': [1,2,4,5,6,7,8,9,10,11],
    'n_estimators': [50,100,200]
})

Model_fitting= grid_search.fit(x_train,y_train)
Tuned_Model = Model_fitting.best_estimator_

"""*Save Model*"""

import pickle

with open('D:/04_Personal_Files/Python/House Price Prediction/Pickle_file/TunedModel.pkl','wb') as file:
    pickle.dump(Tuned_Model,file)

"""**Model Testing**"""

# Load Test Data
testData = pd.read_csv("D:/04_Personal_Files/Python/House Price Prediction/Dataset/test.csv")
testData.head(5)

testData = testData.drop(columns=['Alley','PoolQC','Fence','MiscFeature'])
cols = testData.columns
numCols = testData._get_numeric_data().columns
categorical_cols  = list(set(cols) - set(numCols))
testData[numCols] = testData[numCols].fillna(0)
testData[categorical_cols] = testData[categorical_cols].fillna('')
testData[categorical_cols] = testData[categorical_cols].apply(lambda col: le.fit_transform(col))

# get Predictions
testData_Pred = Tuned_Model.predict(testData)

"""**Create Submission CSV**"""

PredData = pd.DataFrame(testData_Pred, columns=['SalePrice'])
id_column = testData['Id']

Submissiondf = pd.concat([id_column, PredData], axis=1)

# Submit CSV to path
# Submissiondf.to_csv("/kaggle/working/submission.csv",index=False)

