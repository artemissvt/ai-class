import pandas as pd
import numpy as npm
import seaborn as sns
import matplotlib.pyplot as plt 

data = pd.read_csv("diabetes.csv")
# !!print(data.head())
# !!print(data.info())

# !!print((data[['Glucose','BloodPressure','SkinThickness','BMI']] == 0).sum())
columns = ['Glucose', 'BloodPressure', 'SkinThickness', 'BMI']
data[columns] = data[columns].replace(0, npm.nan)
# !!print(data.isnull().sum())

data.fillna(data.median(), inplace=True)
# !!print(data.isnull().sum())

X = data.drop('Outcome', axis=1) ## is a matrix
y = data['Outcome'] ## is a vector

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

from sklearn.linear_model import LogisticRegression
model = LogisticRegression()
model.fit(X_train, y_train)
predictions = model.predict(X_test)
print(predictions)