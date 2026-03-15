import pandas as pd
import numpy as np
import matplotlib.pyplot as plt 
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

data = {
    "users": ["Bob", "John", "Mike", "Kelly", "Sofia"],
    "country" : ["Greece", "Albania", "France", "USA", "UK"],
    "rating" : [5, 7, 6, 8, 8]
}

df = pd.DataFrame(data)
# !!print(df)

df.dtypes
#mean, median and standard deviation
df["rating"].median()
# !!print(df["rating"].median())

df["rating"].mean()
# !!print(df["rating"].mean())

df["rating"].std()
# !!print(df["rating"].std())

df = pd.read_csv("houseprice.csv")
# !!print(df.dtypes)

df["Price"].median()
# !!print(df["Price"].median())

df["Price"].mean()
# !!print(df["Price"].mean())

df["Price"].std()
# !!print(df["Price"].std())

# !!print(df.describe())
# !!print(df.isnull())



# train and test the data
X = df[["YearBuilt","Floors"]]
y = df["Price"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# !!print("Train:", X_train.shape, "Test:", X_test.shape)

# calling the model  
model = LinearRegression()
 # fitting the model 
model.fit(X_train, y_train)

# to calculated the predicted price
y_pred = model.predict(X_test)
print(y_pred[:10])