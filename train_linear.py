import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

data = fetch_california_housing()
X=data.data
y=data.target

X_train,X_test,y_train,y_test = train_test_split(X,y, test_size=0.2, random_state=42)


model = LinearRegression()
model.fit(X_train,y_train)
predictions = model.predict(X_test)
print('Mean squared error:', mean_squared_error(y_test,predictions))
print('R^2 score:',r2_score(y_test,predictions))
