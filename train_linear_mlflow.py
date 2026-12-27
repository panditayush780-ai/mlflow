import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import mlflow
import mlflow.sklearn

mlflow.set_experiment('linear_regression_experiments')
data = fetch_california_housing()
X=data.data
y=data.target

configuration = [{'test_size': 0.1},{'test_size': 0.2}, {'test_size': 0.3}, {'test_size': 0.4}]
for config in configuration:



    X_train,X_test,y_train,y_test = train_test_split(X,y, test_size=config["test_size"], random_state=42)

    with mlflow.start_run(run_name = f'linear regression with test size={config["test_size"]}'):
        
        model = LinearRegression()
        model.fit(X_train,y_train)
        predictions = model.predict(X_test)
        mse= mean_squared_error(y_test,predictions)
        r2 = r2_score(y_test,predictions)
        mlflow.log_param("test_size", config["test_size"])
        mlflow.log_metric("mse", mse)   
        mlflow.log_metric("r2", r2)
        mlflow.sklearn.log_model(model, "linear_regression_model")
        print(f"Test Size: {config['test_size']}, MSE: {mse}, R2: {r2}")
