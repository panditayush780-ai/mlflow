import mlflow
import mlflow.sklearn
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score

iris = load_iris()

X=iris.data
y=iris.target

mlflow.set_experiment("Logistic_Regression_experiment")
test_sizes = [0.1,0.15,0.2,0.25, 0.3,0.35,0.4]

for test_size in test_sizes:
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)
    with mlflow.start_run(run_name=f"logistic_regression_test_size= (config{'test_size'}"):
        model = LogisticRegression(max_iter=200)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average='weighted')
        recall = recall_score(y_test, y_pred, average='weighted')
        print(f'test_size: {test_size}, accuracy: {accuracy}, precision: {precision}, recall: {recall}')

        mlflow.log_param("test_size", test_size)
        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric("precision", precision)
        mlflow.log_metric("recall", recall)

        mlflow.sklearn.log_model(model, "logistic_regression_model")
    print('\n all experiments logged to mlflow')
