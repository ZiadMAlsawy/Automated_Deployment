import mlflow
import mlflow.sklearn
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
import pandas as pd
mlflow.set_experiment("knn_validation")
with mlflow.start_run() as run:
    run_id = run.info.run_id
    # data = load_breast_cancer()
    data = pd.read_csv("Dataset/train.csv")
    X, y = data.drop("price_range", axis=1), data["price_range"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    knn = KNeighborsClassifier(n_neighbors=5)
    knn.fit(X_train_scaled, y_train)
    y_pred = knn.predict(X_test_scaled)

    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {accuracy:.4f}")
    
    mlflow.log_param("model", "KNN")
    mlflow.log_param("n_neighbors", 5)
    mlflow.log_metric("accuracy", accuracy)
    mlflow.sklearn.log_model(knn, "model")
    with open("model_info.txt", "w") as file:
        file.write(run_id)

import joblib
joblib.dump(scaler, "scaler.joblib")