import os
import mlflow
with open("model_info.txt", "r") as file:
    run_id = file.read().strip()
    print(f"Run ID from model_info.txt: {run_id}")
client = mlflow.tracking.MlflowClient()
run  = client.get_run(run_id)
accuracy = run.data.metrics.get("accuracy")
if accuracy > 0.85:
    print(f"Model passed the threshold with accuracy: {accuracy:.4f}")
else:
    print(f"Model failed the threshold with accuracy: {accuracy:.4f}")
    exit(1)