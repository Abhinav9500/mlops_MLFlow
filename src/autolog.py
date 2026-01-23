import mlflow
import mlflow.sklearn
from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# --- FIX START ---
import dagshub  # Changed from 'import dagster as ds'
# --- FIX END ---

# Initialize DagsHub
dagshub.init(repo_owner="Abhinav9500", repo_name="mlops_MLFlow", mlflow=True)
mlflow.set_tracking_uri("https://dagshub.com/Abhinav9500/mlops_MLFlow.mlflow")

# Load Data
wine = load_wine()
X = wine.data
y = wine.target
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.10, random_state=42)

# Define Params
max_depth = 100
n_estimators = 1500

# Set Experiment
mlflow.set_experiment('YT-MLOPS-Exp1')

# --- AUTOLOGGING MAGIC ---
# This single line will automatically log:
# 1. All parameters (max_depth, n_estimators)
# 2. The Model itself
# 3. Metrics (accuracy, etc.)
# 4. Artifacts (confusion matrix, feature importance)
mlflow.autolog() 
# -------------------------

with mlflow.start_run():
    # Train the model
    rf = RandomForestClassifier(max_depth=max_depth, n_estimators=n_estimators, random_state=42)
    rf.fit(X_train, y_train)

    # Make predictions
    y_pred = rf.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    # CUSTOM LOGGING
    # Even with autolog, you might want to log custom things, like this specific plot
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=wine.target_names, yticklabels=wine.target_names)
    plt.title('Confusion Matrix')
    plt.savefig("confusion_matrix.png")
    mlflow.log_artifact("confusion_matrix.png")
    
    # Tags
    mlflow.set_tags({"Author": 'Abhinav', "Project": "Wine Classification"})

    print(f"Run complete. Accuracy: {accuracy}")