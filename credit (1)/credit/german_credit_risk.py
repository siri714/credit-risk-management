import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from xgboost import XGBClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_curve, auc
from sklearn.impute import KNNImputer

# Load Data
data = pd.read_csv('german_credit_data.csv')  # Update with correct file path
data.drop(["Unnamed: 0"], axis=1, inplace=True)

# Step 1: Copy the dataset
dataset = data.copy()

# Step 2: Identify categorical features
categorical_features = dataset.select_dtypes(include=['object']).columns

# Step 3: Encode categorical features using Label Encoding (excluding NaNs)
label_encoders = {}
for feature in categorical_features:
    label_encoders[feature] = LabelEncoder()
    non_missing_mask = dataset[feature].notnull()
    dataset.loc[non_missing_mask, feature] = label_encoders[feature].fit_transform(dataset.loc[non_missing_mask, feature])

# Step 4: Impute missing values with Mode
for feature in categorical_features:
    mode_value = dataset[feature].mode()[0]
    dataset[feature] = dataset[feature].apply(lambda x: mode_value if pd.isna(x) else x)

# Step 5: Reverse Label Encoding
for feature in categorical_features:
    dataset[feature] = dataset[feature].astype(int)
    dataset[feature] = label_encoders[feature].inverse_transform(dataset[feature])

# Feature Engineering
data = dataset

data = pd.get_dummies(data, columns=categorical_features, drop_first=True)

# Identify numerical columns
numerical_cols = data.select_dtypes(include=["int64", "float64"]).columns.drop("Risk_good", errors='ignore')


# Splitting Data
X = data.drop(columns=["Risk_good"])
y = data["Risk_good"]  #.map({'True': 1, 'False': 0})

#print(data.head(10))
#print(X.head(10))
print(y.head(10))

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

print(y_test.isnull().sum())

# Standardize Numerical Features
scaler = StandardScaler()
X_train[numerical_cols] = scaler.fit_transform(X_train[numerical_cols])
X_test[numerical_cols] = scaler.transform(X_test[numerical_cols])

# Define cross-validation strategy
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Decision Tree with Hyperparameter Tuning
param_grid_dt = {'max_depth': [3, 5, 10], 'min_samples_split': [2, 5, 10], 'criterion': ['gini', 'entropy']}
dt_model = GridSearchCV(DecisionTreeClassifier(random_state=42), param_grid_dt, cv=cv, scoring='accuracy')
dt_model.fit(X_train, y_train)
dt_best = dt_model.best_estimator_
dt_y_pred = dt_best.predict(X_test)

cv_scores = cross_val_score(dt_best, X_train, y_train, cv=5)
print("CV Mean:", np.mean(cv_scores), "Std Dev:", np.std(cv_scores))


# XGBoost with Early Stopping and Cross-Validation
xgb_model = XGBClassifier(learning_rate=0.1, n_estimators=500, max_depth=5, eval_metric="logloss")

# Train the model with early stopping
xgb_model.fit(
    X_train, y_train,
    eval_set=[(X_test, y_test)],
    verbose=False 
)

# Make predictions
xgb_y_pred = xgb_model.predict(X_test)

# Evaluate Decision Tree Model
print("Best Decision Tree Parameters:", dt_model.best_params_)
print("Decision Tree Accuracy:", accuracy_score(y_test, dt_y_pred))
print("Decision Tree Classification Report:\n", classification_report(y_test, dt_y_pred))
print("Decision Tree Confusion Matrix:\n", confusion_matrix(y_test, dt_y_pred))

# Evaluate XGBoost Model
#print("XGBoost Cross-Validation Mean Accuracy:", np.mean(cross_val_scores))
print("XGBoost Accuracy:", accuracy_score(y_test, xgb_y_pred))
print("XGBoost Classification Report:\n", classification_report(y_test, xgb_y_pred))
print("XGBoost Confusion Matrix:\n", confusion_matrix(y_test, xgb_y_pred))

# ROC Curve for XGBoost
fpr, tpr, _ = roc_curve(y_test, xgb_model.predict_proba(X_test)[:, 1])
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, label=f'XGBoost AUC = {auc(fpr, tpr):.2f}')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('XGBoost ROC Curve')
plt.legend()
plt.show()

# Confusion Matrix Visualization for XGBoost
plt.figure(figsize=(6, 5))
sns.heatmap(confusion_matrix(y_test, xgb_y_pred), annot=True, fmt='d', cmap='Blues')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('XGBoost Confusion Matrix')
plt.show()


results = xgb_model.evals_result()

plt.plot(results["validation_0"]["logloss"], label="Validation Loss")
plt.xlabel("Iterations")
plt.ylabel("Log Loss")
plt.title("XGBoost Training Convergence")
plt.legend()
plt.show()