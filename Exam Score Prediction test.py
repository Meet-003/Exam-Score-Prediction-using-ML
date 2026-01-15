# =============================== Exam Score Prediction (REGRESSION)

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

df = pd.read_csv("Exam_Score_Prediction.csv")

print("\nDataset Info:")
print(df.info())

print("\nFirst 5 rows:")
print(df.head())

print("\nMissing Values:")
print(df.isnull().sum())

# Convert text columns to numeric
df = pd.get_dummies(df, drop_first=True)

X = df.drop(columns=["exam_score"])
y = df["exam_score"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


lr = LinearRegression()
svr = SVR(kernel="rbf")
knn = KNeighborsRegressor(n_neighbors=5)
rf = RandomForestRegressor(n_estimators=200, random_state=42)

lr.fit(X_train, y_train)
svr.fit(X_train, y_train)
knn.fit(X_train, y_train)
rf.fit(X_train, y_train)

y_pred_lr = lr.predict(X_test)
y_pred_svr = svr.predict(X_test)
y_pred_knn = knn.predict(X_test)
y_pred_rf = rf.predict(X_test)


def evaluate_model(name, y_true, y_pred):
    print(f"\n{name}")
    print("MAE :", mean_absolute_error(y_true, y_pred))
    print("MSE :", mean_squared_error(y_true, y_pred))
    print("R2  :", r2_score(y_true, y_pred))

evaluate_model("Linear Regression", y_test, y_pred_lr)
evaluate_model("SVR", y_test, y_pred_svr)
evaluate_model("KNN Regressor", y_test, y_pred_knn)
evaluate_model("Random Forest Regressor", y_test, y_pred_rf)

# IMPORTANT: number of values must match feature count
sample_student = X.iloc[0].values.reshape(1, -1)
sample_student = scaler.transform(sample_student)

predicted_score = rf.predict(sample_student)
print("\nPredicted Exam Score (Random Forest):", predicted_score[0])
