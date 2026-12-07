import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
#Small dataset: study hours and attendance vs final exam score
data = {
    "study_hours": [1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0],
    "attendance": [60, 65, 70, 72, 75, 78, 80, 82, 85, 88, 90, 92, 95, 98],
    "exam_score": [42, 48, 52, 56, 61, 65, 69, 74, 78, 82, 86, 90, 93, 97],}
df = pd.DataFrame(data)
#Features (inputs) and target (exam score)
X = df[["study_hours", "attendance"]]
y = df["exam_score"]
#Split into 80% training and 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)
# Train linear regression model
model = LinearRegression()
model.fit(X_train, y_train)
# Evaluate on test data
predictions = model.predict(X_test)
print("MAE:", round(mean_absolute_error(y_test, predictions), 2))
print("R2 Score:", round(r2_score(y_test, predictions), 3))
#Quick check for a sample student
sample = pd.DataFrame({"study_hours": [5.0], "attendance": [85]})
print("Sample predicted score:", round(model.predict(sample)[0], 1))
