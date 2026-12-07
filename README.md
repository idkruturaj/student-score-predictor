* Student Exam Score Predictor

Simple machine learning project I built to practice basic linear regression in Python. It takes study hours and attendance percentage as inputs and predicts the final exam score.

* Libraries used
- Python
- Pandas
- Scikit-learn

* How it works
- Stores a small dataset of study hours, attendance, and exam scores in a Pandas DataFrame
- Splits the data 80/20 for training and testing
- Trains a `LinearRegression` model and checks the Mean Absolute Error and R2 score
- Runs a quick test prediction for 5 study hours and 85% attendance

* Running the code
Make sure pandas and scikit-learn are installed:
```bash
pip install pandas scikit-learn
python predict_score.py
