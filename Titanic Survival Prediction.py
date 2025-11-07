import numpy as np
import pandas as pd

    
train = pd.read_csv("D:\\s data\\train.xls")
test = pd.read_csv("D:\\s data\\test.xls")
print("Train shape:", train.shape)
print("Test shape:", test.shape)
print("\nTrain columns:", train.columns.tolist())
train.head()


#hadling the missing values

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Drop non-useful columns (adjust if your dataset differs)
drop_cols = ['PassengerId', 'Name', 'Ticket', 'Cabin']
train = train.drop(columns=[col for col in drop_cols if col in train.columns], errors='ignore')

# Split features and target
X = train.drop('Survived', axis=1)
y = train['Survived']

# Separate numerical and categorical columns
num_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
cat_cols = X.select_dtypes(include=['object']).columns.tolist()

# Preprocessing pipelines
num_pipe = Pipeline([('imputer', SimpleImputer(strategy='median'))])
cat_pipe = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer([
    ('num', num_pipe, num_cols),
    ('cat', cat_pipe, cat_cols)
])

# Model pipeline
model = Pipeline([
    ('preproc', preprocessor),
    ('clf', LogisticRegression(max_iter=1000))
])

# Evaluate using cross-validation
scores = cross_val_score(model, X, y, cv=5, scoring='accuracy')
print(f"Cross-validation accuracy: {scores.mean():.3f}")


#Train and predict on test data

model.fit(X, y)

# Prepare test data (ensure same columns)
test_prepared = test.drop(columns=[col for col in drop_cols if col in test.columns], errors='ignore')

# Predict
predictions = model.predict(test_prepared)

# If PassengerId exists in test set, include it
output = pd.DataFrame({
    'PassengerId': test['PassengerId'] if 'PassengerId' in test.columns else range(len(test)),
    'Survived': predictions
})

output.to_csv('submission.csv', index=False)
print(" Prediction file 'submission.csv' created.")


import joblib
joblib.dump(model, "titanic_model.joblib")

#Visualize
import seaborn as sns
import matplotlib.pyplot as plt

sns.countplot(x='Survived', data=train)
plt.title("Survival Distribution")
plt.show()

sns.barplot(x='Sex', y='Survived', data=train)
plt.title("Survival Rate by Gender")
plt.show()



