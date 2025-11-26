import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.datasets import fetch_california_housing

california_housing = fetch_california_housing()
X = pd.DataFrame(california_housing.data, columns=california_housing.feature_names)
y = pd.Series(california_housing.target)

# Train aur test data mein divide karna
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Model banaye
model = LinearRegression()

# Model ko training data se train karna
model.fit(X_train, y_train)

# Test data par predictions lagaye
y_pred = model.predict(X_test)

# Model ki accuracy check karna
score = model.score(X_test, y_test)
print(f"Model Accuracy: {score:.4f}")

# Predictions display karna
print("\nPehle 5 predictions:")
print(y_pred[:5])
print("\nActual values:")
print(y_test.values[:5])

# Predictions ko CSV mein save karna (optional)
results = pd.DataFrame({'Actual': y_test.values, 'Predicted': y_pred})
print("\nResults:")
print(results.head(10))