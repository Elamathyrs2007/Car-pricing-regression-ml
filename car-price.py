# Step 1: Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# Step 2: Load dataset
data = pd.read_csv("car-data.csv")

# Step 3: View dataset
print(data.head())
print(data.info())
print(data.sample())

# Step 4: Handle missing values
data = data.dropna()

# Step 5: Convert categorical data (like brand) into numbers
data = pd.get_dummies(data, drop_first=True)


# Step 6: Split features and target
# Replace 'price' with your actual column name if different
X = data.drop("Selling_Price", axis=1)
y = data["Selling_Price"]

#This helps you confirm:
#Did I remove the correct column?
#Is my target correct?
print(X.head())
print(y.head())

#train and testing the data by splitting
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

#to check the sizes
print(X_train.shape)
print(X_test.shape)

# Linear regression
lr_model = LinearRegression()
lr_model.fit(X_train, y_train)
lr_pred = lr_model.predict(X_test)


# Random Forest
rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
rf_pred = rf_model.predict(X_test)

#Evaluate
print("----- Linear Regression -----")
print("MAE:", mean_absolute_error(y_test, lr_pred))
print("R2:", r2_score(y_test, lr_pred))

print("\n----- Random Forest -----")
print("MAE:", mean_absolute_error(y_test, rf_pred))
print("R2:", r2_score(y_test, rf_pred))


#plot for random forest
plt.scatter(y_test, rf_pred)
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Random Forest : Actual vs Predicted")
plt.plot(y_test, y_test)
plt.show()

#plot for linear regression
plt.scatter(y_test, lr_pred)
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Linear Regression: Actual vs Predicted")
plt.plot(y_test, y_test)
plt.show()

#comparing two model
print("\nBest Model:",
      "Random Forest" if r2_score(y_test, rf_pred) > r2_score(y_test, lr_pred)
      else "Linear Regression")
