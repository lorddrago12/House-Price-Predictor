import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt

# 2. Prepare Small Sample Dataset
data = {
    "House_Size": [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0],
    "Price": [150, 200, 250, 300, 350, 400, 450, 500, 550],
}
df = pd.DataFrame(data)

# 3. Select Features and Target
X = df[["House_Size"]]  # Features (input)
y = df["Price"]         # Target (output)

# 4. Split Dataset into Training and Testing Sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# 5. Create and Train the Model
model = LinearRegression()
model.fit(X_train, y_train)

# 6. Make Predictions on Test Set
y_pred = model.predict(X_test)

# 7. Evaluate the Model
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print(f"Mean Squared Error (MSE): {mse:.2f}")
print(f"R-squared (R2): {r2:.2f}")

# 8. Visualize Data and Regression Line
plt.scatter(df["House_Size"], df["Price"], color="blue", label="Actual Price")
plt.plot(
    df["House_Size"],
    model.predict(df[["House_Size"]]),
    color="red",
    label="Predicted Price (Regression Line)",
)
plt.title("House Size vs Price")
plt.xlabel("House Size (1000 sq ft)")
plt.ylabel("Price (1000s $)")
plt.legend()
plt.show()
