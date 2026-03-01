
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
df = pd.read_excel("house.data.xlsx")
X = df[["Area_sqft"]]        
y = df["Price_Lakhs"]        
model = LinearRegression()
model.fit(X, y)
plt.scatter(X, y, label="Actual Data")
plt.plot(X, model.predict(X), label="Regression Line")
plt.xlabel("Area (sqft)")
plt.ylabel("Price (Lakhs)")
plt.title("Simple Linear Regression - House Price Prediction")
plt.legend()
plt.show()
print("\n---- House Price Prediction ----")
area = float(input("Enter the area of the house (in sqft): "))
predicted_price = model.predict([[area]])[0]
print(f"\nEstimated House Price for {area} sqft is: {predicted_price:.2f} Lakhs")
plt.scatter(X, y, label="Actual Data")
plt.plot(X, model.predict(X), label="Regression Line")
plt.scatter(area, predicted_price, s=100, label="Your Input Point")

plt.xlabel("Area (sqft)")
plt.ylabel("Price (Lakhs)")
plt.title("Predicted Price Visualization")
plt.legend()
plt.show()