## House Price Predictor

This is a very simple **first machine learning project** that uses linear regression to predict house prices based on house size.

The script:
- Creates a tiny sample dataset of house sizes and prices
- Splits the data into training and test sets
- Trains a `LinearRegression` model from `scikit-learn`
- Evaluates it with **Mean Squared Error (MSE)** and **R-squared (R2)**
- Plots the data points and the regression line using `matplotlib`

### 1. Requirements

You need **Python 3.8+** and the following packages:

- `pandas`
- `scikit-learn`
- `matplotlib`

Install them with:

```bash
pip install pandas scikit-learn matplotlib
```

### 2. Project Structure

- `main.py` – main script that trains and evaluates the model and shows the plot
- `README.md` – this documentation

### 3. How to Run

From the project folder:

```bash
cd "c:\Users\Hp\Desktop\Coding Porjects\House Price Predicter"
python main.py
```

You should see:

- Printed MSE and R2 values in the terminal
- A pop-up window with a scatter plot of the data and a red regression line

### 4. Next Steps / Ideas

Here are a few ways you can extend this project:

- Add more features (e.g., number of bedrooms, age of house)
- Load data from a CSV file instead of hard-coding it
- Try different models (e.g., polynomial regression)
- Save the trained model and use it to predict new house prices

### Preview

<img width="647" height="560" alt="image" src="https://github.com/user-attachments/assets/63c3cba5-f3c7-4d25-be82-ed621e8b7601" />
