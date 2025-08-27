# Machine Learning for ETF Selection

This project explores whether machine learning models can identify ETFs likely to have **positive returns** over a future period based on historical data. Rather than predicting exact price movements, the model classifies ETFs as likely gainers or not.

---

## Project Objective

Build a classifier to predict whether an ETF's return over the next period (e.g., 3 or 6 months) will be **greater than 0**, using only historical return-based features.

---

## Dataset

* **Source**: Historical daily prices of U.S. ETFs

* **Target variable**:
  `1` = ETF has a **positive return** in the next test window
  `0` = ETF has a **non-positive return**

* **Features**:

  * Return metrics
  * Volatility metrics

---

## Model Used

* **Model**: Random Forest Classifier
* **Metrics**:

  ```
  Test Accuracy:  0.691
  Test Precision: 0.875
  Test Recall:    0.753
  Test ROC AUC:   0.571
  ```

* **Model**: Gradient Boosting Classifier
* **Metrics**:

  ```
  Test Accuracy:  0.851
  Test Precision: 0.868
  Test Recall:    0.978
  Test ROC AUC:   0.574
  ```

* **Model**: Logistic Regression
* **Metrics**:

  ```
  Test Accuracy:  0.620
  Test Precision: 0.869
  Test Recall:    0.662
  Test ROC AUC:   0.501
  ```

---

## Next Steps

* Predict something specific that affects the price vs predicting the price that is influenced by a lot of noise (e.g. if trading corn futures, predict weather that will affect crop)
* Add a backtest to simulate how these predictions could inform portfolio decisions

---
