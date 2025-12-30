# Amazon Product Sentiment Analyzer

## 📌 Project Overview

This project implements a **Sentiment Analysis** model using **Turi Create** to analyze customer reviews from Amazon. The goal is to build a classifier that can automatically determine whether a product review is **Positive** or **Negative** based solely on the text content.

The project goes beyond simple metrics by performing a deep-dive case study on a specific popular product ("Vulli Sophie the Giraffe") to visualize exactly what features the model associates with high and low sentiment.

## 📂 Dataset

The project utilizes the **Amazon Baby Products** dataset (`amazon_baby.sframe`).

* **Rows:** ~180,000 product reviews.
* **Key Columns:**
* `name`: The name of the product.
* `review`: The raw text of the user's feedback.
* `rating`: A 1-5 star rating provided by the user.



## ⚙️ Methodology

### 1. Data Preprocessing

* **Feature Engineering:** A `word_count` vector was created for each review to represent text frequency.
* **Target Definition:**
* **Positive (1):** Ratings of 4 or 5 stars.
* **Negative (0):** Ratings of 1 or 2 stars.
* **Neutral:** Ratings of 3 stars were removed to ensure a binary classification problem.



### 2. Model Architecture

A **Logistic Regression Classifier** was trained on the word count vectors.

* **Input:** Sparse vector of word counts.
* **Output:** Probability score (0 to 1) indicating the likelihood of the review being positive.

### 3. Evaluation

The model was evaluated using an **ROC Curve (Receiver Operating Characteristic)** to visualize the trade-off between the True Positive Rate and False Positive Rate.

## 🦒 Case Study: Vulli Sophie the Giraffe

To validate the model's real-world applicability, the notebook analyzes the most popular product in the dataset.

* **Most Positive Reviews:** The model successfully identified reviews praising the product's durability and appeal to infants.
* **Most Negative Reviews:** The model correctly flagged reviews containing words like "choking," "hazard," and "smell," assigning them extremely low probability scores.

## 📊 Usage Example

```python
import turicreate as tc

# 1. Load Data
products = tc.SFrame('amazon_baby.sframe')

# 2. Create Sentiment Target (Drop neutral 3-star reviews)
products = products[products['rating'] != 3]
products['sentiment'] = products['rating'] >= 4

# 3. Train Model
model = tc.logistic_classifier.create(
    products, 
    target='sentiment', 
    features=['word_count']
)

# 4. Predict Sentiment for a specific product
giraffe_reviews = products[products['name'] == 'Vulli Sophie the Giraffe']
giraffe_reviews['predicted_sentiment'] = model.predict(giraffe_reviews, output_type='probability')

# View the most positive review
print(giraffe_reviews.sort('predicted_sentiment', ascending=False)[0])

```

## 🛠 Prerequisites

* Python 3.8+
* Turi Create (`pip install turicreate`)
* Jupyter Notebook

---

**Author:** BAIHICH Mohamed
