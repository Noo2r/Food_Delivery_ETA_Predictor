# 🛵 Food Delivery Time Predictor

Predict how many minutes a food order will take to reach the customer, using Machine Learning.

The project covers the whole ML workflow: data exploration, cleaning, encoding, training a **Linear Regression** model, evaluation, and an interactive **Streamlit** web app that gives a delivery-time estimate in one click.

| MAE | RMSE | MSE | R² |
| --- | --- | --- | --- |
| **5.52 min** | **7.88 min** | **62.04** | **0.7619** |

> On average, the model's predictions are within about **5.5 minutes** of the real delivery time.

---

## 📑 Table of Contents

1. [Problem Statement](#-problem-statement)
2. [Project Structure](#-project-structure)
3. [Dataset](#-dataset)
4. [Data Preprocessing](#-data-preprocessing)
5. [Model](#-model)
6. [Results](#-results)
7. [GUI (Streamlit App)](#-gui-streamlit-app)
8. [How to Run](#-how-to-run)
9. [Limitations & Future Work](#-limitations--future-work)
10. [Author](#-author)

---

## 🎯 Problem Statement

Food delivery platforms promise customers an arrival time. When that promise is wrong:

- **Customers** get frustrated by late orders, which leads to complaints and refunds.
- **Couriers** are hard to plan and assign without knowing how long each trip will take.
- **Restaurants** can't time food preparation to the courier's arrival.

Delivery time depends on many factors at once: distance, traffic, weather, vehicle, how busy the restaurant is, and the courier's experience.

**Goal:** given the details of a new order, predict its delivery time in minutes *before* it leaves the restaurant.
The target is a continuous number, so this is a **supervised regression** problem.

---

## 📁 Project Structure

```
Final Project/
├── app.py                         # Streamlit GUI
├── requirements.txt               # Python dependencies
├── README.md
├── data/
│   └── food_delivery_eta.csv      # Raw dataset (2,845 orders)
├── models/
│   ├── delivery_model.pkl         # Trained Linear Regression model
│   └── preprocessing.pkl          # Column order + dropdown options for the app
└── notebook/
    └── model_development.ipynb    # EDA, cleaning, training and evaluation
```

---

## 📊 Dataset

`data/food_delivery_eta.csv`: **2,845 rows × 14 columns** (13 features + 1 target).

**Target:** `delivery_time_min` is the delivery time in minutes. It ranges from 12.4 to 198.9 minutes, with a mean of about 45.9 minutes.

| Feature | Type | Values / Range |
| --- | --- | --- |
| `distance_km` | Numeric | 0.46 – 44.53 km |
| `preparation_time_min` | Numeric | 4 – 90 min |
| `courier_experience_years` | Numeric | 0 – 12 years |
| `courier_rating` | Numeric | 3.4 – 5.0 |
| `restaurant_active_orders` | Numeric | 0 – 22 |
| `traffic_level` | Categorical | Low, Medium, High, Very High |
| `weather_condition` | Categorical | Clear, Cloudy, Foggy, Rainy, Windy |
| `time_of_day` | Categorical | Morning, Afternoon, Evening, Night |
| `day_type` | Categorical | Weekday, Weekend |
| `vehicle_type` | Categorical | Bicycle, Scooter, Motorcycle, Car |
| `order_size` | Categorical | Small, Medium, Large |
| `cuisine_type` | Categorical | Asian, Desserts, Fast Food, Grill, Healthy, Pizza |
| `is_batched_order` | Categorical | Yes, No |

**Data-quality issues found:**

- **258 missing values** (in experience, weather, traffic, rating, preparation time and the target)
- **45 duplicate rows**
- **Messy labels**, e.g. `"HIGH"`, `" Low"`, `"Med"`, `"Sunny"`, `"Bike"`, `"Motorbike"`, `"Y"/"N"`

**Key EDA insights:**

- Most deliveries take **30–60 minutes**.
- **Distance** and **preparation time** have the strongest relationship with delivery time.
- **Heavier traffic means slower deliveries.**

---

## 🧹 Data Preprocessing

| # | Step | Result |
| --- | --- | --- |
| 1 | Strip spaces, convert to Title Case, map synonyms (`Med→Medium`, `Sunny→Clear`, `Bike→Bicycle`, `Y/N→Yes/No`, …) | Consistent categories |
| 2 | Remove duplicate rows | 2,845 → **2,800** rows |
| 3 | Drop rows with a missing target; fill missing numbers with the **median**; fill missing traffic/weather with the **mode** | **2,789** rows, **0** missing |
| 4 | One-Hot Encoding with `pd.get_dummies(drop_first=True)` | **27** input features |
| 5 | Train/test split 80/20 (`random_state=42`) | **2,231** train / **558** test |

---

## 🤖 Model

**Algorithm:** `LinearRegression` from scikit-learn.

```
ŷ = b + w₁x₁ + w₂x₂ + … + wₙxₙ
```

The model starts from a base time (intercept = **23.21**) and adds or subtracts minutes for each feature.

**Why Linear Regression?** It's simple, fast and interpretable, and it is a strong baseline that more complex models have to beat.

**What the model learned (key weights):**

| Feature | Weight | Meaning |
| --- | --- | --- |
| Distance | **+3.32** | Each extra km adds ~3.3 min |
| Preparation time | **+0.98** | Each extra prep minute adds ~1 min |
| Courier rating | **−1.20** | Higher-rated couriers are slightly faster |
| Courier experience | **−0.36** | Each extra year saves ~0.4 min |
| Traffic: Very High (vs High) | **+5.72** | Adds ~5.7 min |
| Traffic: Low (vs High) | **−7.51** | Saves ~7.5 min |
| Weather: Rainy (vs Clear) | **+5.69** | Adds ~5.7 min |
| Weather: Foggy (vs Clear) | **+4.13** | Adds ~4.1 min |
| Vehicle: Motorcycle (vs Bicycle) | **−9.45** | Saves ~9.5 min |
| Vehicle: Scooter (vs Bicycle) | **−6.54** | Saves ~6.5 min |
| Vehicle: Car (vs Bicycle) | **−6.32** | Saves ~6.3 min |

---

## 📈 Results

Evaluated on the **558 test orders** the model never saw during training:

| Metric | Value | Meaning |
| --- | --- | --- |
| MAE | **5.52 min** | Average error per prediction |
| RMSE | **7.88 min** | Typical error; big misses count more |
| MSE | **62.04** | Average squared error (minutes²) |
| R² | **0.7619** | Explains ~76% of the variation in delivery time |

---

## 🖥️ GUI (Streamlit App)

`app.py` loads the saved model and preprocessing info, then shows a form with three sections:

| Section | Inputs |
| --- | --- |
| 📦 **Order** | Distance, preparation time, restaurant active orders, order size, cuisine, batched order |
| 🌦️ **Conditions** | Traffic level, weather, time of day, day type |
| 🧑 **Courier** | Vehicle type, experience (years), rating |

When you click **🔮 Predict Delivery Time**, the app:

1. Puts the inputs in a table with the same columns as the training data
2. Applies the same One-Hot Encoding and aligns the columns with `model_columns`
3. Shows the **estimated delivery time in minutes**

<!-- Add a screenshot of the app here, for example: ![App screenshot](images/app.png) -->

---

## 🚀 How to Run

**Requirements:** Python 3.9 or newer.

1. **Open a terminal in the project folder**

   ```bash
   cd "Final Project"
   ```

2. **(Optional) Create a virtual environment**

   ```bash
   python -m venv venv
   # Windows
   venv\Scripts\activate
   # macOS / Linux
   source venv/bin/activate
   ```

3. **Install the dependencies**

   ```bash
   pip install -r requirements.txt
   ```

4. **Run the app**

   ```bash
   streamlit run app.py
   ```

5. The app opens in your browser at **http://localhost:8501**. Fill in the order details and click **Predict Delivery Time**.

To stop the app, press `Ctrl + C` in the terminal.

**Re-training the model (optional):** open `notebook/model_development.ipynb` and run all cells. It rebuilds `models/delivery_model.pkl` and `models/preprocessing.pkl`.

> **Note:** the model was saved with scikit-learn **1.8.0**. If a newer version shows an `InconsistentVersionWarning`, the app still works. To hide the warning, run `pip install scikit-learn==1.8.0`.

---

## ⚠️ Limitations & Future Work

**Limitations**

- Linear Regression assumes each factor adds a fixed amount of time, so it can't capture interactions between factors.
- A few very long-distance orders are outliers and cause the largest errors.
- The dataset is limited in size.

**Future work**

- Try **Random Forest** and **XGBoost**
- Hyperparameter tuning and **cross-validation**
- Use **real-time traffic & weather** APIs
- **Deploy** the app to the cloud (e.g. Streamlit Community Cloud)

---

## 👤 Author

**Nour Eldin**
Machine Learning Project · 2026
