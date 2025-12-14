# -*- coding: utf-8 -*-
"""
Created on Mon Dec  8 12:28:08 2025

@author: cleme
"""

# Import libraries

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Load the chosen dataset

csv_path = "maj_us_flight_january_2024.csv"
df = pd.read_csv(csv_path)

print("\n=== Dataset Loaded ===")
print(f"Shape: {df.shape}")
print("\nColumn list :\n")
for i, col in enumerate(df.columns):
    print(f"{i:2d} : {col}") # remaining columns

#%%
# ------------------------
# Part 1 : Preprocessing
# ------------------------

# Remove the columns that won't be used for the Exploratory data analysis or the machine learning

df_clean = df.drop(['Tail_Number', 
                    'Dep_CityName', 
                    'Arr_CityName', 
                    'Dep_Delay',
                    'Dep_Delay_Tag',
                    'Dep_Delay_Type',
                    'Arr_Delay_Type',
                    'Flight_Duration',
                    'Distance_type',
                    'Delay_Carrier',
                    'Delay_Weather',
                    'Delay_NAS',
                    'Delay_Security',
                    'Delay_LastAircraft'], axis=1)

print(f"\nNew shape after removal: {df_clean.shape}")
print("\nRemaining features :\n")
for i, col in enumerate(df_clean.columns):
    print(f"{i:2d} : {col}") # remaining columns

# Convert column types

df_clean['FlightDate'] = pd.to_datetime(df_clean['FlightDate'])

categorical_column = ['Airline','Dep_Airport','Arr_Airport',
                    'DepTime_label','Manufacturer','Model'] # Features described with strings

for column in categorical_column :
    df_clean[column] = df_clean[column].astype('category')

# Check if there are any inconsistent values

df_clean.isna().sum() # Check for missing values
df_clean.describe()

# Remove duplicates

df_clean = df_clean.drop_duplicates()

# Create the target variable : is_delayed (1 for yes, 0 for no)

df_clean['is_delayed'] = (df_clean['Arr_Delay'] > 15).astype(int)

# Features and target
X = df_clean.drop(columns=["Arr_Delay", "is_delayed"])
y = df_clean["is_delayed"]

# Identify categorical and numerical columns
categorical_cols = X.select_dtypes(include=["object", "category"]).columns
numeric_cols = X.select_dtypes(include=["int64", "float64"]).columns

# Preprocessing
preprocess_log_reg = ColumnTransformer(
    transformers=[("num", StandardScaler(), numeric_cols),
                  ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols)])

preprocess_rf = ColumnTransformer(
    transformers=[("num", StandardScaler(), numeric_cols),
                  ("cat", OrdinalEncoder(), categorical_cols)])

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

#%%
# ------------------------
# Part 2 : Exploratory Data Analysis
# ------------------------

# 1. Distribution of arrival delays
plt.figure(figsize=(10,5))
sns.histplot(df_clean["Arr_Delay"], bins=200, kde=True)
plt.title("Distribution of arrival delays (minutes)")
plt.xlabel("Arrival delay (min)")
plt.xlim(-80, 200)  # removes outliers for readability
plt.show()

# 2. Which airlines are most delayed ?
plt.figure(figsize=(15,10))
airline_delay = df_clean.groupby("Airline")["is_delayed"].mean().sort_values()
sns.barplot(x=airline_delay.index,
            y=airline_delay.values)
plt.title("Average delay rate by airline")
plt.ylabel("Fraction of delayed flights")
plt.xticks(rotation=45)
plt.show()

# 3. Does aircraft age correlate with delay ?
plt.figure(figsize=(10,5))
sns.lineplot(data=df_clean, 
             x="Aicraft_age", 
             y="Arr_Delay")
plt.title("Average delay by aircraft age")
plt.xlabel("Aircraft age (years)")
plt.ylabel("Arrival delay (min)")
plt.ylim(-5,30)
plt.show()

# 4. Does time of day affect delays ?
plt.figure(figsize=(10,5))
dep_label_delay = df_clean.groupby("DepTime_label")["is_delayed"].mean()
sns.barplot(x=dep_label_delay.index,
            y=dep_label_delay.values)
plt.title("Delay rate by time of day")
plt.xlabel("Departure time")
plt.ylabel("Fraction delayed")
plt.show()

#%%
# ------------------------
# Part 3 : Classification : Model training & Comparison
# ------------------------

# 1) LOGISTIC REGRESSION

log_reg_model = Pipeline(steps=[("preprocess", preprocess_log_reg),
                                ("model", LogisticRegression(max_iter=500))])

log_reg_model.fit(X_train, y_train)

# 2) RANDOM FOREST

weights = {0: 1, 1: 3} # weight for non-delayed and delayed flights

rf_model = Pipeline(steps=[("preprocess", preprocess_rf),
                           ("model", RandomForestClassifier(max_depth=15, 
                                                            class_weight = weights,
                                                            n_jobs=-1, 
                                                            random_state=42))])

rf_model.fit(X_train, y_train)

#%%
# ------------------------
# Part 4 : Model Evaluation & Visualization
# ------------------------

## Evaluation : Logistic regression

# Evaluate
y_pred_lr = log_reg_model.predict(X_test)
print("\n=== Logistic Regression ===")
print("Accuracy:", accuracy_score(y_test, y_pred_lr))
print(classification_report(y_test, y_pred_lr))

# Confusion matrix
cm = confusion_matrix(y_test, y_pred_lr)
plt.figure(figsize=(6,4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix for Logistic Regression")
plt.xlabel("Predicted delay")
plt.ylabel("Actual delay")
plt.show()

## Evaluation : Random Forest

# Evaluate
y_pred_rf = rf_model.predict(X_test)
print("\n=== Random Forest ===")
print("Accuracy:", accuracy_score(y_test, y_pred_rf))
print(classification_report(y_test, y_pred_rf))

# Confusion matrix
cm = confusion_matrix(y_test, y_pred_rf)
plt.figure(figsize=(6,4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix for Random Forest")
plt.xlabel("Predicted delay")
plt.ylabel("Actual delay")
plt.show()

# Feature Importance
rf = rf_model.named_steps["model"]
preprocess_rf = rf_model.named_steps["preprocess"]
encoded_cat_rf = preprocess_rf.named_transformers_["cat"].get_feature_names_out(categorical_cols)
all_features_rf = np.concatenate([numeric_cols, encoded_cat_rf])
importances = rf.feature_importances_
rf_df = pd.DataFrame({"feature": all_features_rf,
                      "importance": importances})
rf_df = rf_df.sort_values(by="importance", ascending=False)
plt.figure(figsize=(10, 6))
sns.barplot(data=rf_df.head(5), x="importance", y="feature")
plt.title("Top 5 Feature Importances (Random Forest)")
plt.tight_layout()
plt.show()
