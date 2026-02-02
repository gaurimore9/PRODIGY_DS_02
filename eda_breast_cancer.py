# EDA on Breast Cancer Wisconsin Dataset
# Internship Task: Data Cleaning and Exploratory Data Analysis

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer

# ------------------ Load Dataset ------------------
data = load_breast_cancer()
df = pd.DataFrame(data.data, columns=data.feature_names)
df['target'] = data.target  # 0 = Malignant, 1 = Benign

# ------------------ Data Cleaning ------------------
print("Missing Values in Dataset:")
print(df.isnull().sum())

# ------------------ Exploratory Data Analysis ------------------

# 1. Distribution of target variable
plt.figure()
df['target'].value_counts().plot(kind='bar')
plt.xlabel("Class (0 = Malignant, 1 = Benign)")
plt.ylabel("Count")
plt.title("Distribution of Tumor Classes")
plt.show()

# 2. Histogram of mean radius
plt.figure()
plt.hist(df['mean radius'], bins=10)
plt.xlabel("Mean Radius")
plt.ylabel("Frequency")
plt.title("Distribution of Mean Radius")
plt.show()

# 3. Scatter plot: Mean radius vs Mean texture
plt.figure()
plt.scatter(df['mean radius'], df['mean texture'])
plt.xlabel("Mean Radius")
plt.ylabel("Mean Texture")
plt.title("Mean Radius vs Mean Texture")
plt.show()

# 4. Boxplot: Mean radius by tumor type
plt.figure()
df.boxplot(column='mean radius', by='target')
plt.xlabel("Target (0 = Malignant, 1 = Benign)")
plt.ylabel("Mean Radius")
plt.title("Mean Radius by Tumor Type")
plt.suptitle("")
plt.show()

print("EDA completed successfully.")
