import pandas as pd

# Load dataset
data = pd.read_csv("data/student-mat.csv", sep=";")

# Display first five records
print(data.head())

# Display number of rows and columns
print(data.shape)

# Display column names
print(data.columns)

# Display dataset information
print(data.info())

# Check missing values
print(data.isnull().sum())

import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
data = pd.read_csv("data/student-mat.csv", sep=";")

# 1. Basic information
print("\nDATASET INFORMATION")
print(data.info())

# 2. Statistical summary
print("\nSTATISTICAL SUMMARY")
print(data.describe())

# 3. Check unique values
print("\nUNIQUE VALUES")
print(data.nunique())

# 4. Check target variable
print("\nFINAL GRADES")
print(data["G3"].value_counts().sort_index())

# 5. Study time distribution
data["studytime"].value_counts().sort_index().plot(kind="bar")

plt.title("Student Study Time Distribution")
plt.xlabel("Study Time Category")
plt.ylabel("Number of Students")
plt.show()

# 6. Study time vs final grade
data.groupby("studytime")["G3"].mean().plot(kind="bar")

plt.title("Average Final Grade by Study Time")
plt.xlabel("Study Time Category")
plt.ylabel("Average Final Grade")
plt.show()

# Statistical analysis

print("\nSTATISTICAL SUMMARY")
print(data.describe())

# Check unique values
print("\nUNIQUE VALUES")
print(data.nunique())

# Analyze final grades
print("\nFINAL GRADE ANALYSIS")
print(data["G3"].value_counts().sort_index())

# Average final grade
print("\nAVERAGE FINAL GRADE")
print(data["G3"].mean())

# Highest and lowest final grade
print("\nHIGHEST GRADE:", data["G3"].max())
print("LOWEST GRADE:", data["G3"].min())

import matplotlib.pyplot as plt

# Graph 1: Study time distribution
data["studytime"].value_counts().sort_index().plot(kind="bar")

plt.title("Study Time Distribution")
plt.xlabel("Study Time")
plt.ylabel("Number of Students")
plt.show()


# Graph 2: Average grade by study time
data.groupby("studytime")["G3"].mean().plot(kind="bar")

plt.title("Average Final Grade by Study Time")
plt.xlabel("Study Time")
plt.ylabel("Average Grade")
plt.show()


