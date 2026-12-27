import matplotlib.pyplot as plt
import pandas as pd

# Load dataset
data = pd.read_csv("data/student-mat.csv", sep=";")

# 1. Basic overview
print("Dataset shape:", data.shape)
print("\nFirst five records:")
print(data.head())

print("\nColumn names:")
print(data.columns.tolist())

print("\nDataset information:")
print(data.info())

print("\nMissing values:")
print(data.isnull().sum())

# 2. Statistical summary
print("\nSTATISTICAL SUMMARY")
print(data.describe())

print("\nUNIQUE VALUES")
print(data.nunique())

# 3. Target variable analysis
print("\nFINAL GRADE (G3) DISTRIBUTION")
print(data["G3"].value_counts().sort_index())
print("\nAVERAGE FINAL GRADE:", round(data["G3"].mean(), 2))
print("HIGHEST GRADE:", data["G3"].max())
print("LOWEST GRADE:", data["G3"].min())

# 4. Graph 1: Study time distribution
data["studytime"].value_counts().sort_index().plot(kind="bar")
plt.title("Student Study Time Distribution")
plt.xlabel("Study Time Category")
plt.ylabel("Number of Students")
plt.tight_layout()
plt.show()

# 5. Graph 2: Average final grade by study time
data.groupby("studytime")["G3"].mean().plot(kind="bar")
plt.title("Average Final Grade by Study Time")
plt.xlabel("Study Time Category")
plt.ylabel("Average Final Grade")
plt.tight_layout()
plt.show()
