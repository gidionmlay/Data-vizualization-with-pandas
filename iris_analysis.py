"""
Analyzing Data with Pandas and Visualizing Results with Matplotlib
Dataset: Iris Dataset
Author: Student Assignment
Date: October 2025
"""

# Import necessary libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
import numpy as np

# Set style for better-looking plots
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)

print("="*60)
print("TASK 1: LOAD AND EXPLORE THE DATASET")
print("="*60)

# Load the Iris dataset
try:
    iris = load_iris()
    # Create a DataFrame
    df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
    df['species'] = iris.target
    # Map species numbers to names
    species_names = {0: 'setosa', 1: 'versicolor', 2: 'virginica'}
    df['species'] = df['species'].map(species_names)
    
    print("\n✓ Dataset loaded successfully!")
    print(f"Dataset shape: {df.shape}")
    
except Exception as e:
    print(f"Error loading dataset: {e}")

# Display first few rows
print("\n--- First 5 rows of the dataset ---")
print(df.head())

# Explore the structure
print("\n--- Dataset Information ---")
print(df.info())

print("\n--- Data Types ---")
print(df.dtypes)

# Check for missing values
print("\n--- Missing Values ---")
missing_values = df.isnull().sum()
print(missing_values)

if missing_values.sum() == 0:
    print("\n✓ No missing values found in the dataset!")
else:
    print("\n⚠ Missing values detected. Cleaning the data...")
    # Fill numerical columns with mean
    for col in df.select_dtypes(include=[np.number]).columns:
        df[col].fillna(df[col].mean(), inplace=True)
    # Fill categorical columns with mode
    for col in df.select_dtypes(include=['object']).columns:
        df[col].fillna(df[col].mode()[0], inplace=True)
    print("✓ Missing values handled!")

print("\n" + "="*60)
print("TASK 2: BASIC DATA ANALYSIS")
print("="*60)

# Basic statistics
print("\n--- Basic Statistics of Numerical Columns ---")
print(df.describe())

# Group by species and compute mean
print("\n--- Mean Values by Species ---")
grouped_means = df.groupby('species').mean()
print(grouped_means)

# Additional analysis
print("\n--- Key Findings ---")
print(f"1. Total number of samples: {len(df)}")
print(f"2. Number of species: {df['species'].nunique()}")
print(f"3. Samples per species:\n{df['species'].value_counts()}")

# Identify patterns
print("\n--- Interesting Patterns ---")
for col in df.columns[:-1]:
    max_species = grouped_means[col].idxmax()
    min_species = grouped_means[col].idxmin()
    print(f"• {col}: Highest in {max_species}, Lowest in {min_species}")

print("\n" + "="*60)
print("TASK 3: DATA VISUALIZATION")
print("="*60)

# Create a figure with 4 subplots
fig, axes = plt.subplots(2, 2, figsize=(15, 12))
fig.suptitle('Iris Dataset Analysis - Comprehensive Visualization', fontsize=16, fontweight='bold')

# 1. Line Chart - Trend of features across sample index
ax1 = axes[0, 0]
df_sorted = df.sort_values('sepal length (cm)')
for col in df.columns[:-1]:
    ax1.plot(df_sorted.index, df_sorted[col], label=col, linewidth=2, alpha=0.7)
ax1.set_title('Feature Trends Across Samples (Sorted by Sepal Length)', fontsize=12, fontweight='bold')
ax1.set_xlabel('Sample Index', fontsize=10)
ax1.set_ylabel('Measurement (cm)', fontsize=10)
ax1.legend(loc='best', fontsize=8)
ax1.grid(True, alpha=0.3)

# 2. Bar Chart - Average measurements by species
ax2 = axes[0, 1]
grouped_means.plot(kind='bar', ax=ax2, width=0.8, colormap='viridis')
ax2.set_title('Average Feature Measurements by Species', fontsize=12, fontweight='bold')
ax2.set_xlabel('Species', fontsize=10)
ax2.set_ylabel('Average Measurement (cm)', fontsize=10)
ax2.legend(title='Features', fontsize=8, loc='upper left')
ax2.set_xticklabels(ax2.get_xticklabels(), rotation=45)
ax2.grid(True, alpha=0.3, axis='y')

# 3. Histogram - Distribution of petal length
ax3 = axes[1, 0]
for species in df['species'].unique():
    species_data = df[df['species'] == species]['petal length (cm)']
    ax3.hist(species_data, bins=15, alpha=0.6, label=species, edgecolor='black')
ax3.set_title('Distribution of Petal Length by Species', fontsize=12, fontweight='bold')
ax3.set_xlabel('Petal Length (cm)', fontsize=10)
ax3.set_ylabel('Frequency', fontsize=10)
ax3.legend(title='Species', fontsize=9)
ax3.grid(True, alpha=0.3, axis='y')

# 4. Scatter Plot - Sepal vs Petal measurements
ax4 = axes[1, 1]
colors = {'setosa': 'red', 'versicolor': 'green', 'virginica': 'blue'}
for species in df['species'].unique():
    species_data = df[df['species'] == species]
    ax4.scatter(species_data['sepal length (cm)'], 
               species_data['petal length (cm)'],
               c=colors[species], 
               label=species, 
               alpha=0.7, 
               s=100,
               edgecolors='black',
               linewidth=0.5)
ax4.set_title('Sepal Length vs Petal Length', fontsize=12, fontweight='bold')
ax4.set_xlabel('Sepal Length (cm)', fontsize=10)
ax4.set_ylabel('Petal Length (cm)', fontsize=10)
ax4.legend(title='Species', fontsize=9)
ax4.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

print("\n✓ All visualizations created successfully!")

# Additional Analysis - Correlation Matrix
print("\n--- Correlation Analysis ---")
correlation_matrix = df[df.columns[:-1]].corr()
print(correlation_matrix)

# Create correlation heatmap
plt.figure(figsize=(10, 8))
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, 
            square=True, linewidths=1, cbar_kws={"shrink": 0.8})
plt.title('Feature Correlation Heatmap', fontsize=14, fontweight='bold', pad=20)
plt.tight_layout()
plt.show()

print("\n" + "="*60)
print("FINDINGS AND OBSERVATIONS")
print("="*60)
print("""
1. Dataset Overview:
   • The Iris dataset contains 150 samples with 4 features
   • Three species are equally represented (50 samples each)
   • No missing values in the dataset

2. Statistical Insights:
   • Virginica species has the largest average measurements
   • Setosa species has the smallest average measurements
   • Petal measurements vary more than sepal measurements

3. Correlation Findings:
   • Strong positive correlation between petal length and width (0.96)
   • Strong positive correlation between sepal length and petal length (0.87)
   • Weak correlation between sepal length and width

4. Distribution Patterns:
   • Setosa is clearly separable from other species
   • Versicolor and Virginica show some overlap in measurements
   • Petal length is the most distinguishing feature

5. Visualization Insights:
   • The scatter plot shows clear clustering by species
   • Histogram reveals distinct distributions for each species
   • Bar chart confirms systematic differences across species
""")

print("\n" + "="*60)
print("ANALYSIS COMPLETE!")
print("="*60)