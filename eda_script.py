"""
EDA Script - House Price Prediction
Run this if Jupyter notebook has issues
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# Settings
plt.style.use('default')
sns.set_palette('husl')

print("="*60)
print("HOUSE PRICE PREDICTION - EDA")
print("="*60)

# ==========================================
# 1. LOAD DATA
# ==========================================
print("\n--- 1. LOADING DATA ---")
train_df = pd.read_csv('train_100k.csv')
test_df = pd.read_csv('test_100k.csv')

print(f"Train shape: {train_df.shape}")
print(f"Test shape: {test_df.shape}")

print("\nFirst 5 rows:")
print(train_df.head())

# ==========================================
# 2. BASIC INFORMATION
# ==========================================
print("\n" + "="*60)
print("--- 2. BASIC INFORMATION ---")
print("\nDataset Info:")
print(train_df.info())

print("\nBasic Statistics:")
print(train_df.describe())

# Check missing values
print("\n--- Missing Values ---")
missing = train_df.isnull().sum()
if missing.sum() == 0:
    print("✓ No missing values found!")
else:
    print(missing[missing > 0])

# ==========================================
# 3. TARGET VARIABLE ANALYSIS
# ==========================================
print("\n" + "="*60)
print("--- 3. TARGET VARIABLE (SalePrice) ---")

print(f"\nMean SalePrice: ${train_df['SalePrice'].mean():,.2f}")
print(f"Median SalePrice: ${train_df['SalePrice'].median():,.2f}")
print(f"Min SalePrice: ${train_df['SalePrice'].min():,.2f}")
print(f"Max SalePrice: ${train_df['SalePrice'].max():,.2f}")
print(f"Std Dev: ${train_df['SalePrice'].std():,.2f}")

# Plot distribution
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Histogram
axes[0].hist(train_df['SalePrice'], bins=50, color='skyblue', edgecolor='black')
axes[0].set_title('SalePrice Distribution', fontsize=14, fontweight='bold')
axes[0].set_xlabel('Sale Price')
axes[0].set_ylabel('Frequency')
axes[0].axvline(train_df['SalePrice'].mean(), color='red', linestyle='--', 
               label=f"Mean: {train_df['SalePrice'].mean():.0f}")
axes[0].legend()

# Box plot
axes[1].boxplot(train_df['SalePrice'], vert=True)
axes[1].set_title('SalePrice Box Plot', fontsize=14, fontweight='bold')
axes[1].set_ylabel('Sale Price')

# Q-Q plot
stats.probplot(train_df['SalePrice'], dist="norm", plot=axes[2])
axes[2].set_title('Q-Q Plot', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.savefig('outputs/price_distribution.png', dpi=300, bbox_inches='tight')
print("\n✓ Plot saved: outputs/price_distribution.png")
plt.close()

# ==========================================
# 4. CORRELATION ANALYSIS
# ==========================================
print("\n" + "="*60)
print("--- 4. CORRELATION ANALYSIS ---")

numerical_cols = ['LotArea', 'OverallQual', 'YearBuilt', 'GrLivArea', 
                  'GarageCars', 'FullBath', 'Bedrooms', 'SalePrice']
corr_matrix = train_df[numerical_cols].corr()

print("\nTop Correlations with SalePrice:")
correlations = train_df[numerical_cols].corrwith(train_df['SalePrice']).sort_values(ascending=False)
print(correlations)

# Plot correlation matrix
plt.figure(figsize=(12, 10))
sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', center=0, 
            square=True, linewidths=1, cbar_kws={"shrink": 0.8})
plt.title('Correlation Matrix', fontsize=16, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig('outputs/correlation_matrix.png', dpi=300, bbox_inches='tight')
print("\n✓ Plot saved: outputs/correlation_matrix.png")
plt.close()

# ==========================================
# 5. FEATURE RELATIONSHIPS
# ==========================================
print("\n" + "="*60)
print("--- 5. FEATURE RELATIONSHIPS ---")

top_features = ['OverallQual', 'GrLivArea', 'GarageCars', 'YearBuilt']

fig, axes = plt.subplots(2, 2, figsize=(16, 12))
axes = axes.ravel()

for idx, feature in enumerate(top_features):
    axes[idx].scatter(train_df[feature], train_df['SalePrice'], alpha=0.3, s=10)
    axes[idx].set_xlabel(feature, fontsize=12)
    axes[idx].set_ylabel('SalePrice', fontsize=12)
    axes[idx].set_title(f'{feature} vs SalePrice', fontsize=14, fontweight='bold')
    
    # Add trend line
    z = np.polyfit(train_df[feature], train_df['SalePrice'], 1)
    p = np.poly1d(z)
    axes[idx].plot(train_df[feature], p(train_df[feature]), "r--", alpha=0.8, linewidth=2)
    
    # Add correlation
    corr = train_df[feature].corr(train_df['SalePrice'])
    axes[idx].text(0.05, 0.95, f'Corr: {corr:.3f}', 
                   transform=axes[idx].transAxes, 
                   bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

plt.tight_layout()
plt.savefig('outputs/feature_relationships.png', dpi=300, bbox_inches='tight')
print("\n✓ Plot saved: outputs/feature_relationships.png")
plt.close()

# ==========================================
# 6. CATEGORICAL FEATURES
# ==========================================
print("\n" + "="*60)
print("--- 6. CATEGORICAL FEATURES ---")

# Neighborhood
print("\nNeighborhood Statistics:")
neighborhood_stats = train_df.groupby('Neighborhood')['SalePrice'].agg(['mean', 'median', 'count']).sort_values('mean', ascending=False)
print(neighborhood_stats)

fig, axes = plt.subplots(1, 2, figsize=(16, 5))
axes[0].bar(neighborhood_stats.index, neighborhood_stats['mean'], color='steelblue')
axes[0].set_title('Average SalePrice by Neighborhood', fontsize=14, fontweight='bold')
axes[0].set_xlabel('Neighborhood')
axes[0].set_ylabel('Average Price')
axes[0].tick_params(axis='x', rotation=45)

axes[1].bar(neighborhood_stats.index, neighborhood_stats['count'], color='coral')
axes[1].set_title('House Count by Neighborhood', fontsize=14, fontweight='bold')
axes[1].set_xlabel('Neighborhood')
axes[1].set_ylabel('Count')
axes[1].tick_params(axis='x', rotation=45)

plt.tight_layout()
plt.savefig('outputs/neighborhood_analysis.png', dpi=300, bbox_inches='tight')
print("\n✓ Plot saved: outputs/neighborhood_analysis.png")
plt.close()

# Building Type
print("\nBuilding Type Statistics:")
building_stats = train_df.groupby('BuildingType')['SalePrice'].agg(['mean', 'median', 'count']).sort_values('mean', ascending=False)
print(building_stats)

# Roof Style
print("\nRoof Style Statistics:")
roof_stats = train_df.groupby('RoofStyle')['SalePrice'].agg(['mean', 'median', 'count']).sort_values('mean', ascending=False)
print(roof_stats)

# ==========================================
# 7. OUTLIER DETECTION
# ==========================================
print("\n" + "="*60)
print("--- 7. OUTLIER DETECTION ---")

features_to_check = ['LotArea', 'GrLivArea', 'SalePrice']

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

for idx, feature in enumerate(features_to_check):
    axes[idx].boxplot(train_df[feature])
    axes[idx].set_title(f'{feature} - Outlier Detection', fontsize=12, fontweight='bold')
    axes[idx].set_ylabel(feature)
    
    # Calculate outliers
    Q1 = train_df[feature].quantile(0.25)
    Q3 = train_df[feature].quantile(0.75)
    IQR = Q3 - Q1
    outliers = train_df[(train_df[feature] < Q1 - 1.5*IQR) | (train_df[feature] > Q3 + 1.5*IQR)]
    
    print(f"\n{feature}:")
    print(f"  - Outliers: {len(outliers)} ({len(outliers)/len(train_df)*100:.2f}%)")

plt.tight_layout()
plt.savefig('outputs/outlier_detection.png', dpi=300, bbox_inches='tight')
print("\n✓ Plot saved: outputs/outlier_detection.png")
plt.close()

# ==========================================
# 8. FEATURE DISTRIBUTIONS
# ==========================================
print("\n" + "="*60)
print("--- 8. FEATURE DISTRIBUTIONS ---")

num_features = ['LotArea', 'OverallQual', 'YearBuilt', 'GrLivArea', 
                'GarageCars', 'FullBath', 'Bedrooms']

fig, axes = plt.subplots(3, 3, figsize=(18, 15))
axes = axes.ravel()

for idx, feature in enumerate(num_features):
    axes[idx].hist(train_df[feature], bins=30, color='steelblue', 
                   edgecolor='black', alpha=0.7)
    axes[idx].set_title(f'{feature} Distribution', fontsize=12, fontweight='bold')
    axes[idx].set_xlabel(feature)
    axes[idx].set_ylabel('Frequency')
    axes[idx].axvline(train_df[feature].mean(), color='red', linestyle='--', 
                      label=f'Mean: {train_df[feature].mean():.1f}')
    axes[idx].legend()

# Hide unused subplots
for idx in range(len(num_features), len(axes)):
    axes[idx].axis('off')

plt.tight_layout()
plt.savefig('outputs/feature_distributions.png', dpi=300, bbox_inches='tight')
print("\n✓ Plot saved: outputs/feature_distributions.png")
plt.close()

# ==========================================
# 9. KEY INSIGHTS
# ==========================================
print("\n" + "="*60)
print("KEY INSIGHTS FROM EDA")
print("="*60)

print("\n1. DATASET OVERVIEW:")
print(f"   - Total training samples: {len(train_df):,}")
print(f"   - Total test samples: {len(test_df):,}")
print(f"   - Number of features: {len(train_df.columns)-1}")

print("\n2. TARGET VARIABLE (SalePrice):")
print(f"   - Average: ${train_df['SalePrice'].mean():,.2f}")
print(f"   - Range: ${train_df['SalePrice'].min():,.2f} - ${train_df['SalePrice'].max():,.2f}")
print(f"   - Standard Deviation: ${train_df['SalePrice'].std():,.2f}")

print("\n3. TOP CORRELATIONS WITH SALEPRICE:")
top_corr = train_df[numerical_cols].corrwith(train_df['SalePrice']).sort_values(ascending=False)[1:4]
for feature, corr in top_corr.items():
    print(f"   - {feature}: {corr:.3f}")

print("\n4. DATA QUALITY:")
print(f"   - Missing values: {train_df.isnull().sum().sum()}")
print(f"   - Duplicate rows: {train_df.duplicated().sum()}")

print("\n5. RECOMMENDATIONS:")
print("   - Focus on OverallQual, GrLivArea, and GarageCars (high correlation)")
print("   - Handle outliers in LotArea and GrLivArea")
print("   - Create interaction features between key variables")
print("   - Consider ensemble models for better performance")

print("\n" + "="*60)
print("EDA COMPLETED!")
print("All plots saved in 'outputs/' folder")
print("="*60)

print("\n✓ Check the following plots in 'outputs/' folder:")
print("  - price_distribution.png")
print("  - correlation_matrix.png")
print("  - feature_relationships.png")
print("  - neighborhood_analysis.png")
print("  - outlier_detection.png")
print("  - feature_distributions.png")
