import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load
df = pd.read_csv('housing.csv')

# ── 1. Basic info ──────────────────────────────────────────────────────────────
print("Shape:", df.shape)
print("\nFirst 5 rows:")
print(df.head())
print("\nStatistics:")
print(df.describe().round(2))

# ── 2. Price distribution ──────────────────────────────────────────────────────
plt.figure(figsize=(8, 4))
plt.hist(df['price'], bins=50, color='#7F77DD', edgecolor='white')
plt.title('House Price Distribution', fontsize=13, fontweight='bold')
plt.xlabel('Price ($)')
plt.ylabel('Count')
plt.tight_layout()
plt.savefig('price_distribution.png', dpi=150)
plt.show()

# ── 3. Correlation heatmap ─────────────────────────────────────────────────────
plt.figure(figsize=(9, 6))
sns.heatmap(df.corr().round(2), annot=True, cmap='coolwarm',
            fmt='.2f', linewidths=0.5)
plt.title('Feature Correlation Heatmap', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('correlation_heatmap.png', dpi=150)
plt.show()

# ── 4. Top correlations with price ────────────────────────────────────────────
print("\nCorrelation with price:")
print(df.corr()['price'].sort_values(ascending=False).round(3).to_string())