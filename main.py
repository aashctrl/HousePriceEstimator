import pandas as pd
from sklearn.datasets import fetch_california_housing
import numpy as np

# Load dataset
housing = fetch_california_housing()
df = pd.DataFrame(housing.data, columns=housing.feature_names)
df['price'] = housing.target * 100000  # convert to actual dollar values

# Save
df.to_csv('housing.csv', index=False)
print(f"Shape: {df.shape}")
print(f"\nColumns: {list(df.columns)}")
print(f"\nFirst 5 rows:\n{df.head()}")
print(f"\nMissing values: {df.isnull().sum().sum()}")
print(f"\nPrice range: ${df['price'].min():,.0f} – ${df['price'].max():,.0f}")
print(f"Average price: ${df['price'].mean():,.0f}")