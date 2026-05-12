import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib.pyplot as plt

# ── 1. Load data ───────────────────────────────────────────────────────────────
df = pd.read_csv('housing.csv')
X  = df.drop('price', axis=1)
y  = df['price']

# ── 2. Split & scale ───────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)
scaler    = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

# ── 3. Train 3 models & compare ───────────────────────────────────────────────
models = [
    ('Linear Regression', LinearRegression()),
    ('Ridge Regression',  Ridge(alpha=1.0)),
    ('Random Forest',     RandomForestRegressor(n_estimators=100, random_state=42))]
best_model, best_name, best_r2 = None, '', -999

for name, model in models:
    model.fit(X_train_s, y_train)
    y_pred = model.predict(X_test_s)
    rmse   = np.sqrt(mean_squared_error(y_test, y_pred))
    mae    = mean_absolute_error(y_test, y_pred)
    r2     = r2_score(y_test, y_pred)
    print(f"{name}:")
    print(f"  RMSE : ${rmse:,.0f}")
    print(f"  MAE  : ${mae:,.0f}")
    print(f"  R²   : {r2:.3f}\n")
    if r2 > best_r2:
        best_model, best_name, best_r2 = model, name, r2

print(f"Best model: {best_name} (R²={best_r2:.3f})")

# ── 4. Actual vs predicted plot ────────────────────────────────────────────────
y_pred_best = best_model.predict(X_test_s)

plt.figure(figsize=(7, 5))
plt.scatter(y_test, y_pred_best, alpha=0.3, color='#7F77DD', s=10)
plt.plot([y_test.min(), y_test.max()],
         [y_test.min(), y_test.max()],
         color='#D85A30', linewidth=2, label='Perfect prediction')
plt.title(f'Actual vs Predicted — {best_name}', fontsize=13, fontweight='bold')
plt.xlabel('Actual Price ($)')
plt.ylabel('Predicted Price ($)')
plt.legend()
plt.tight_layout()
plt.savefig('actual_vs_predicted.png', dpi=150)
plt.show()

# ── 5. Feature importance (Random Forest) ─────────────────────────────────────
rf = RandomForestRegressor(n_estimators=100, random_state=42)
rf.fit(X_train_s, y_train)
importances = pd.Series(rf.feature_importances_, index=X.columns).sort_values()

importances.plot(kind='barh', color='#1D9E75', figsize=(8, 4))
plt.title('Feature Importance', fontsize=13, fontweight='bold')
plt.xlabel('Importance')
plt.tight_layout()
plt.savefig('feature_importance.png', dpi=150)
plt.show()
print("\nAll plots saved.")

# ── 6. Predict a new house ────────────────────────────────────────────────────
# MedInc, HouseAge, AveRooms, AveBedrms, Population, AveOccup, Latitude, Longitude
new_house = pd.DataFrame(
    [[5.5, 20.0, 6.0, 1.2, 800.0, 3.0, 37.5, -122.0]],
    columns=X.columns)
new_scaled    = scaler.transform(new_house)
predicted     = best_model.predict(new_scaled)[0]
print(f"\nNew house prediction: ${predicted:,.0f}")