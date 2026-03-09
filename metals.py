# ============================================================
# SCI/Q1 LEVEL WEAR PREDICTION FRAMEWORK
# Hybrid Taguchi + RSM + Machine Learning
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap
import itertools
import os
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats

from sklearn.model_selection import KFold, cross_val_score, learning_curve
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from xgboost import XGBRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

# ============================================================
# 1. CREATE RESULTS FOLDER
# ============================================================

os.makedirs("results", exist_ok=True)

# ============================================================
# 2. DATASET
# ============================================================
import pandas as pd

data = {
    "Coating": [
        "AlTiN","AlTiN","CrN","AlTiN","AlTiN","TiC","CrN","TiC","CrN","TiC",
        "AlTiN","CrN","TiC","AlTiN","CrN","AlTiN","CrN","TiC","AlTiN","CrN",
        "AlTiN","CrN","AlTiN","CrN","TiC","AlTiN","CrN","TiC"
    ],
    "Temperature": [
        45,45,40,40,45,45,45,50,40,50,
        45,50,45,45,50,40,50,40,45,45,
        45,50,40,50,40,45,45,40
    ],
    "Load": [
        10,10,5,15,10,10,10,5,15,15,
        15,15,5,10,5,10,10,5,10,10,
        10,5,10,10,5,10,10,5
    ],
    "Thickness": [
        3,3,4,2,4,3,3,4,4,4,
        3,2,3,2,2,3,3,2,3,3,
        2,2,3,3,2,3,3,2
    ],
    "WearRate": [
        0.0119,0.0125,0.0489,0.0135,0.0132,0.0289,0.0204,0.0674,0.0179,
        0.0252,0.0131,0.0193,0.0537,0.0147,0.0578,0.0162,0.0258,0.062,
        0.0119,0.0212,0.0289,0.0524,0.0127,0.0258,0.0663,0.0137,0.0424,0.0404
    ]
}

df = pd.DataFrame(data)

# ============================================================
# 3. TAGUCHI S/N RATIO (Smaller-the-Better)
# ============================================================

df["SN_Ratio"] = -10 * np.log10(df["WearRate"]**2)
df.to_csv("results/taguchi_sn_ratio.csv", index=False)

# ============================================================
# 4. ONE HOT ENCODING
# ============================================================

df_ml = pd.get_dummies(df, columns=["Coating"], drop_first=True)

X = df_ml.drop(["WearRate", "SN_Ratio"], axis=1)
y = df_ml["WearRate"]

# ============================================================
# 5. RESPONSE SURFACE METHODOLOGY (RSM)
# ============================================================

# --- Ensure numeric dtypes (one-hot may produce bool columns) ---
df_ml = df_ml.astype(float)

# --- Code continuous variables to [-1, 0, +1] ---
df_rsm = df_ml.copy()
df_rsm["T_c"]  = (df_rsm["Temperature"] - 45) / 5   # centre=45, step=5
df_rsm["L_c"]  = (df_rsm["Load"]        - 10) / 5   # centre=10, step=5
df_rsm["Th_c"] = (df_rsm["Thickness"]   -  3) / 1   # centre=3,  step=1

# Quadratic and interaction terms
df_rsm["T2"]   = df_rsm["T_c"]  ** 2
df_rsm["L2"]   = df_rsm["L_c"]  ** 2
df_rsm["Th2"]  = df_rsm["Th_c"] ** 2
df_rsm["TL"]   = df_rsm["T_c"]  * df_rsm["L_c"]
df_rsm["TTh"]  = df_rsm["T_c"]  * df_rsm["Th_c"]
df_rsm["LTh"]  = df_rsm["L_c"]  * df_rsm["Th_c"]

# Coating indicator columns (already present as Coating_CrN, Coating_TiC)
rsm_features = [
    "T_c", "L_c", "Th_c",
    "Coating_CrN", "Coating_TiC",
    "T2", "L2", "Th2",
    "TL", "TTh", "LTh"
]

X_rsm = sm.add_constant(df_rsm[rsm_features])
y_rsm = df_rsm["WearRate"]

rsm_model = sm.OLS(y_rsm, X_rsm).fit()
print("\n===== RSM MODEL SUMMARY =====")
print(rsm_model.summary())

# --- Save ANOVA / coefficient tables ---
rsm_coef = rsm_model.summary2().tables[1].reset_index()
rsm_coef.columns = ["Term", "Coef", "Std_Err", "t", "P>|t|", "CI_Low_0.025", "CI_High_0.975"]
rsm_coef.to_csv("results/rsm_coefficients.csv", index=False)

# ANOVA-style table (Type II SS via anova_lm)
# build a formula string for smf
formula = ("WearRate ~ T_c + L_c + Th_c + Coating_CrN + Coating_TiC "
           "+ I(T_c**2) + I(L_c**2) + I(Th_c**2) "
           "+ T_c:L_c + T_c:Th_c + L_c:Th_c")
smf_model = smf.ols(formula, data=df_rsm).fit()
anova_table = sm.stats.anova_lm(smf_model, typ=2)
anova_table = anova_table.reset_index()
anova_table.columns = ["Source", "SS", "df", "F", "PR(>F)"]
anova_table.to_csv("results/rsm_anova.csv", index=False)

print("\n===== RSM ANOVA TABLE =====")
print(anova_table.to_string(index=False))
print(f"\nRSM Model  R² = {rsm_model.rsquared:.4f}")
print(f"RSM Model Adj-R² = {rsm_model.rsquared_adj:.4f}")
print(f"RSM Model RMSE   = {np.sqrt(rsm_model.mse_resid):.6f}")

# --- 3-D Response Surface Plot (Load vs Temperature at optimal Thickness=3µm, AlTiN) ---
t_range  = np.linspace(-1, 1, 40)
l_range  = np.linspace(-1, 1, 40)
TT, LL   = np.meshgrid(t_range, l_range)
Th_fix   = 0   # coded thickness = 0 → 3 µm
C_CrN    = 0
C_TiC    = 0

pred_grid = pd.DataFrame({
    "const":       1,
    "T_c":         TT.ravel(),
    "L_c":         LL.ravel(),
    "Th_c":        Th_fix,
    "Coating_CrN": C_CrN,
    "Coating_TiC": C_TiC,
    "T2":          TT.ravel() ** 2,
    "L2":          LL.ravel() ** 2,
    "Th2":         Th_fix ** 2,
    "TL":          TT.ravel() * LL.ravel(),
    "TTh":         TT.ravel() * Th_fix,
    "LTh":         LL.ravel() * Th_fix,
})
Z = rsm_model.predict(pred_grid[X_rsm.columns]).values.reshape(TT.shape)

fig = plt.figure(figsize=(8, 6))
ax = fig.add_subplot(111, projection="3d")
surf = ax.plot_surface(TT * 5 + 45, LL * 5 + 10, Z, cmap="viridis", alpha=0.85)
ax.set_xlabel("Temperature (°C)")
ax.set_ylabel("Load (N)")
ax.set_zlabel("Wear Rate (mm³·N⁻¹·m⁻¹)")
ax.set_title("RSM Response Surface\n(AlTiN, Thickness = 3 µm)")
fig.colorbar(surf, ax=ax, shrink=0.5)
plt.tight_layout()
plt.savefig("results/rsm_surface_3d.png", dpi=150)
plt.close()

# --- Contour Plot ---
fig2, ax2 = plt.subplots(figsize=(7, 5))
cp = ax2.contourf(TT * 5 + 45, LL * 5 + 10, Z, levels=15, cmap="RdYlGn_r")
fig2.colorbar(cp, ax=ax2, label="Predicted Wear Rate (mm³·N⁻¹·m⁻¹)")
ax2.set_xlabel("Temperature (°C)")
ax2.set_ylabel("Load (N)")
ax2.set_title("RSM Contour Plot (AlTiN, Thickness = 3 µm)")
plt.tight_layout()
plt.savefig("results/rsm_contour.png", dpi=150)
plt.close()

# --- RSM Predicted vs Actual ---
rsm_fitted = rsm_model.fittedvalues
fig3, ax3 = plt.subplots(figsize=(6, 5))
ax3.scatter(y_rsm, rsm_fitted, color="steelblue", edgecolors="k", s=60)
ax3.plot([y_rsm.min(), y_rsm.max()],
         [y_rsm.min(), y_rsm.max()], "r--", lw=1.5)
ax3.set_xlabel("Actual Wear Rate (mm³·N⁻¹·m⁻¹)")
ax3.set_ylabel("RSM Predicted Wear Rate (mm³·N⁻¹·m⁻¹)")
ax3.set_title(f"RSM Predicted vs Actual  (R² = {rsm_model.rsquared:.4f})")
plt.tight_layout()
plt.savefig("results/rsm_predicted_vs_actual.png", dpi=150)
plt.close()

print("RSM plots saved.")

# ============================================================
# 6. K-FOLD CROSS VALIDATION
# ============================================================

kf = KFold(n_splits=5, shuffle=True, random_state=42)

models = {
    "Random Forest": RandomForestRegressor(n_estimators=200, random_state=42),
    "SVR": Pipeline([('scaler', StandardScaler()), ('svr', SVR(kernel='rbf', C=100, epsilon=0.001))]),
    "XGBoost": XGBRegressor(n_estimators=200, random_state=42)
}

results = []

print("\n===== MODEL PERFORMANCE (5-FOLD CV) =====")

for name, model in models.items():
    r2_cv = cross_val_score(model, X, y, cv=kf, scoring='r2')
    rmse = np.sqrt(-cross_val_score(model, X, y, cv=kf,
                                    scoring='neg_mean_squared_error'))
    mae = -cross_val_score(model, X, y, cv=kf,
                           scoring='neg_mean_absolute_error')

    # Train on full data and compute r2_score
    model.fit(X, y)
    y_full_pred = model.predict(X)
    r2_full = r2_score(y, y_full_pred)

    print(f"\n{name}")
    print(f"CV R2 (per fold): {r2_cv}")
    print(f"Mean CV R2: {r2_cv.mean():.4f}")
    print(f"Full-data R2: {r2_full:.4f}")
    print(f"Mean RMSE: {rmse.mean():.6f}")
    print(f"Mean MAE: {mae.mean():.6f}")

    results.append([name, r2_cv.mean(), r2_full, rmse.mean(), mae.mean()])

results_df = pd.DataFrame(results,
                          columns=["Model", "Mean_CV_R2", "Full_R2", "Mean_RMSE", "Mean_MAE"])

results_df.to_csv("results/model_comparison.csv", index=False)

# ============================================================
# 7. FINAL RANDOM FOREST TRAINING
# ============================================================

rf = RandomForestRegressor(n_estimators=200, random_state=42)
rf.fit(X, y)

y_pred = rf.predict(X)
residuals = y - y_pred

# ============================================================
# 8. RESIDUAL ANALYSIS
# ============================================================

plt.figure()
plt.scatter(y_pred, residuals)
plt.axhline(0)
plt.xlabel("Predicted Wear Rate")
plt.ylabel("Residuals")
plt.title("Residual Analysis")
plt.savefig("results/residual_plot.png")
plt.close()

# ============================================================
# 9. FEATURE IMPORTANCE
# ============================================================

plt.figure()
plt.barh(X.columns, rf.feature_importances_)
plt.xlabel("Feature Importance")
plt.title("Random Forest Feature Importance")
plt.savefig("results/feature_importance.png")
plt.close()

# ============================================================
# 10. SHAP ANALYSIS
# ============================================================

explainer = shap.TreeExplainer(rf)
shap_values = explainer.shap_values(X)

shap.summary_plot(shap_values, X, show=False)
plt.savefig("results/shap_summary.png")
plt.close()

# ============================================================
# 11. LEARNING CURVE
# ============================================================

train_sizes, train_scores, test_scores = learning_curve(
    rf, X, y, cv=5, scoring='r2',
    train_sizes=np.linspace(0.3, 1.0, 5)
)

plt.figure()
plt.plot(train_sizes, np.mean(train_scores, axis=1), label="Training Score")
plt.plot(train_sizes, np.mean(test_scores, axis=1), label="Validation Score")
plt.xlabel("Training Size")
plt.ylabel("R2 Score")
plt.legend()
plt.title("Learning Curve")
plt.savefig("results/learning_curve.png")
plt.close()

# ============================================================
# 12. ML OPTIMIZATION
# ============================================================

temps = [40, 45, 50]
loads = [5, 10, 15]
thickness = [2, 3, 4]

best_wear = 1
best_params = None

for t, l, th in itertools.product(temps, loads, thickness):
    for coating in ["AlTiN", "CrN", "TiC"]:

        row = {
            "Temperature": t,
            "Load": l,
            "Thickness": th,
            "Coating_CrN": 1 if coating == "CrN" else 0,
            "Coating_TiC": 1 if coating == "TiC" else 0
        }

        row_df = pd.DataFrame([row])
        prediction = rf.predict(row_df)[0]

        if prediction < best_wear:
            best_wear = prediction
            best_params = (coating, t, l, th)

print("\n===== ML OPTIMIZATION RESULT =====")
print("Minimum Predicted Wear:", best_wear)
print("Optimal Parameters:", best_params)

with open("results/optimization_result.txt", "w") as f:
    f.write(f"Minimum Predicted Wear: {best_wear}\n")
    f.write(f"Optimal Parameters: {best_params}\n")

print("\nAll results saved in 'results' folder.")
