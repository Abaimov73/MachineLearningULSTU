import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_squared_error, r2_score
import time

# Загрузка данных
data = pd.read_csv('data.txt', sep=r'\s+', header=None)

# Названия признаков
feature_names = [
    'Lever position', 'Ship speed', 'GT shaft torque', 'GT rate of revolutions',
    'GG rate of revolutions', 'Starboard Propeller Torque', 'Port Propeller Torque',
    'HP Turbine exit temperature', 'GT Compressor inlet air temperature',
    'GT Compressor outlet air temperature', 'HP Turbine exit pressure',
    'GT Compressor inlet air pressure', 'GT Compressor outlet air pressure',
    'GT exhaust gas pressure', 'Turbine Injection Control', 'Fuel flow',
    'GT Compressor decay state coefficient', 'GT Turbine decay state coefficient'
]
data.columns = feature_names

print(f"Размер выборки: {data.shape}")
print(data.head())

# Разделение выборки
def custom_train_test_split(X, y, test_size=0.2, random_state=42):
    np.random.seed(random_state)
    n_samples = X.shape[0]
    indices = np.random.permutation(n_samples)
    test_count = int(n_samples * test_size)
    test_indices = indices[:test_count]
    train_indices = indices[test_count:]
    return X[train_indices], X[test_indices], y[train_indices], y[test_indices]
# Ship speed - y, удалены 4 признака остальные 12 признаков - x
target_col = 'Ship speed'
drop_cols = [
    target_col,
    'Lever position',                 # рычаг
    'GT rate of revolutions',         # обороты
    'GT shaft torque',                # момент × обороты = мощность
    'Turbine Injection Control',      #
]
X = data.drop(columns=drop_cols).values
y = data[target_col].values
print(f"Осталось признаков: {X.shape[1]}")
X_train, X_test, y_train, y_test = custom_train_test_split(X, y, test_size=0.2, random_state=42)
print(f"Обучающая выборка: {X_train.shape}")
print(f"Тестовая выборка:  {X_test.shape}")

# Scikit-learn - обучение линейной регрессии
lin_reg = LinearRegression()
lin_reg.fit(X_train, y_train)

y_train_pred_lin = lin_reg.predict(X_train)
y_test_pred_lin = lin_reg.predict(X_test)

# Метрики
train_mse_lin = mean_squared_error(y_train, y_train_pred_lin)
test_mse_lin = mean_squared_error(y_test, y_test_pred_lin)
train_r2_lin = r2_score(y_train, y_train_pred_lin)
test_r2_lin = r2_score(y_test, y_test_pred_lin)

print("Линейная регрессия (OLS)")
print(f"Train MSE: {train_mse_lin:.4f}, R²: {train_r2_lin:.4f}")
print(f"Test  MSE: {test_mse_lin:.4f}, R²: {test_r2_lin:.4f}")

# Точность модели - проверка
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Train
axes[0].scatter(y_train, y_train_pred_lin, alpha=0.6, edgecolors='k')
axes[0].plot([y_train.min(), y_train.max()],
             [y_train.min(), y_train.max()], 'r--', lw=2)
axes[0].set_xlabel('Реальные значения')
axes[0].set_ylabel('Предсказания')
axes[0].set_title(f'Обучающая выборка\nR² = {train_r2_lin:.4f}')

# Test
axes[1].scatter(y_test, y_test_pred_lin, alpha=0.6, edgecolors='k', color='green')
axes[1].plot([y_test.min(), y_test.max()],
             [y_test.min(), y_test.max()], 'r--', lw=2)
axes[1].set_xlabel('Реальные значения')
axes[1].set_ylabel('Предсказания')
axes[1].set_title(f'Тестовая выборка\nR² = {test_r2_lin:.4f}')

plt.suptitle('Линейная регрессия: предсказания vs реальные значения')
plt.tight_layout()
plt.show()




# Полиномиальная функция
degrees = list(range(1, 6))
train_r2_poly, test_r2_poly = [], []
train_mse_poly, test_mse_poly = [], []

for d in degrees:
    t0 = time.time()
    model = make_pipeline(
        PolynomialFeatures(degree=d, include_bias=False),
        StandardScaler(),
        Ridge(alpha=1.0, solver='lsqr', max_iter=1000)
    )
    model.fit(X_train, y_train)

    y_tr = model.predict(X_train)
    y_te = model.predict(X_test)

    train_r2_poly.append(r2_score(y_train, y_tr))
    test_r2_poly.append(r2_score(y_test, y_te))
    train_mse_poly.append(mean_squared_error(y_train, y_tr))
    test_mse_poly.append(mean_squared_error(y_test, y_te))

    print(f"degree={d}: Train R²={train_r2_poly[-1]:.4f}, "
          f"Test R²={test_r2_poly[-1]:.4f}  ({time.time()-t0:.1f} с)")


fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].plot(degrees, train_r2_poly, 'o-', label='Train R²')
axes[0].plot(degrees, test_r2_poly, 's-', label='Test R²')
axes[0].set_xlabel('Степень полинома')
axes[0].set_ylabel('R²')
axes[0].set_title('Зависимость R² от степени полинома')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].plot(degrees, train_mse_poly, 'o-', label='Train MSE')
axes[1].plot(degrees, test_mse_poly, 's-', label='Test MSE')
axes[1].set_xlabel('Степень полинома')
axes[1].set_ylabel('MSE')
axes[1].set_title('Зависимость MSE от степени полинома')
axes[1].legend()
axes[1].grid(True, alpha=0.3)
axes[1].set_yscale('log')

plt.tight_layout()
plt.show()



# Регуляризация
poly_degree = 2
alphas = np.logspace(-3, 5, 30)

train_r2_ridge = []
test_r2_ridge = []
train_mse_ridge = []
test_mse_ridge = []

for alpha in alphas:
    model = make_pipeline(
        PolynomialFeatures(degree=poly_degree, include_bias=False),
        StandardScaler(),
        Ridge(alpha=alpha)
    )
    model.fit(X_train, y_train)
    y_tr_pred = model.predict(X_train)
    y_te_pred = model.predict(X_test)
    train_r2_ridge.append(r2_score(y_train, y_tr_pred))
    test_r2_ridge.append(r2_score(y_test, y_te_pred))
    train_mse_ridge.append(mean_squared_error(y_train, y_tr_pred))
    test_mse_ridge.append(mean_squared_error(y_test, y_te_pred))

# Находим лучший alpha по тестовой выборке
best_idx = np.argmax(test_r2_ridge)
best_alpha = alphas[best_idx]
print(f"\n=== Ridge (степень полинома = {poly_degree}) ===")
print(f"Лучший alpha: {best_alpha:.4e}")
print(f"Test R² при лучшем alpha: {test_r2_ridge[best_idx]:.4f}")
print(f"Test MSE при лучшем alpha: {test_mse_ridge[best_idx]:.4f}")

# График зависимости точности от коэффициента регуляризации
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].semilogx(alphas, train_r2_ridge, 'o-', label='Train R²')
axes[0].semilogx(alphas, test_r2_ridge, 's-', label='Test R²')
axes[0].axvline(best_alpha, color='red', linestyle='--',
                label=f'Лучший α = {best_alpha:.2e}')
axes[0].set_xlabel('α (коэффициент регуляризации)')
axes[0].set_ylabel('R²')
axes[0].set_title(f'Ridge: R² vs α (полином степени {poly_degree})')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].loglog(alphas, train_mse_ridge, 'o-', label='Train MSE')
axes[1].loglog(alphas, test_mse_ridge, 's-', label='Test MSE')
axes[1].axvline(best_alpha, color='red', linestyle='--',
                label=f'Лучший α = {best_alpha:.2e}')
axes[1].set_xlabel('α (коэффициент регуляризации)')
axes[1].set_ylabel('MSE')
axes[1].set_title(f'Ridge: MSE vs α (полином степени {poly_degree})')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()



results = pd.DataFrame({
    'Модель': ['OLS (линейная)', f'Полином deg=2', f'Ridge α={best_alpha:.2e}'],
    'Train R²': [train_r2_lin, train_r2_poly[1], train_r2_ridge[best_idx]],
    'Test R²':  [test_r2_lin,  test_r2_poly[1],  test_r2_ridge[best_idx]],
    'Train MSE':[train_mse_lin, train_mse_poly[1], train_mse_ridge[best_idx]],
    'Test MSE': [test_mse_lin,  test_mse_poly[1],  test_mse_ridge[best_idx]]
})
print(results.to_string(index=False))