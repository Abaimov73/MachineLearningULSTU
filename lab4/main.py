import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import Perceptron
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# Загрузка данных
columns = ['Sex','Length','Diameter','Height','Whole_weight',
           'Shucked_weight','Viscera_weight','Shell_weight','Rings']
df = pd.read_csv('abalone.data', header=None, names=columns)

print("Размер выборки:", df.shape)
print(df.head())

# Целевая переменная: класс возраста по Rings
def age_class(r):
    if r <= 8: return 0   # молодой
    elif r <= 11: return 1 # средний
    else: return 2         # взрослый

df['AgeClass'] = df['Rings'].apply(age_class)

# Кодирование категориального признака Sex
le = LabelEncoder()
df['Sex'] = le.fit_transform(df['Sex'])  # F=0, I=1, M=2

X = df.drop(['Rings','AgeClass'], axis=1).values
y = df['AgeClass'].values

# Разделение на train/validation/test: 60/20/20
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.4, random_state=42, stratify=y)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)

print(f"Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")

# Масштабирование признаков
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_val_sc   = scaler.transform(X_val)
X_test_sc  = scaler.transform(X_test)

# Perceptron с параметрами по умолчанию
perc = Perceptron(random_state=42)
perc.fit(X_train_sc, y_train)

y_pred_val = perc.predict(X_val_sc)
y_pred_test = perc.predict(X_test_sc)

print("Perceptron — Validation accuracy:", accuracy_score(y_val, y_pred_val))
print("Perceptron — Test accuracy:      ", accuracy_score(y_test, y_pred_test))
print(classification_report(y_test, y_pred_test))


#mlp с параметрами по умолчанию
mlp = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=1000, random_state=42)
mlp.fit(X_train_sc, y_train)

y_pred_val_mlp = mlp.predict(X_val_sc)
y_pred_test_mlp = mlp.predict(X_test_sc)

print("MLP — Validation accuracy:", accuracy_score(y_val, y_pred_val_mlp))
print("MLP — Test accuracy:      ", accuracy_score(y_test, y_pred_test_mlp))
print(classification_report(y_test, y_pred_test_mlp))


#gridsearch perceptron
param_grid_perc = {
    'penalty': ['l1', 'l2'],
    'alpha': [0.001, 0.01, 0.1],      # регуляризация
    'eta0': [0.01, 0.1, 1.0],                  # learning rate
    'max_iter': [1000],
    'random_state': [42]
}

grid_perc = GridSearchCV(
    Perceptron(), param_grid_perc,
    cv=5, scoring='accuracy', n_jobs=-1, verbose=1
)
grid_perc.fit(X_train_sc, y_train)

print("Лучшие параметры Perceptron:", grid_perc.best_params_)
print("Лучшая CV-точность:", grid_perc.best_score_)

best_perc = grid_perc.best_estimator_
print("Test accuracy Perceptron:", accuracy_score(y_test, best_perc.predict(X_test_sc)))

#gridsearch mlp
param_grid_mlp = {
    'solver': ['adam', 'sgd', 'lbfgs'],          # функция оптимизации
    'alpha': [0.0001, 0.001, 0.01, 0.1],         # регуляризация
    'learning_rate_init': [0.001, 0.01, 0.1],    # learning rate
    'hidden_layer_sizes': [(64,), (64, 32)],     # архитектура
    'max_iter': [800],
    'random_state': [42]
}

grid_mlp = GridSearchCV(
    MLPClassifier(), param_grid_mlp,
    cv=5, scoring='accuracy', n_jobs=-1, verbose=1
)
grid_mlp.fit(X_train_sc, y_train)

print("Лучшие параметры MLP:", grid_mlp.best_params_)
print("Лучшая CV-точность MLP:", grid_mlp.best_score_)

best_mlp = grid_mlp.best_estimator_
print("Test accuracy MLP:", accuracy_score(y_test, best_mlp.predict(X_test_sc)))

# ВИЗУАЛИЗАЦИЯ MLP - параметры: функция оптимизации, коэффициент обучения learning rate, параметр регуляризации alpha
# Извлекаем результаты GridSearchCV для анализа
results = pd.DataFrame(grid_mlp.cv_results_)

# Фильтр по solver='adam' и hidden_layer_sizes=(64,32)
mask = (results['param_solver'] == 'adam') & \
       (results['param_hidden_layer_sizes'] == (64, 32))
sub = results[mask]

pivot = sub.pivot_table(
    index='param_learning_rate_init',
    columns='param_alpha',
    values='mean_test_score'
)
print("CV accuracy (adam, 64-32):\n", pivot)

plt.figure(figsize=(8,5))
plt.imshow(pivot.values, cmap='viridis', aspect='auto')
plt.xticks(range(len(pivot.columns)), pivot.columns)
plt.yticks(range(len(pivot.index)), pivot.index)
plt.xlabel('alpha (регуляризация)')
plt.ylabel('learning_rate_init')
plt.title('CV accuracy: MLP (adam, 64-32)')
plt.colorbar(label='accuracy')
for i in range(pivot.shape[0]):
    for j in range(pivot.shape[1]):
        plt.text(j, i, f"{pivot.values[i,j]:.3f}",
                 ha='center', va='center', color='white')
plt.tight_layout()
plt.savefig('mlp_lr_alpha_heatmap.png', dpi=120)
plt.show()


# Perceptron - влияние eta0 (коэффициент обучения), регуляризации и функции оптимизации (penalty)
res_perc = pd.DataFrame(grid_perc.cv_results_)

# фикс alpha = лучшему значению
best_alpha = grid_perc.best_params_['alpha']
sub = res_perc[res_perc['param_alpha'] == best_alpha]

pivot_fixed = sub.pivot_table(
    index='param_eta0',
    columns='param_penalty',
    values='mean_test_score'
)
print(f"\nCV accuracy Perceptron (фиксированный alpha={best_alpha}):\n", pivot_fixed)

# максимум по alpha для каждой пары (eta0, penalty)
pivot_max = res_perc.pivot_table(
    index='param_eta0',
    columns='param_penalty',
    values='mean_test_score',
    aggfunc='max'
)
print("\nCV accuracy Perceptron (max по alpha):\n", pivot_max)

plt.figure(figsize=(7, 4))
for pen in pivot_fixed.columns:
    plt.plot(pivot_fixed.index, pivot_fixed[pen],
             marker='o', label=f'penalty={pen}')
plt.xscale('log')
plt.xlabel('eta0 (learning rate)')
plt.ylabel('CV accuracy')
plt.title(f'Perceptron: влияние eta0 и penalty (alpha={best_alpha})')
plt.legend()
plt.grid(True, which='both', alpha=0.3)
plt.tight_layout()
plt.savefig('perceptron_eta0_penalty_fixed.png', dpi=120)
plt.show()

final = pd.DataFrame({
    'Модель': ['Perceptron (best)', 'MLP (best)'],
    'Лучшие параметры': [grid_perc.best_params_, grid_mlp.best_params_],
    'CV accuracy': [grid_perc.best_score_, grid_mlp.best_score_],
    'Test accuracy': [
        accuracy_score(y_test, best_perc.predict(X_test_sc)),
        accuracy_score(y_test, best_mlp.predict(X_test_sc))
    ]
})
print(final.to_string(index=False))