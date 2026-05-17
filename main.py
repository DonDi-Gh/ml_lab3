import pandas as pd
import matplotlib

matplotlib.use('Agg') 
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier, plot_tree
from sklearn.metrics import mean_squared_error, roc_curve, auc, r2_score


df = pd.read_csv('train_processed.csv')


df = df.select_dtypes(include=['number', 'bool'])

# ЗАПОЛНЕНИЕ ПРОПУСКОВ 
if df.isnull().values.any():
    print("В данных найдены пропуски! Заполняю их медианой...")
    df = df.fillna(df.median())

# РЕГРЕССИЯ
print("\n--- Задача регрессии (цель: Age) ---")

X_reg = df.drop(['Age', 'Transported'], axis=1, errors='ignore')
y_reg = df['Age']

X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(
    X_reg, y_reg, test_size=0.2, random_state=42
)

reg_model = DecisionTreeRegressor(max_depth=5, random_state=42)
reg_model.fit(X_train_reg, y_train_reg)

y_pred_reg = reg_model.predict(X_test_reg)  
print(f"MSE: {mean_squared_error(y_test_reg, y_pred_reg):.2f}")
print(f"R2 Score: {r2_score(y_test_reg, y_pred_reg):.2f}")

# Визуализация дерева регрессии
plt.figure(figsize=(20, 10))
plot_tree(reg_model, max_depth=2, feature_names=list(X_reg.columns), filled=True, fontsize=12)
plt.title("Дерево регрессии (Age)")
plt.savefig('regression_tree.png')
print("График дерева регрессии сохранен как 'regression_tree.png'")


# КЛАССИФИКАЦИЯ
print("\n--- Задача классификации (цель: Transported) ---")

# Конвертируем Transported в числа
if df['Transported'].dtype == 'bool' or df['Transported'].dtype == 'object':
    df['Transported'] = df['Transported'].astype(int)

X_cls = df.drop('Transported', axis=1, errors='ignore')
y_cls = df['Transported']

X_train_cls, X_test_cls, y_train_cls, y_test_cls = train_test_split(
    X_cls, y_cls, test_size=0.3, random_state=42
)

cls_model = DecisionTreeClassifier(max_depth=6, random_state=42)
cls_model.fit(X_train_cls, y_train_cls)

y_proba = cls_model.predict_proba(X_test_cls)[:, 1]
fpr, tpr, thresholds = roc_curve(y_test_cls, y_proba)
roc_auc = auc(fpr, tpr)
print(f"ROC-AUC: {roc_auc:.2f}")

# ВИЗУАЛИЗАЦИЯ ДЕРЕВА КЛАССИФИКАЦИИ
plt.figure(figsize=(25, 12))
plot_tree(cls_model, max_depth=3, feature_names=list(X_cls.columns), 
          filled=True, fontsize=10, class_names=['Not Transported', 'Transported'])
plt.title("Дерево классификации (Transported)", fontsize=16)
plt.savefig('classification_tree.png', dpi=300, bbox_inches='tight')
print("График дерева классификации сохранен как 'classification_tree.png'")

# Построение ROC-кривой
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC-кривая для классификации')
plt.legend(loc="lower right")
plt.grid(alpha=0.3)
plt.savefig('roc_curve.png')
print("График ROC-кривой сохранен как 'roc_curve.png'")