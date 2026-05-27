import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
from imblearn.over_sampling import SMOTE

from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold
import matplotlib.patches as mpatches

# Загрузка датасета
# Указываем путь к файлу
csv_path = os.path.join('..', 'data', 'spam.csv')

# Проверяем, существует ли файл
if not os.path.exists(csv_path):
    print(f"Ошибка: файл не найден")
    print("Убедитесь, что файл spam.csv находится в папке data/")
    exit(1)

# Загружаем CSV файл
df = pd.read_csv(csv_path, encoding='latin-1', header=None, names=['label', 'message', 'col2', 'col3', 'col4'])

# Удаляем лишние столбцы (они пустые)
df = df[['label', 'message']]

print(f"\nЗагружено {len(df)} сообщений")
print(f"\nПервые 5 строк данных:")
print(df.head())

# Проверяем баланс классов
print(f"\nРаспределение классов:")
print(df['label'].value_counts())
print(f"\nПроцент спама: {df['label'].value_counts()['spam'] / len(df) * 100:.2f}%")

# Преобразование текста в числовые признаки с помощью TF-IDF
# Создаем TF-IDF векторизатор
# TF-IDF преобразует текст в числа, учитывая важность слов
tfidf = TfidfVectorizer(
    max_features=5000,  # Ограничиваем количество признаков
    stop_words='english',  # Удаляем стоп-слова (и, а, но и т.д.)
    lowercase=True,  # Приводим все к нижнему регистру
    ngram_range=(1, 2)  # Учитываем одиночные слова и пары слов
)

# Преобразуем текст в матрицу чисел
X = tfidf.fit_transform(df['message']).toarray()

# Преобразуем метки в числа: ham = 0, spam = 1
y = (df['label'] == 'spam').astype(int)

print(f"После TF-IDF преобразования: {X.shape[0]} образцов, {X.shape[1]} признаков")
print(f"Пример первых 10 признаков (слова): {list(tfidf.get_feature_names_out()[:10])}")

# Масштабирование числовых признаков
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print(f"\nМатрица признаков после масштабирования (первые 5 строк, первые 10 колонок):")
print(pd.DataFrame(X_scaled[:5, :10]).round(2))

# Разделение данных:
# Тестовая выборка - 15% (для финальной проверки на данных, которые модель не видела)
X_temp, X_test, y_temp, y_test = train_test_split(
    X_scaled, y, test_size=0.15, random_state=42, stratify=y
)

# Обучающая выборка - 70%
# Валидационная выборка - 15% (для проверки во время настройки модели)
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.1765, random_state=42, stratify=y_temp
)

print(f"\nОбучающая выборка: {X_train.shape[0]} сообщений ({X_train.shape[0]/len(df)*100:.1f}%)")
print(f"Валидационная выборка: {X_val.shape[0]} сообщений ({X_val.shape[0]/len(df)*100:.1f}%)")
print(f"Тестовая выборка: {X_test.shape[0]} сообщений ({X_test.shape[0]/len(df)*100:.1f}%)")

# Применяем SMOTE для балансировки классов на обучающих данных
# Проверяем дисбаланс до SMOTE
print(f"\nДо SMOTE - обучающая выборка:")
print(f"  Класс 0 (ham): {sum(y_train == 0)} сообщений")
print(f"  Класс 1 (spam): {sum(y_train == 1)} сообщений")

# Применяем SMOTE (создает синтетические примеры для миноритарного класса)
smote = SMOTE(random_state=42)
X_train_balanced, y_train_balanced = smote.fit_resample(X_train, y_train)

print(f"\nПосле SMOTE - обучающая выборка:")
print(f"  Класс 0 (ham): {sum(y_train_balanced == 0)} сообщений")
print(f"  Класс 1 (spam): {sum(y_train_balanced == 1)} сообщений")

# обучение и сравнение двух моделей
print("\nСравнение моделей:")
print("1. Логистическая регрессия")
print("2. Дерево решений")

# Создаем две модели
log_model = LogisticRegression(
    C=1.0, # сила регуляризации
    max_iter=2000, # максимальное количество итераций
    random_state=42
)

tree_model = DecisionTreeClassifier(
    max_depth=30,
    random_state=42
)

# Используем 5-fold кросс-валидацию
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Проверяем Logistic Regression
log_cv_scores = cross_val_score(
    log_model,
    X_train_balanced,
    y_train_balanced,
    cv=cv,
    scoring='f1'
)

# Проверяем Decision Tree
tree_cv_scores = cross_val_score(
    tree_model,
    X_train_balanced,
    y_train_balanced,
    cv=cv,
    scoring='f1'
)

print("\nРезультаты кросс-валидации (F1-score):")

print(f"\nLogistic Regression:")
print(f"  Средний F1-score: {log_cv_scores.mean():.4f}")
print(f"  Стандартное отклонение: {log_cv_scores.std():.4f}")

print(f"\nDecision Tree:")
print(f"  Средний F1-score: {tree_cv_scores.mean():.4f}")
print(f"  Стандартное отклонение: {tree_cv_scores.std():.4f}")

#выбор лучшей модели
if log_cv_scores.mean() >= tree_cv_scores.mean():
    model = log_model
    best_model_name = "Logistic Regression"
else:
    model = tree_model
    best_model_name = "Decision Tree"

print(f"\nЛучшая модель по кросс-валидации: {best_model_name}")

# Обучаем лучшую модель
model.fit(X_train_balanced, y_train_balanced)

# Проверка на валидационной выборке
y_val_pred = model.predict(X_val)

# Считаем метрики
accuracy = accuracy_score(y_val, y_val_pred)
precision = precision_score(y_val, y_val_pred)
recall = recall_score(y_val, y_val_pred)
f1 = f1_score(y_val, y_val_pred)

print(f"\nТочность (Accuracy) на валидационных данных: {accuracy:.4f} ({accuracy*100:.2f}%)")
print(f"Точность (Precision): {precision:.4f} - из всех предсказанных спамов, сколько действительно спам")
print(f"Полнота (Recall): {recall:.4f} - из всех реальных спамов, сколько модель нашла")
print(f"F1 (F1-Score): {f1:.4f} - гармоническое среднее precision и recall (после валидации)")

print("\nДетальный отчет по классам:")
print(classification_report(y_val, y_val_pred, target_names=['ham (не спам)', 'spam']))

# Матрица ошибок
cm = confusion_matrix(y_val, y_val_pred)

plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['ham (не спам)', 'spam'],
            yticklabels=['ham (не спам)', 'spam'])
plt.title('Матрица ошибок на валидационных данных')
plt.ylabel('Истинный класс')
plt.xlabel('Предсказанный класс')
plt.show()

print("Интерпретация матрицы ошибок:")
print(f"- Правильно классифицировано ham: {cm[0,0]} сообщений")
print(f"- Правильно классифицировано spam: {cm[1,1]} сообщений")
print(f"- Ошибка: спам ошибочно принят за ham: {cm[1,0]} сообщений")
print(f"- Ошибка: ham ошибочно принят за спам: {cm[0,1]} сообщений")
print("\nЧаще всего модель путает спам с обычными сообщениями (27 ошибок)")

# Тестирование модели на тестовой выборке и сохранение модели
# Проверяем на тестовых данных, которые модель не видела
y_test_pred = model.predict(X_test)

test_accuracy = accuracy_score(y_test, y_test_pred)
test_precision = precision_score(y_test, y_test_pred)
test_recall = recall_score(y_test, y_test_pred)
test_f1 = f1_score(y_test, y_test_pred)

print(f"\nРезультаты на тестовых данных:")
print(f"  Точность (Accuracy): {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
print(f"  Точность (Precision): {test_precision:.4f}")
print(f"  Полнота (Recall): {test_recall:.4f}")
print(f"  F1: {test_f1:.4f}")

# Строим матрицу ошибок
cm_test = confusion_matrix(y_test, y_test_pred)

# Визуализация матрицы ошибок
plt.figure(figsize=(8, 6))
sns.heatmap(cm_test, annot=True, fmt='d', cmap='Blues',
            xticklabels=['ham (не спам)', 'spam'],
            yticklabels=['ham (не спам)', 'spam'])
plt.title('Матрица ошибок на тестовых данных', fontsize=14)
plt.ylabel('Истинный класс', fontsize=12)
plt.xlabel('Предсказанный класс', fontsize=12)
plt.show()

tn, fp, fn, tp = cm_test.ravel()
print(f"\nДетальный анализ ошибок:")
print(f"  True Negatives (TN): {tn} - верно определены как НЕ спам")
print(f"  False Positives (FP): {fp} - ошибочно определены как спам")
print(f"  False Negatives (FN): {fn} - пропущенные спам-сообщения")
print(f"  True Positives (TP): {tp} - верно определены как спам")

# Сохранение модели
with open('../models/spam_classifier.pkl', 'wb') as f:
    pickle.dump(model, f)
print("\nМодель сохранена в 'models/spam_classifier.pkl'")

# Сохраняем TF-IDF векторизатор
with open('../models/tfidf_vectorizer.pkl', 'wb') as f:
    pickle.dump(tfidf, f)
print("TF-IDF векторизатор сохранен в 'models/tfidf_vectorizer.pkl'")

# Сохраняем скейлер
with open('../models/scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)
print("Скейлер сохранен в 'models/scaler.pkl'")

# Финальный отчет
print("Итоговый отчет")
print(f"Лучшая модель: {best_model_name}")
print(f"Точность на тестовых данных: {test_accuracy*100:.2f}%")
print(f"F1 на тестовых данных: {test_f1:.4f}")
print(f"Чаще всего модель путает: спам и обычные сообщения, содержащие похожие слова")
print(f"\nИз матрицы ошибок видно, что модель:")
print(f"  - Не распознала {fn} спам-сообщений (пропущенные угрозы)")
print(f"  - Ложно определила {fp} обычных сообщений как спам (ложные тревоги)")