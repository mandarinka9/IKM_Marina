import sys
import os
import pickle
import pandas as pd
import numpy as np
import subprocess
import time

# Добавляем папку src в путь, чтобы импортировать модули проекта
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Тест 1: Проверяет, что модель загружается и работает на корректном примере
def test_model_prediction():
    print("\n--- Тест 1: Проверка загрузки и работы модели ---")
    
    try:
        # Загружаем модель и компоненты
        with open('../models/spam_classifier.pkl', 'rb') as f:
            model = pickle.load(f)
        with open('../models/tfidf_vectorizer.pkl', 'rb') as f:
            tfidf = pickle.load(f)
        with open('../models/scaler.pkl', 'rb') as f:
            scaler = pickle.load(f)
        
        # Создаём тестовое сообщение (спам)
        test_message = "Congratulations! You've won a free iPhone! Call now!"
        
        # Преобразуем сообщение так же, как при обучении
        message_tfidf = tfidf.transform([test_message]).toarray()
        message_scaled = scaler.transform(message_tfidf)
        
        # Делаем предсказание
        prediction = model.predict(message_scaled)[0]
        
        print(f"  Тестовое сообщение: {test_message[:50]}...")
        print(f"  Результат: {'СПАМ' if prediction == 1 else 'НЕ СПАМ'}")
        print("Тест 1 (загрузка и работа модели) ПРОЙДЕН")
        return True
        
    except FileNotFoundError as e:
        print(f"Тест 1 НЕ ПРОЙДЕН: Файл модели не найден - {e}")
        return False
    except Exception as e:
        print(f"Тест 1 НЕ ПРОЙДЕН: {e}")
        return False

# Тест 2: Проверяет, что функция предсказания возвращает ответ в правильном формате
def test_prediction_format():
    print("\n--- Тест 2: Проверка формата ответа ---")
    
    try:
        # Загружаем модель и компоненты
        with open('../models/spam_classifier.pkl', 'rb') as f:
            model = pickle.load(f)
        with open('../models/tfidf_vectorizer.pkl', 'rb') as f:
            tfidf = pickle.load(f)
        with open('../models/scaler.pkl', 'rb') as f:
            scaler = pickle.load(f)
        
        # Создаём тестовое сообщение (обычное)
        test_message = "Hey, are we still meeting for coffee tomorrow?"
        
        # Преобразуем сообщение
        message_tfidf = tfidf.transform([test_message]).toarray()
        message_scaled = scaler.transform(message_tfidf)
        
        # Делаем предсказание
        prediction = model.predict(message_scaled)[0]
        probabilities = model.predict_proba(message_scaled)[0]
        
        print(f"  Тестовое сообщение: {test_message}")
        print(f"  Предсказание: {prediction} (0=НЕ спам, 1=Спам)")
        print(f"  Вероятности: [ham: {probabilities[0]:.3f}, spam: {probabilities[1]:.3f}]")
        print("Тест 2 (формат ответа) ПРОЙДЕН")
        return True
        
    except Exception as e:
        print(f"Тест 2 НЕ ПРОЙДЕН: {e}")
        return False

# Тест 3: Проверяет, что веб-приложение может запуститься без ошибок
def test_app_import():
    print("\n--- Тест 3: Проверка запуска веб-приложения ---")
    
    try:
        # Путь к файлу app.py
        src_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src'))
        app_file = os.path.join(src_path, 'app.py')
        
        # Проверяем существование файла
        if not os.path.exists(app_file):
            print(f"Тест 3 НЕ ПРОЙДЕН: Файл app.py не найден по пути {app_file}")
            return False
        
        # Запускаем app.py в отдельном процессе, чтобы не блокировался текущий
        process = subprocess.Popen(
            [sys.executable, app_file],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True
        )
        
        # Даем приложению 3 секунды на запуск
        time.sleep(3)
        
        # Проверяем, запустился ли процесс
        if process.poll() is None:  # Процесс еще работает
            print("  Приложение успешно запустилось")
            # Закрываем приложение
            process.terminate()
            time.sleep(1)
            if process.poll() is None:
                process.kill()
            print("  Приложение остановлено")
            print("Тест 3 (запуск веб-приложения) ПРОЙДЕН")
            return True
        else:
            # Процесс завершился с ошибкой
            stdout, stderr = process.communicate()
            print(f"  Процесс завершился с ошибкой")
            if stderr:
                print(f"  Ошибка: {stderr[:100]}")  # Показываем первые 100 символов ошибки
            print("Тест 3 НЕ ПРОЙДЕН")
            return False
            
    except Exception as e:
        print(f"Тест 3 НЕ ПРОЙДЕН: {e}")
        return False


# Запускаем все тесты
if __name__ == "__main__":
   
    # Запускаем тесты
    test_model_prediction()
    test_prediction_format()
    test_app_import()