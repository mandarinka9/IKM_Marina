import gradio as gr
import pickle

# Загружаем сохраненные компоненты
with open('../models/spam_classifier.pkl', 'rb') as f:
    loaded_model = pickle.load(f)

with open('../models/tfidf_vectorizer.pkl', 'rb') as f:
    loaded_tfidf = pickle.load(f)

with open('../models/scaler.pkl', 'rb') as f:
    loaded_scaler = pickle.load(f)

def predict_spam(message):
    """
    Функция для предсказания: является ли сообщение спамом
    """
    # Преобразуем текст в TF-IDF
    # TF-IDF - мера, используемая для оценки важности слова в контексте категории, документа или коллекции документов
    # Как правило этот показатель определяется для каждого слова. Чем выше значение данного показателя, тем значимее слово в контексте категории, документа, коллекции
    message_tfidf = loaded_tfidf.transform([message]).toarray()
    
    # Масштабируем числовые признаки
    message_scaled = loaded_scaler.transform(message_tfidf)
    
    # Делаем предсказание
    prediction = loaded_model.predict(message_scaled)[0]
    probability = loaded_model.predict_proba(message_scaled)[0]
    
    if prediction == 1:
        result = "СПАМ"
        confidence = probability[1]
    else:
        result = "НЕ СПАМ (обычное сообщение)"
        confidence = probability[0]
    
    return f"{result}\n\nУверенность: {confidence:.2%}"

# Создаем интерфейс Gradio
interface = gr.Interface(
    fn=predict_spam,
    inputs=gr.Textbox(
        label="Введите SMS сообщение для проверки",
        placeholder="Например: Congratulations! You've won a free iPhone! Click here to claim...",
        lines=4
    ),
    outputs=gr.Textbox(label="Результат проверки", lines=3),
    title="Детектор спама в SMS"
)

# Запускаем интерфейс
interface.launch(share=False)