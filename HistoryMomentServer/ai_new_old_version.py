from historical_text_classifier import RandomForestTextClassifier

# Инициализация модели
model = RandomForestTextClassifier()

# Обучение модели
model.train()

def filter_sentences(sentences):
    """
    Фильтрует список предложений, оставляя только те,
    которые классифицированы как историческая справка (1).
    
    Args:
        sentences (list): Список строк (предложений).
    
    Returns:
        str: Отфильтрованный текст, объединенный в одну строку.
    """
    filtered_sentences = []
    for sentence in sentences:
        # Модель возвращает 1 для 'historical_background'
        if model.predict(sentence) == 1:
            filtered_sentences.append(sentence.strip())
    return '. '.join(filtered_sentences)

def get_subs_text(full_text):
    """
    Основная функция для получения исторически значимого текста из документа.
    
    Args:
        full_text (str): Исходный полный текст.
    
    Returns:
        str: Текст, содержащий только предложения, отнесенные к исторической справке.
    """
    sentences = [s.strip() for s in full_text.split('.') if s.strip()]
    result_text = filter_sentences(sentences, model)
    return result_text

