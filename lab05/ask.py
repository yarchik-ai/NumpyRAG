import json
import os
from pathlib import Path
import numpy as np
from dotenv import load_dotenv
from openai import OpenAI, APIError

# Определение пути к папке проекта
folder = Path(__file__).resolve().parent # folder - хранит путь к папке проекта


instruction = (
    "Ответь по-русски. Если переданы фрагменты, используй только сведения из них "
    "и указывай ID источников в квадратных скобках. Если данных недостаточно, "
    "объясни, чего не хватает. Если передан только вопрос, ответь по своим знаниям."
)


# Вычисление косинусного сходства
def cosine_similarity(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.ndim != 1 or a.shape != b.shape:
        raise ValueError("Размерности векторов не совпадают. Проверь модель и индекс.")
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    if denominator == 0 or not np.isfinite(denominator): # np.isfinite() проверяет, является ли число конечным.
        raise ValueError("Обнаружен нулевой или некорректный вектор.")
    return np.dot(a, b) / denominator


# Поиск трёх наиболее похожих фрагментов
def search(records, question_vector):
    results = []
    for fragment in records:
        score = cosine_similarity(question_vector,fragment["embedding"])
        results.append((score, fragment))
    results.sort(key=lambda pair: pair[0], reverse=True)
    return results[:3]


# Получение ответа от языковой модели
def get_answer(client, prompt):
    response = client.responses.create(
        model=os.environ["LLM_MODEL"],
        instructions=instruction,
        input=prompt,
        max_output_tokens=500
    )
    return response.output_text # получаем текст ответа модели


# Основная программа
def main():
    load_dotenv(folder / ".env")

    # Чтение поискового индекса
    index_path = folder / "index.json"

    if not index_path.exists(): # .exists() проверяет существование файла или папки
        print("Нет index.json. Сначала запусти build_index.py в этой папке.")
        return

    with index_path.open(encoding="utf-8") as file:
        records = json.load(file)

    if not isinstance(records, list) or len(records) < 3: # isinstance() проверяет принадлежность объекта определённому типу
        raise ValueError("Для поиска нужны хотя бы три записи в индексе.")

    # Подключение моделей
    api_key = os.environ["LLM_API_KEY"]

    embedding_client = OpenAI(
        api_key=api_key,
        base_url=os.environ["EMBEDDING_BASE_URL"]
    )

    llm_client = OpenAI(
        api_key=api_key,
        base_url=os.environ["LLM_BASE_URL"]
    )

    # Ввод вопроса
    question = input("Введите вопрос: ").strip()

    if not question:
        print("Вопрос пуст.")
        return

    # Получение эмбеддинга вопроса
    prefix = os.getenv("QUERY_PREFIX", "")

    response = embedding_client.embeddings.create(
        model=os.environ["EMBEDDING_MODEL"],
        input=prefix + question
    )

    question_vector = response.data[0].embedding

    # Поиск Top-3
    top_3 = search(records, question_vector)

    # Вывод найденных фрагментов
    passages = []

    print("\nТри найденных фрагмента")

    for score, fragment in top_3:
        print(f"\n[{fragment['id']}] Сходство: {score:.3f}")
        print("Источник:", fragment["source"])
        print(fragment["text"])

        passages.append(
            f"[{fragment['id']}] {fragment['text']}"
        )

    # Формирование контекста
    context = "\n\n".join(passages)

    rag_prompt = f"Вопрос: {question}\n\nФрагменты:\n{context}"

    # Вывод запросов перед отправкой
    print("\nОбщая инструкция:\n", instruction)
    print("\nЗапрос с RAG:\n", rag_prompt)
    print("\nЗапрос без RAG:\n", question)

    # Генерация двух независимых ответов
    print("\nС RAG:\n", get_answer(llm_client, rag_prompt))
    print("\nБез RAG:\n", get_answer(llm_client, question))


# Запуск программы и обработка ошибок
if __name__ == "__main__":
    try:
        main()

    except KeyError as error:
        print(f"Отсутствует поле {error}. Проверь .env и index.json.")

    except APIError as error:
        print("Ошибка API:", type(error).__name__, getattr(error, "status_code", "")) # пытается получить код ответа сервера
        print("Проверь VPN ЮФУ, адреса серверов, доступ и названия моделей.")

    except (OSError, ValueError, TypeError) as error:
        print("Ошибка:", error)