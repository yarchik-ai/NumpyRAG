import os
import json
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

embedding_client = OpenAI(
    api_key=os.environ["LLM_API_KEY"],
    base_url=os.environ["EMBEDDING_BASE_URL"]
)

embedding_model = os.environ["EMBEDDING_MODEL"]
document_prefix = os.getenv("DOCUMENT_PREFIX", "")

def get_embedding(text):
    response = embedding_client.embeddings.create(
        model=embedding_model,
        input=document_prefix + text
    )
    return response.data[0].embedding


# читает JSON-файл и преобразует его содержимое в словарь
with open("corpus.json", "r", encoding="utf-8") as file:
    corpus = json.load(file)

# Добавление эмбеддингов в словарь
for fragment in corpus:
    fragment["embedding"] = get_embedding(fragment["text"])
    print("Обработан фрагмент:", fragment["id"])
# Проверка размерности: для вычисления скалярного произведения необходимо, чтобы векторы имели одинаковую размерность.
dimensions = {len(fragment["embedding"]) for fragment in corpus}
if len(dimensions) != 1 or 0 in dimensions:
    raise ValueError("Ошибка размерности эмбеддингов")

# запись объектов Python в JSON-файл
with open('index.json', 'w', encoding = 'utf-8') as file:
    json.dump(corpus,file, ensure_ascii = False,indent = 4)

print("Индекс успешно создан")
print("Количество фрагментов:", len(corpus))
print("Размерность эмбеддингов:", dimensions)
