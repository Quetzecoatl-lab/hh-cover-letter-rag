# HH Cover Letter RAG & QLoRA Pipeline

End-to-end система для автоматического сбора вакансий с HH.ru, семантического сопоставления требований с опытом кандидата (RAG) и генерации персонализированных сопроводительных писем с помощью локально дообученной модели **Qwen-2.5-7B-Instruct (QLoRA)** с выгрузкой в CRM **Lark Base**.

## Архитектура и пайплайн

1. **Сбор данных (`src/parser/hh_client.py`)**
   - Асинхронный парсер на `Playwright` с постоянным профилем браузера (`launch_persistent_context`) и обходом антибот-проверок.
   - Извлечение названия, компании, ключевых навыков и полного описания вакансии.

2. **Синтез и валидация датасета (`src/dataset/prepare_dataset.py`)**
   - Дистилляция знаний (Knowledge Distillation) из Teacher-модели (`Qwen3-32B` через Groq API) в формат `instruction / input / output`.
   - Двухуровневая фильтрация качества (Reject Sampling): регулярный фильтр HR-штампов + **LLM-as-a-Judge** для отсечения галлюцинаций по стеку кандидата.
   - Разделение на `train.jsonl` (85%) и `val.jsonl` (15%).

3. **RAG по резюме (`src/rag/retriever.py`)**
   - Парсинг PDF-резюме (`pypdf`), чанкинг (`RecursiveCharacterTextSplitter`).
   - Векторный поиск по косинусному сходству в **FAISS** на базе мультиязычных эмбеддингов `intfloat/multilingual-e5-small` (с асимметричными префиксами `passage:` и `query:`).

4. **QLoRA Fine-Tuning (`src/training/train_qlora.py`)**
   - Базовая модель: `Qwen/Qwen2.5-7B-Instruct` в 4-битном квантовании **NF4** (`bitsandbytes`, `bfloat16`).
   - LoRA-адаптеры (`r=16`, `lora_alpha=32`, `dropout=0.05`) на все линейные проекции Attention и MLP (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`).
   - Обучено локально на **NVIDIA RTX 3080 Ti (12 GB VRAM)** за 76 секунд:
     - `Eval Loss`: `1.645` -> **`1.179`** -> **`1.108`**
     - `Eval Token Accuracy`: `64.4%` -> **`73.3%`** -> **`73.7%`**

5. **Инференс и CRM-интеграция (`src/pipeline/generator.py`, `src/integrations/lark_client.py`)**
   - Генерация письма на базе Топ-3 релевантных чанков из резюме.
   - Автоматическая отправка вакансии, навыков и сгенерированного письма в **Lark Base** через OpenAPI.

## Быстрый запуск

```bash
# 1. Установка зависимостей
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

# 2. Настройка переменных окружения (.env)
# GROQ_API_KEY=...
# LARK_APP_ID=...
# LARK_APP_SECRET=...
# LARK_APP_TOKEN=...
# LARK_TABLE_ID=...

# 3. Обучение LoRA-адаптера
python -m src.training.train_qlora

# 4. Запуск веб-интерфейса (или сквозного генератора)
python app.py
```
