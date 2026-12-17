import json
import os
import random
import re
import time
from pathlib import Path
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()
client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY"),
    http_options=types.HttpOptions(timeout=25_000),
)
# client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

MODELS_POOL = [
    m.name.replace("models/", "")
    for m in client.models.list()
    if "generateContent" in (m.supported_actions or []) and "gemini" in m.name.lower()
]
CURRENT_MODEL_IDX = 0

RAW_FILE = Path("data/raw/vacancies_550.json")
CHECKPOINT_FILE = Path("data/dataset/raw_generated.jsonl")
TRAIN_FILE = Path("data/dataset/train.jsonl")
VAL_FILE = Path("data/dataset/val.jsonl")

SYSTEM_INSTRUCTION = (
    "Напиши строго на русском языке короткое сопроводительное письмо для CEO "
    "(3–4 предложения, одним абзацем, без списков, без заголовков и без плейсхолдеров вроде [Имя CEO]). "
    "Опирайся только на реальный опыт из профиля кандидата и завершай призывом на 15-минутный звонок."
)


def is_clean_letter(text: str) -> bool:
    """Reject Sampling: отсекаем списки, плейсхолдеры, иероглифы и воду."""
    if not text or len(text) < 180 or len(text) > 650:
        return False
    bad_patterns = [
        r"\[.*?\]",                 # [Имя CEO]
        r"(^|\n)\s*[-*•\d]+\.",     # Маркированные или нумерованные списки
        r"[\u4e00-\u9fff]",         # Китайские иероглифы
        r"уважаемый|добрый день|меня заинтересовала|прошу рассмотреть",
    ]
    for pat in bad_patterns:
        if re.search(pat, text, flags=re.IGNORECASE):
            return False
    return True


def generate_pair(vac: dict) -> dict | None:
    global CURRENT_MODEL_IDX
    prompt = f"""
Дана вакансия:
Название: {vac['title']}
Компания: {vac['company']}
Навыки: {', '.join(vac.get('key_skills', []))}
Описание: {vac['description'][:1500]}

Выполни 2 шага и верни ответ строго в JSON с ключами "profile" и "letter":
1. "profile": придумай реалистичный, плотный фрагмент резюме подходящего кандидата (3–4 предложения с конкретными инструментами, цифрами и прошлым местом работы, НЕ совпадающим с компанией "{vac['company']}").
2. "letter": напиши сопроводительное письмо от лица этого кандидата для CEO компании "{vac['company']}" строго в 1 абзац (3–4 предложения), без приветствий, без списков, без скобок, с призывом на 15-минутный звонок в конце.
"""
    try:
        resp = client.models.generate_content(
            model=MODELS_POOL[CURRENT_MODEL_IDX],
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.8,
                max_output_tokens=1500,
                response_mime_type="application/json",
            ),
        )
        data = json.loads(resp.text.strip())

        profile = data.get("profile", "").strip()
        letter = data.get("letter", "").strip()

        if len(profile) < 100 or not is_clean_letter(letter):
            return None

        user_input = (
            f"Профиль кандидата:\n{profile}\n\n"
            f"Вакансия: {vac['title']} ({vac['company']})\n"
            f"Ключевые навыки: {', '.join(vac.get('key_skills', []))}\n"
            f"Описание: {vac['description'][:1500]}"
        )
        return {
            "instruction": SYSTEM_INSTRUCTION,
            "input": user_input,
            "output": letter,
        }
    except Exception as e:
        err_msg = str(e)
        if any(code in err_msg for code in ("429", "404", "400", "503", "504")) and CURRENT_MODEL_IDX + 1 < len(MODELS_POOL):
            CURRENT_MODEL_IDX += 1
            print(f"Переключаюсь на следующую модель: {MODELS_POOL[CURRENT_MODEL_IDX]}")
        else:
            print(f"Ошибка Gemini API (пауза 15 сек): {e}")
            time.sleep(15)
        return None


def main():
    vacancies = json.loads(RAW_FILE.read_text(encoding="utf-8"))
    CHECKPOINT_FILE.parent.mkdir(parents=True, exist_ok=True)

    existing = []
    processed_signatures = set()
    if CHECKPOINT_FILE.exists():
        for line in CHECKPOINT_FILE.read_text(encoding="utf-8").splitlines():
            if line.strip():
                item = json.loads(line)
                existing.append(item)
                for row in item["input"].splitlines():
                    if row.startswith("Вакансия: "):
                        processed_signatures.add(row.strip())
                        break

    print(f"Уже собрано примеров: {len(existing)}. Цель: 450.")

    with CHECKPOINT_FILE.open("a", encoding="utf-8") as f:
        for idx, vac in enumerate(vacancies, 1):
            if len(existing) >= 450:
                break

            sig = f"Вакансия: {vac['title']} ({vac['company']})"
            if sig in processed_signatures:
                continue

            pair = generate_pair(vac)
            if pair:
                existing.append(pair)
                processed_signatures.add(sig)
                f.write(json.dumps(pair, ensure_ascii=False) + "\n")
                f.flush()
                print(f"[{len(existing)}/450] +1 пример ({vac['title']})")
            time.sleep(4.2)

    random.shuffle(existing)
    split_idx = int(len(existing) * 0.85)
    train_data = existing[:split_idx]
    val_data = existing[split_idx:]

    TRAIN_FILE.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in train_data) + "\n", encoding="utf-8")
    VAL_FILE.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in val_data) + "\n", encoding="utf-8")
    print(f"\nГотово! Train: {len(train_data)} | Val: {len(val_data)}")


if __name__ == "__main__":
    main()