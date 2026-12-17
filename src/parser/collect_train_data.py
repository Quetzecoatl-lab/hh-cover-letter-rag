import asyncio
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.parser.hh_client import HHPlaywrightScraper

QUERIES = [
    "Python ML разработчик",
    "AI Engineer LLM",
    "Data Scientist",
    "Продуктовый аналитик",
    "Интернет-маркетолог",
    "Менеджер по продажам B2B",
    "Руководитель проектов IT",
    "Backend разработчик Python",
    "DevOps инженер",
    "UX UI дизайнер",
]

OUT_PATH = Path("data/raw/vacancies_550.json")


def get_signature(v: dict) -> tuple[str, str]:
    """Ключ уникальности: компания + начало описания (отсекает клоны одной вакансии с разными ID)."""
    return (
        v.get("company", "").strip().lower(),
        v.get("description", "")[:200].strip().lower(),
    )


async def main():
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    raw_existing = json.loads(OUT_PATH.read_text(encoding="utf-8")) if OUT_PATH.exists() else []

    # Чистим уже имеющийся файл от клонов перед стартом
    existing = []
    seen_urls = set()
    seen_sigs = set()

    for v in raw_existing:
        sig = get_signature(v)
        if v["url"] not in seen_urls and sig not in seen_sigs and len(v.get("description", "")) > 200:
            seen_urls.add(v["url"])
            seen_sigs.add(sig)
            existing.append(v)

    OUT_PATH.write_text(json.dumps(existing, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"После очистки от клонов в файле: {len(existing)} уникальных вакансий.")

    scraper = HHPlaywrightScraper()
    if hasattr(scraper, "is_already_applied"):
        async def _false(_page):
            return False
        scraper.is_already_applied = _false

    for q in QUERIES:
        if len(existing) >= 550:
            break
        print(f"\n--- Собираем по запросу: '{q}' ---")
        batch = await scraper.run(queries=[q], pages_per_query=4, max_vacancies=100) or []
        added = 0
        for item in batch:
            sig = get_signature(item)
            if (
                item["url"] not in seen_urls
                and sig not in seen_sigs
                and len(item.get("description", "")) > 200
            ):
                seen_urls.add(item["url"])
                seen_sigs.add(sig)
                existing.append(item)
                added += 1

        OUT_PATH.write_text(json.dumps(existing, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Добавлено {added} чистых вакансий. Всего: {len(existing)}/550")
        await asyncio.sleep(3)

    print(f"\nСбор завершён! Итого уникальных вакансий: {len(existing)}")


if __name__ == "__main__":
    asyncio.run(main())