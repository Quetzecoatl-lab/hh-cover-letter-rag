import sys
if sys.stdout is None:
    sys.stdout = open("app.log", "w", encoding="utf-8", buffering=1)
if sys.stderr is None:
    sys.stderr = sys.stdout

import asyncio
import shutil
from pathlib import Path
import gradio as gr
from src.parser.hh_client import HHPlaywrightScraper
from src.pipeline.generator import CoverLetterGenerator

TEMP_RESUME = Path("data/resume/uploaded_resume.pdf")
generator_cache = None

def generate_letters(pdf_file, query: str, limit: int, sync_lark: bool):
    global generator_cache
    if pdf_file is None:
        return [], "⚠️ Пожалуйста, загрузите PDF-файл вашего резюме."

    TEMP_RESUME.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(pdf_file.name, TEMP_RESUME)

    if generator_cache is None:
        generator_cache = CoverLetterGenerator(resume_pdf=TEMP_RESUME)
    else:
        generator_cache.rag.load_pdf_resume(TEMP_RESUME)

    scraper = HHPlaywrightScraper()
    vacancies = asyncio.run(
        scraper.run(queries=[query], pages_per_query=1, max_vacancies=int(limit))
    )

    if not vacancies:
        return [], "Вакансии по запросу не найдены."

    table_rows = []
    for vac in vacancies:
        letter = generator_cache.process_vacancy(
            title=vac["title"],
            company=vac["company"],
            url=vac["url"],
            skills=vac.get("key_skills", []),
            description=vac.get("description", ""),
            sync_to_lark=sync_lark,
        )
        # Колонки: [Откликаться (Да/Нет), Вакансия, Компания, Ссылка, Сопроводительное письмо]
        table_rows.append([True, vac["title"], vac["company"], vac["url"], letter])

    return table_rows, f"✅ Сгенерировано писем: {len(table_rows)}. Проверьте тексты в таблице ниже и нажмите «Откликнуться на все»."

def send_all_applications(table_data):
    if table_data is None or len(table_data) == 0:
        return "⚠️ Сначала сгенерируйте список писем."

    # Gradio Dataframe может передать pandas.DataFrame или list of lists
    rows = table_data.values.tolist() if hasattr(table_data, "values") else table_data

    to_apply = []
    for row in rows:
        should_apply, title, company, url, letter = row[0], row[1], row[2], row[3], row[4]
        if should_apply and url and letter:
            to_apply.append({"title": f"{title} ({company})", "url": url, "letter": str(letter)})

    if not to_apply:
        return "⚠️ Не выбрано ни одной вакансии (проверьте галочки в первом столбце)."

    scraper = HHPlaywrightScraper()
    logs = asyncio.run(scraper.apply_to_vacancies(to_apply))
    return "### Отчет об отправке откликов:\n" + "\n".join(logs)

with gr.Blocks(title="AI Генератор и авто-отклик HH.ru") as demo:
    gr.Markdown("# AI-помощник для откликов на HH.ru (RAG + QLoRA + Auto-Apply)")

    with gr.Row():
        with gr.Column(scale=1):
            pdf_input = gr.File(label="1. Ваше резюме (.pdf)", file_types=[".pdf"])
            query_input = gr.Textbox(label="2. Запрос на HH.ru", value="Python ML разработчик")
            limit_slider = gr.Slider(minimum=1, maximum=15, value=3, step=1, label="Сколько вакансий собрать")
            lark_checkbox = gr.Checkbox(label="Дублировать в CRM Lark Base", value=True)
            gen_btn = gr.Button("Шаг 1: Собрать вакансии и написать письма", variant="primary")

        with gr.Column(scale=2):
            status_box = gr.Markdown("Загрузите резюме и нажмите **Шаг 1**.")
            apps_table = gr.Dataframe(
                headers=["Отклик", "Вакансия", "Компания", "URL", "Сопроводительное письмо"],
                datatype=["bool", "str", "str", "str", "str"],
                interactive=True,
                wrap=True,
                label="Список подготовленных откликов (тексты можно редактировать прямо в таблице)",
            )
            apply_btn = gr.Button("🚀 Шаг 2: Откликнуться на все выбранные вакансии", variant="stop")
            apply_logs = gr.Markdown()

    gen_btn.click(
        fn=generate_letters,
        inputs=[pdf_input, query_input, limit_slider, lark_checkbox],
        outputs=[apps_table, status_box],
    )

    apply_btn.click(
        fn=send_all_applications,
        inputs=[apps_table],
        outputs=apply_logs,
    )

if __name__ == "__main__":
    demo.launch(inbrowser=True)