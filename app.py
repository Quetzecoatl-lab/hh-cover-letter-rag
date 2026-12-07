import sys
if sys.stdout is None:
    sys.stdout = open("app.log", "w", encoding="utf-8", buffering=1)
if sys.stderr is None:
    sys.stderr = sys.stdout

import asyncio
import shutil
import asyncio
import shutil
from pathlib import Path
import gradio as gr
from src.parser.hh_client import HHPlaywrightScraper
from src.pipeline.generator import CoverLetterGenerator

TEMP_RESUME = Path("data/resume/uploaded_resume.pdf")
generator_cache = None

def run_pipeline(pdf_file, query: str, limit: int, sync_lark: bool):
    global generator_cache
    if pdf_file is None:
        return "Пожалуйста, загрузите PDF-файл вашего резюме."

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
        return "Вакансии по запросу не найдены. Попробуйте изменить запрос."

    results_md = []
    for i, vac in enumerate(vacancies, 1):
        letter = generator_cache.process_vacancy(
            title=vac["title"],
            company=vac["company"],
            url=vac["url"],
            skills=vac.get("key_skills", []),
            description=vac.get("description", ""),
            sync_to_lark=sync_lark,
        )
        block = (
            f"### {i}. {vac['title']} — {vac['company']}\n"
            f"[Открыть вакансию на HH.ru]({vac['url']})\n\n"
            f"**Сопроводительное письмо:**\n> {letter}\n\n---"
        )
        results_md.append(block)

    return "\n".join(results_md)

with gr.Blocks(title="AI Генератор откликов HH.ru") as demo:
    gr.Markdown("# AI-помощник для откликов на HH.ru (RAG + QLoRA)")
    gr.Markdown("Загрузите ваше резюме в PDF — система сама найдет свежие вакансии, подберет релевантный опыт и напишет письма в стиле CEO.")

    with gr.Row():
        with gr.Column(scale=1):
            pdf_input = gr.File(label="1. Ваше резюме (.pdf)", file_types=[".pdf"])
            query_input = gr.Textbox(label="2. Кого ищем (запрос на HH)", value="Python ML разработчик")
            limit_slider = gr.Slider(minimum=1, maximum=10, value=3, step=1, label="Сколько вакансий обработать")
            lark_checkbox = gr.Checkbox(label="Отправлять результаты в CRM Lark Base", value=True)
            run_btn = gr.Button("Найти вакансии и написать письма", variant="primary")

        with gr.Column(scale=2):
            output_area = gr.Markdown(label="Готовые отклики")

    run_btn.click(
        fn=run_pipeline,
        inputs=[pdf_input, query_input, limit_slider, lark_checkbox],
        outputs=output_area,
    )

if __name__ == "__main__":
    demo.launch(inbrowser=True)