import sys
if sys.stdout is None:
    sys.stdout = open("app.log", "w", encoding="utf-8", buffering=1)
if sys.stderr is None:
    sys.stderr = sys.stdout

import asyncio
import json
import shutil
import threading
import time
from pathlib import Path
import gradio as gr
from src.integrations.lark_client import LarkBaseClient
from src.parser.hh_client import HHPlaywrightScraper
from src.pipeline.generator import CoverLetterGenerator

TEMP_RESUME = Path("data/resume/uploaded_resume.pdf")
CHECKPOINT_FILE = Path("data/output/generated_letters.jsonl")
generator_cache = None


def fmt_time(sec: float) -> str:
    m, s = divmod(sec, 60)
    if m >= 1:
        return f"{int(m)} мин {s:04.1f} сек"
    return f"{s:.1f} сек"


def render_timers_md(
    parse_elapsed: float | None = None,
    parse_done: bool = False,
    parse_msg: str = "Ожидание запуска...",
    gen_elapsed: float | None = None,
    gen_done: bool = False,
    gen_msg: str = "Ожидание завершения парсинга...",
) -> str:
    if parse_elapsed is None:
        p_line = f"⏸ **Этап 1. Парсинг и RAG-фильтр HH.ru:** `{parse_msg}`"
    elif not parse_done:
        p_line = f"⏱ **Этап 1. Парсинг и RAG-фильтр HH.ru:** `{fmt_time(parse_elapsed)}` — {parse_msg}"
    else:
        p_line = f"✅ **Этап 1. Парсинг HH.ru завершён за `{fmt_time(parse_elapsed)}`** ({parse_msg})"

    if gen_elapsed is None:
        g_line = f"⏸ **Этап 2. Генерация и Lark:** `{gen_msg}`"
    elif not gen_done:
        g_line = f"⏱ **Этап 2. Генерация и Lark:** `{fmt_time(gen_elapsed)}` — {gen_msg}"
    else:
        g_line = f"✅ **Этап 2. Генерация и Lark завершён за `{fmt_time(gen_elapsed)}`** ({gen_msg})"

    total_block = ""
    if parse_done and gen_done and parse_elapsed is not None and gen_elapsed is not None:
        total_block = f"\n\n🏁 **Общее время выполнения:** `{fmt_time(parse_elapsed + gen_elapsed)}`"

    return f"{p_line}\n\n{g_line}{total_block}"


def load_saved_rows() -> tuple[list, set, dict[str, str]]:
    rows, seen, lark_ids = [], set(), {}
    if CHECKPOINT_FILE.exists():
        for line in CHECKPOINT_FILE.read_text(encoding="utf-8").splitlines():
            if line.strip():
                item = json.loads(line)
                status = item.get("status", "⏳ Ожидает отклика")
                score = item.get("relevance_score", 0.0)
                should_apply = not str(status).startswith("✅")
                rows.append([should_apply, status, score, item["title"], item["company"], item["url"], item["letter"]])
                seen.add(item["url"])
                if item.get("lark_record_id"):
                    lark_ids[item["url"]] = item["lark_record_id"]
    return rows, seen, lark_ids


def save_checkpoint(row: list, lark_record_id: str | None = None):
    CHECKPOINT_FILE.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "status": row[1],
        "relevance_score": row[2],
        "title": row[3],
        "company": row[4],
        "url": row[5],
        "letter": row[6],
        "lark_record_id": lark_record_id,
    }
    with open(CHECKPOINT_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def generate_letters(
    pdf_file,
    query: str,
    account_name: str,
    limit: int,
    min_score: float,
    sync_lark: bool,
    resume_mode: bool,
):
    global generator_cache
    if pdf_file is None:
        yield [], "⚠️ Загрузите PDF-файл резюме."
        return

    if not query or not query.strip():
        yield [], "⚠️ Введите поисковый запрос для HH.ru."
        return

    if not resume_mode and CHECKPOINT_FILE.exists():
        CHECKPOINT_FILE.unlink()

    table_rows, processed_urls, lark_ids_map = load_saved_rows() if resume_mode else ([], set(), {})

    yield table_rows, render_timers_md(
        parse_elapsed=0.0,
        parse_msg="Загружаю резюме и RAG-модель...",
    )

    TEMP_RESUME.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(pdf_file.name, TEMP_RESUME)

    if generator_cache is None:
        generator_cache = CoverLetterGenerator(resume_pdf=TEMP_RESUME)
    else:
        generator_cache.rag.load_pdf_resume(TEMP_RESUME)

    parse_state = {
        "msg": "Открываю браузер и проверяю авторизацию...",
        "vacancies": [],
        "done": False,
        "error": None,
    }

    def _parse_worker():
        try:
            scraper = HHPlaywrightScraper(
                concurrency=3,
                block_resources=True,
                profile_name=account_name or "default",
                rag=generator_cache.rag,
                min_score=float(min_score),
            )
            pages_needed = max(1, (int(limit) // 20) + 1)
            parse_state["vacancies"] = asyncio.run(
                scraper.run(
                    queries=[query.strip()],
                    pages_per_query=pages_needed,
                    max_vacancies=int(limit),
                    status_callback=lambda m: parse_state.update({"msg": m}),
                    skip_urls=processed_urls,
                )
            )

        except Exception as e:
            parse_state["error"] = str(e)
        finally:
            parse_state["done"] = True

    t1_start = time.perf_counter()
    parse_thread = threading.Thread(target=_parse_worker, daemon=True)
    parse_thread.start()

    while not parse_state["done"]:
        elapsed_1 = time.perf_counter() - t1_start
        yield table_rows, render_timers_md(
            parse_elapsed=elapsed_1,
            parse_done=False,
            parse_msg=parse_state["msg"],
        )
        time.sleep(0.2)

    parse_thread.join()
    parse_total = time.perf_counter() - t1_start

    if parse_state["error"]:
        yield table_rows, f"❌ Ошибка при парсинге ({fmt_time(parse_total)}): {parse_state['error']}"
        return

    vacancies = parse_state["vacancies"]
    parse_summary = f"отобрано релевантных вакансий (score ≥ {min_score:.2f}): {len(vacancies)}"

    if not vacancies:
        yield table_rows, render_timers_md(
            parse_elapsed=parse_total,
            parse_done=True,
            parse_msg=f"вакансий с релевантностью ≥ {min_score:.2f} не найдено (попробуйте снизить порог)",
            gen_msg="Пропущено (нет подходящих вакансий)",
        )
        return

    unprocessed = [v for v in vacancies if v["url"] not in processed_urls]
    BATCH_SIZE = 3

    gen_state = {
        "msg": f"Подготовка генерации для {len(unprocessed)} вакансий...",
        "done": False,
        "error": None,
        "updated": False,
    }

    def _gen_worker():
        try:
            total_to_gen = len(unprocessed)
            if total_to_gen == 0:
                gen_state["msg"] = "Все найденные вакансии уже были в чекпоинте"
                return

            for i in range(0, total_to_gen, BATCH_SIZE):
                batch = unprocessed[i : i + BATCH_SIZE]
                batch_end = min(i + BATCH_SIZE, total_to_gen)
                lark_note = " + отправка в Lark" if sync_lark else ""
                gen_state["msg"] = (
                    f"✍️ Генерирую письма ({i + 1}–{batch_end} из {total_to_gen}){lark_note}..."
                )

                letters = generator_cache.process_vacancies_batch(batch, sync_to_lark=sync_lark)
                for vac, letter in zip(batch, letters):
                    score = round(vac.get("relevance_score") or 0.0, 3)
                    rec_id = vac.get("lark_record_id")
                    row = [True, "⏳ Ожидает отклика", score, vac["title"], vac["company"], vac["url"], letter]
                    save_checkpoint(row, rec_id)
                    table_rows.append(row)
                    processed_urls.add(vac["url"])
                    if rec_id:
                        lark_ids_map[vac["url"]] = rec_id

                gen_state["updated"] = True
                gen_state["msg"] = f"💾 Сохранено {len(table_rows)} писем..."
        except Exception as e:
            gen_state["error"] = str(e)
        finally:
            gen_state["done"] = True

    t2_start = time.perf_counter()
    gen_thread = threading.Thread(target=_gen_worker, daemon=True)
    gen_thread.start()

    while not gen_state["done"]:
        elapsed_2 = time.perf_counter() - t2_start
        current_rows = list(table_rows) if gen_state["updated"] else gr.update()
        gen_state["updated"] = False

        yield current_rows, render_timers_md(
            parse_elapsed=parse_total,
            parse_done=True,
            parse_msg=parse_summary,
            gen_elapsed=elapsed_2,
            gen_done=False,
            gen_msg=gen_state["msg"],
        )
        time.sleep(0.2)

    gen_thread.join()
    gen_total = time.perf_counter() - t2_start

    if gen_state["error"]:
        yield table_rows, render_timers_md(
            parse_elapsed=parse_total,
            parse_done=True,
            parse_msg=parse_summary,
            gen_elapsed=gen_total,
            gen_done=False,
            gen_msg=f"❌ Ошибка: {gen_state['error']}",
        )
        return

    gen_summary = f"готово писем: {len(table_rows)}" + (", выгружено в Lark" if sync_lark else "")
    yield table_rows, render_timers_md(
        parse_elapsed=parse_total,
        parse_done=True,
        parse_msg=parse_summary,
        gen_elapsed=gen_total,
        gen_done=True,
        gen_msg=gen_summary,
    )


def send_all_applications(table_data, account_name: str):
    if table_data is None or len(table_data) == 0:
        yield gr.update(), "⚠️ Сначала сгенерируйте список писем."
        return

    rows = table_data.values.tolist() if hasattr(table_data, "values") else [list(r) for r in table_data]
    to_apply = [
        {"title": f"{r[3]} ({r[4]})", "url": r[5], "letter": str(r[6])}
        for r in rows if r[0] and r[5] and r[6]
    ]
    if not to_apply:
        yield rows, "⚠️ Не выбрано ни одной вакансии."
        return

    apply_state = {
        "msg": "Запускаю браузер для отправки откликов...",
        "logs": [],
        "statuses": {},
        "done": False,
    }

    def _apply_worker():
        scraper = HHPlaywrightScraper(profile_name=account_name or "default")
        logs, statuses = asyncio.run(
            scraper.apply_to_vacancies(to_apply, status_callback=lambda m: apply_state.update({"msg": m}))
        )
        apply_state["logs"] = logs
        apply_state["statuses"] = statuses
        apply_state["done"] = True

    t_start = time.perf_counter()
    th = threading.Thread(target=_apply_worker, daemon=True)
    th.start()

    while not apply_state["done"]:
        elapsed = time.perf_counter() - t_start
        yield gr.update(), f"⏱ **Отправка откликов:** `{fmt_time(elapsed)}` — {apply_state['msg']}"
        time.sleep(0.2)

    th.join()
    total = time.perf_counter() - t_start

    # Проставляем статусы в таблице, обновляем Lark Base и перезаписываем чекпоинт
    lark_client = LarkBaseClient()
    _, _, lark_ids_map = load_saved_rows()
    statuses_map = apply_state["statuses"]

    for r in rows:
        url = r[5]
        if url in statuses_map:
            r[1] = statuses_map[url]
            if statuses_map[url].startswith("✅"):
                r[0] = False
            rec_id = lark_ids_map.get(url)
            if rec_id:
                lark_client.update_vacancy_status(rec_id, statuses_map[url])

    CHECKPOINT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(CHECKPOINT_FILE, "w", encoding="utf-8") as f:
        for r in rows:
            record = {
                "status": r[1],
                "relevance_score": r[2],
                "title": r[3],
                "company": r[4],
                "url": r[5],
                "letter": r[6],
                "lark_record_id": lark_ids_map.get(r[5]),
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    summary_md = f"✅ **Отправка откликов завершена за `{fmt_time(total)}`**\n\n### Отчет об отправке:\n" + "\n".join(apply_state["logs"])
    yield rows, summary_md


with gr.Blocks(title="AI Генератор и авто-отклик HH.ru") as demo:
    gr.Markdown("# AI-помощник для откликов на HH.ru (RAG + QLoRA + Auto-Apply)")
    with gr.Row():
        with gr.Column(scale=1):
            pdf_input = gr.File(label="1. Резюме (.pdf)", file_types=[".pdf"])
            query_input = gr.Textbox(label="2. Запрос на HH.ru", value="")
            account_dropdown = gr.Dropdown(
                choices=["default", "account_2"],
                value="default",
                label="3. Аккаунт HH.ru (профиль браузера)",
                allow_custom_value=True,
            )
            limit_slider = gr.Slider(minimum=1, maximum=200, value=20, step=1, label="Лимит целевых вакансий")
            min_score_slider = gr.Slider(
                minimum=0.70,
                maximum=0.90,
                value=0.78,
                step=0.01,
                label="Порог релевантности RAG (Cosine Score)",
                info="Ниже 0.77 отсеиваются непрофильные роли (РОП, продажи и т.д.)",
            )
            lark_checkbox = gr.Checkbox(label="Дублировать в Lark Base", value=True)
            resume_checkbox = gr.Checkbox(label="Продолжить с прошлого чекпоинта", value=True)
            gen_btn = gr.Button("Шаг 1: Собрать и написать письма", variant="primary")
        with gr.Column(scale=2):
            status_box = gr.Markdown("Загрузите резюме и нажмите **Шаг 1**.")
            apps_table = gr.Dataframe(
                headers=["Отклик", "Статус", "Скор", "Вакансия", "Компания", "URL", "Сопроводительное письмо"],
                datatype=["bool", "str", "number", "str", "str", "str", "str"],
                interactive=True,
                wrap=True,
            )
            apply_btn = gr.Button("🚀 Шаг 2: Откликнуться на выбранные", variant="stop")
            apply_logs = gr.Markdown()

    gen_btn.click(
        fn=generate_letters,
        inputs=[pdf_input, query_input, account_dropdown, limit_slider, min_score_slider, lark_checkbox, resume_checkbox],
        outputs=[apps_table, status_box],
    )
    apply_btn.click(
        fn=send_all_applications,
        inputs=[apps_table, account_dropdown],
        outputs=[apps_table, apply_logs],
    )

if __name__ == "__main__":
    demo.launch(inbrowser=True)