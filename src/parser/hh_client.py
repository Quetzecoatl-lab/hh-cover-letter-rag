import asyncio
import json
import random
import re
from pathlib import Path
from typing import Any, Dict, List
from urllib.parse import quote_plus, urljoin

from playwright.async_api import BrowserContext, Page, Route, async_playwright
from pydantic import BaseModel, Field


class VacancySchema(BaseModel):
    id: str
    search_query: str
    title: str
    company: str
    url: str
    description: str
    key_skills: List[str] = Field(default_factory=list)
    experience: str
    relevance_score: float | None = None
    matched_chunks: List[str] = Field(default_factory=list)


class HHPlaywrightScraper:
    BASE_DOMAIN = "https://hh.ru"

    def __init__(
        self,
        concurrency: int = 3,
        block_resources: bool = True,
        profile_name: str = "default",
        user_data_dir: str = ".hh_browser_profile",
        headless: bool = False,
        max_concurrency: int = 3,
        rag=None,
        min_score: float = 0.78,
    ):
        self.concurrency = concurrency
        self.block_resources = block_resources
        safe_name = re.sub(r"[^a-zA-Z0-9_-]", "_", profile_name.strip() or "default")
        self.profile_dir = Path(f"data/browser_profile_{safe_name}")
        self._no_captcha_event = asyncio.Event()
        self._no_captcha_event.set()
        self._captcha_lock = asyncio.Lock()
        self.user_data_dir = Path(user_data_dir)
        self.headless = headless
        self.max_concurrency = max_concurrency
        self.rag = rag
        self.min_score = min_score

    async def _setup_context_routing(self, context: BrowserContext) -> None:
        """Блокирует только тяжёлое медиа и шрифты, оставляя картинки и стили для капчи."""
        if not self.block_resources:
            return

        async def _route_handler(route: Route) -> None:
            if route.request.resource_type in {"media", "font"}:
                await route.abort()
            else:
                await route.continue_()

        await context.route("**/*", _route_handler)

    async def _has_captcha(self, page: Page) -> bool:
        """Проверяет, является ли открытая страница капчей HH или Yandex SmartCaptcha."""
        try:
            current_url = (page.url or "").lower()
            if any(k in current_url for k in ("captcha", "showcaptcha", "smartcaptcha", "blocked_access")):
                return True

            return await page.evaluate(
                """() => {
                    const selectors = [
                        'form[action*="captcha"]',
                        '.hh-captcha',
                        '.smart-captcha',
                        'iframe[src*="smartcaptcha"]',
                        'iframe[src*="captcha"]',
                        'input[name="captcha"]',
                        '[data-qa="captcha"]',
                        '#captcha-container'
                    ];
                    if (selectors.some(sel => document.querySelector(sel))) {
                        return true;
                    }
                    const text = (document.body?.innerText || '').toLowerCase();
                    return (
                        text.includes('подтвердите, что вы не робот') ||
                        text.includes('я не робот') ||
                        text.includes('символы с картинки') ||
                        text.includes('подозрительная активность') ||
                        text.includes('нажмите в таком порядке')
                    );
                }"""
            )
        except Exception:
            return False

    async def _has_captcha(self, page: Page) -> bool:
        """Проверяет, является ли открытая страница или её фрейм капчей HH / Yandex."""
        try:
            current_url = (page.url or "").lower()
            if any(k in current_url for k in ("captcha", "showcaptcha", "smartcaptcha", "blocked_access")):
                return True

            title = (await page.title() or "").lower()
            if any(k in title for k in ("капча", "captcha", "проверка", "робот")):
                return True

            for frame in page.frames:
                f_url = (frame.url or "").lower()
                if any(k in f_url for k in ("captcha", "smartcaptcha", "challenge")):
                    return True

            return await page.evaluate(
                """() => {
                    const selectors = [
                        'form[action*="captcha"]',
                        '.hh-captcha',
                        '.smart-captcha',
                        'iframe[src*="smartcaptcha"]',
                        'iframe[src*="captcha"]',
                        'input[name="captcha"]',
                        '[data-qa*="captcha"]',
                        '#captcha-container',
                        'img[src*="captcha"]'
                    ];
                    if (selectors.some(sel => document.querySelector(sel))) {
                        return true;
                    }
                    const text = (document.body?.innerText || '').toLowerCase();
                    return (
                        text.includes('подтвердите, что вы не робот') ||
                        text.includes('я не робот') ||
                        text.includes('символы с картинки') ||
                        text.includes('введите текст с картинки') ||
                        text.includes('подозрительная активность') ||
                        text.includes('нажмите в таком порядке')
                    );
                }"""
            )
        except Exception:
            return False

    async def _wait_if_captcha(self, page: Page, status_callback=None) -> bool:
        """Ставит все потоки на паузу, выводит вкладку с капчей вперёд и ждёт полного решения."""
        if not await self._has_captcha(page):
            return False

        async with self._captcha_lock:
            if not await self._has_captcha(page):
                return True

            self._no_captcha_event.clear()
            try:
                await page.bring_to_front()
            except Exception:
                pass

            msg = "🛑 Обнаружена капча! Введите её в открытом окне браузера..."
            print(f"\n{msg}")
            if status_callback:
                status_callback(msg)

            while True:
                while await self._has_captcha(page):
                    await asyncio.sleep(1.0)
                # Ждём 2.5 сек после исчезновения галочки: вдруг открылся второй экран с картинками
                await asyncio.sleep(2.5)
                if not await self._has_captcha(page):
                    break

            self._no_captcha_event.set()

            ok_msg = "✅ Капча пройдена, продолжаю работу..."
            print(f"{ok_msg}\n")
            if status_callback:
                status_callback(ok_msg)

        return True

    async def _ensure_logged_in(self, page: Page, status_callback=None) -> None:
        """Проверяет авторизацию в профиле; если её нет — ждёт ручного входа."""
        await page.goto(self.BASE_DOMAIN, wait_until="domcontentloaded")
        await self._wait_if_captcha(page, status_callback)

        profile_locator = page.locator(
            '[data-qa="mainmenu_applicantProfile"], '
            '[data-qa="mainmenu_myResumes"], '
            'a[href*="/applicant/resumes"]'
        ).first

        if await profile_locator.count() == 0:
            msg = "🔑 Требуется авторизация на HH.ru. Войдите в аккаунт в браузере..."
            print(f"\n{msg}")
            if status_callback:
                status_callback(msg)

            await page.goto(f"{self.BASE_DOMAIN}/account/login", wait_until="domcontentloaded")
            await self._wait_if_captcha(page, status_callback)
            await profile_locator.wait_for(state="attached", timeout=300000)
            print("[✓] Авторизация выполнена.")

    async def extract_links_from_serp(self, page: Page) -> List[str]:
        """Мгновенно собирает ссылки на вакансии из DOM текущей страницы выдачи."""
        await page.wait_for_selector(
            'a[data-qa="serp-item__title"], a[href*="/vacancy/"]',
            timeout=10000,
        )
        raw_hrefs = await page.eval_on_selector_all(
            'a[data-qa="serp-item__title"], a[href*="/vacancy/"]',
            "els => els.map(e => e.getAttribute('href'))",
        )
        urls: List[str] = []
        seen = set()
        for href in raw_hrefs:
            if not href:
                continue
            clean_href = href.split("?")[0]
            if re.search(r"/vacancy/\d+$", clean_href):
                full_url = urljoin(self.BASE_DOMAIN, clean_href)
                if full_url not in seen:
                    seen.add(full_url)
                    urls.append(full_url)
        return urls

    async def search_and_collect_urls(
        self, page: Page, query: str, pages: int = 5, status_callback=None
    ) -> List[str]:
        encoded_query = quote_plus(query)
        collected_urls: List[str] = []
        seen = set()

        for p in range(pages):
            if status_callback:
                status_callback(f"🔎 «{query}»: страница {p + 1}/{pages} (найдено ссылок: {len(collected_urls)})")

            search_url = f"{self.BASE_DOMAIN}/search/vacancy?text={encoded_query}&page={p}"
            page_urls: List[str] = []

            for attempt in range(4):
                await self._no_captcha_event.wait()
                try:
                    await page.goto(search_url, wait_until="domcontentloaded", timeout=15000)
                    if await self._wait_if_captcha(page, status_callback):
                        continue
                    page_urls = await self.extract_links_from_serp(page)
                    break
                except Exception as e:
                    if await self._wait_if_captcha(page, status_callback):
                        continue
                    print(f"[Warning] Ошибка на странице {p + 1} по запросу '{query}': {e}")
                    break

            if not page_urls:
                break

            new_count = 0
            for u in page_urls:
                if u not in seen:
                    seen.add(u)
                    collected_urls.append(u)
                    new_count += 1

            if new_count == 0:
                break

            await asyncio.sleep(random.uniform(0.25, 0.5))

        return collected_urls

    async def is_already_applied(self, page: Page) -> bool:
        """Проверяет по DOM страницы, откликался ли уже пользователь на эту вакансию."""
        return await page.evaluate(
            """() => {
                const applyBtn = document.querySelector(
                    '[data-qa="vacancy-response-link-top"], [data-qa="vacancy-response-link-bottom"]'
                );
                if (applyBtn) {
                    const text = (applyBtn.innerText || '').trim().toLowerCase();
                    const isDisabled = applyBtn.hasAttribute('disabled') || applyBtn.getAttribute('aria-disabled') === 'true';
                    if (!isDisabled && text.includes('откликнуться')) {
                        return false;
                    }
                    if (isDisabled || text.includes('откликнулись') || text.includes('доставлено')) {
                        return true;
                    }
                }
                const respondedBadge = document.querySelector(
                    '[data-qa="vacancy-response-link-top-responded"], ' +
                    '[data-qa="vacancy-response-link-view-topic"], ' +
                    '[data-qa="vacancy-response-link-view-topic-top"]'
                );
                return Boolean(respondedBadge);
            }"""
        )

    async def parse_vacancy(
        self,
        context: BrowserContext,
        url: str,
        query: str,
        semaphore: asyncio.Semaphore,
        status_callback=None,
    ) -> Dict[str, Any] | None:
        """Открывает вакансию в отдельной вкладке под семафором, оценивает через RAG и парсит."""
        await self._no_captcha_event.wait()
        async with semaphore:
            await self._no_captcha_event.wait()
            page = await context.new_page()
            try:
                for attempt in range(4):
                    await self._no_captcha_event.wait()
                    try:
                        await page.goto(url, wait_until="domcontentloaded", timeout=15000)
                        await asyncio.sleep(1.0)
                        if await self._wait_if_captcha(page, status_callback):
                            continue
                        await page.wait_for_selector('[data-qa="vacancy-title"], h1', timeout=7000)
                        break
                    except Exception:
                        await asyncio.sleep(1.5)
                        if await self._wait_if_captcha(page, status_callback) or not self._no_captcha_event.is_set():
                            await self._no_captcha_event.wait()
                            continue
                        if attempt == 3:
                            return None
                        await asyncio.sleep(0.5)

                if await self.is_already_applied(page):
                    print(f"⏭️ Пропуск (уже есть отклик): {url}")
                    return None

                raw_data = await page.evaluate(
                    """() => {
                        const getText = (sel) => {
                            const el = document.querySelector(sel);
                            return el ? el.innerText.trim() : '';
                        };
                        const title = getText('[data-qa="vacancy-title"]') || getText('h1');
                        const company = getText('[data-qa="vacancy-company-name"]') || 'Не указана';
                        const experience = getText('[data-qa="vacancy-experience"]') || 'Не указан';
                        const description = getText('[data-qa="vacancy-description"]');

                        let skillNodes = document.querySelectorAll('[data-qa="skills-element"]');
                        if (!skillNodes.length) {
                            skillNodes = document.querySelectorAll('[data-qa="bloko-tag__text"]');
                        }
                        const skills = Array.from(skillNodes)
                            .map(el => el.innerText.trim())
                            .filter(Boolean);

                        return { title, company, experience, description, skills };
                    }"""
                )

                description = re.sub(r"\s+", " ", raw_data["description"]).strip()
                if not raw_data["title"] or len(description) < 150:
                    return None

                clean_skills = list(dict.fromkeys(raw_data["skills"]))[:15]
                relevance_score = None
                matched_chunks: List[str] = []

                if self.rag is not None:
                    relevance_score, matched_chunks = await asyncio.to_thread(
                        self.rag.evaluate_vacancy,
                        raw_data["title"],
                        description,
                        clean_skills,
                        3,
                    )
                    if relevance_score < self.min_score:
                        print(
                            f"⏭️ Пропуск по релевантности ({relevance_score:.3f} < {self.min_score}): "
                            f"{raw_data['title']} ({raw_data['company']})"
                        )
                        return None

                id_match = re.search(r"/vacancy/(\d+)", url)
                vac_id = id_match.group(1) if id_match else url

                vacancy = VacancySchema(
                    id=vac_id,
                    search_query=query,
                    title=raw_data["title"],
                    company=raw_data["company"],
                    url=url,
                    description=description[:3500],
                    key_skills=clean_skills,
                    experience=raw_data["experience"],
                    relevance_score=relevance_score,
                    matched_chunks=matched_chunks,
                )
                await asyncio.sleep(random.uniform(0.2, 0.45))
                return vacancy.model_dump()
            except asyncio.CancelledError:
                return None
            except Exception:
                return None
            finally:
                try:
                    await page.close()
                except Exception:
                    pass

    async def run(
        self,
        queries: List[str],
        pages_per_query: int = 5,
        max_vacancies: int = 100,
        status_callback=None,
        skip_urls: set[str] | None = None,
    ) -> List[Dict[str, Any]]:
        self.profile_dir.mkdir(parents=True, exist_ok=True)
        skip_urls = skip_urls or set()

        async with async_playwright() as p:
            context = await p.chromium.launch_persistent_context(
                user_data_dir=str(self.profile_dir),
                headless=False,
                args=["--disable-blink-features=AutomationControlled"],
                user_agent=(
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
                ),
                viewport={"width": 1280, "height": 900},
                locale="ru-RU",
            )
            await self._setup_context_routing(context)
            page = context.pages[0] if context.pages else await context.new_page()

            await self._ensure_logged_in(page, status_callback)

            multiplier = 2.5 if self.rag is not None else 1.4
            target_url_pool = int(max_vacancies * multiplier) + 15
            effective_pages = max(pages_per_query, ((target_url_pool + len(skip_urls)) // 20) + 1)

            url_to_query: Dict[str, str] = {}
            for query in queries:
                if status_callback:
                    status_callback(f"🔎 Собираю ссылки по запросу: «{query}»...")
                urls = await self.search_and_collect_urls(
                    page, query, pages=effective_pages, status_callback=status_callback
                )
                for u in urls:
                    if u not in url_to_query and u not in skip_urls:
                        url_to_query[u] = query
                print(f"По ключу '{query}' найдено новых ссылок: {len(url_to_query)}")
                if len(url_to_query) >= target_url_pool:
                    break

            items_to_parse = list(url_to_query.items())[:target_url_pool]
            print(f"\nНачинаем параллельный парсинг (пул ссылок: {len(items_to_parse)}, цель: {max_vacancies})...")

            semaphore = asyncio.Semaphore(self.concurrency)
            tasks = [
                asyncio.create_task(self.parse_vacancy(context, url, query, semaphore, status_callback))
                for url, query in items_to_parse
            ]

            results: List[Dict[str, Any]] = []
            for idx, coro in enumerate(asyncio.as_completed(tasks), start=1):
                data = await coro
                if data:
                    results.append(data)
                if status_callback:
                    status_callback(
                        f"📄 Парсинг карточек: {idx}/{len(tasks)} | Отобрано подходящих: {len(results)}/{max_vacancies}"
                    )
                if len(results) >= max_vacancies:
                    for t in tasks:
                        if not t.done():
                            t.cancel()
                    break

            await asyncio.gather(*tasks, return_exceptions=True)
            await context.close()
        return results[:max_vacancies]

    async def _has_employer_questionnaire(self, page: Page) -> bool:
        """Проверяет, открылась ли анкета / вопросы работодателя при отклике."""
        if "/applicant/vacancy_response" in page.url:
            return True

        return await page.evaluate(
            """() => {
                const selectors = [
                    '[data-qa="task-body"]',
                    '[data-qa="vacancy-response-popup-form-tasks"]',
                    'textarea[name^="task_"]',
                    'input[name^="task_"]',
                    'form[action*="vacancy_response"]'
                ];
                if (selectors.some(sel => document.querySelector(sel))) {
                    return true;
                }
                const bodyText = (document.body?.innerText || '').toLowerCase();
                return (
                    bodyText.includes('ответьте на вопросы работодателя') ||
                    bodyText.includes('для отклика необходимо ответить на вопросы')
                );
            }"""
        )

    async def apply_to_vacancies(
        self, applications: List[Dict[str, str]], status_callback=None
    ) -> tuple[List[str], Dict[str, str]]:
        """
        Отправляет отклики, проверяет капчу на каждом шаге и отслеживает наличие анкеты работодателя.
        """
        logs: List[str] = []
        statuses: Dict[str, str] = {}
        self.profile_dir.mkdir(parents=True, exist_ok=True)

        async with async_playwright() as p:
            context = await p.chromium.launch_persistent_context(
                user_data_dir=str(self.profile_dir),
                headless=False,
                args=["--disable-blink-features=AutomationControlled"],
                viewport={"width": 1280, "height": 900},
                locale="ru-RU",
            )
            page = context.pages[0] if context.pages else await context.new_page()

            for idx, item in enumerate(applications, start=1):
                url = item["url"]
                letter = item["letter"]
                title = item["title"]

                if status_callback:
                    status_callback(f"📨 Отклик {idx}/{len(applications)}: {title[:35]}...")

                try:
                    for attempt in range(3):
                        await self._no_captcha_event.wait()
                        await page.goto(url, wait_until="domcontentloaded", timeout=20000)
                        if await self._wait_if_captcha(page, status_callback):
                            continue
                        await page.wait_for_selector('[data-qa="vacancy-title"], h1', timeout=7000)
                        break

                    if await self.is_already_applied(page):
                        statuses[url] = "✅ Отправлено ранее"
                        logs.append(f"⏭️ {idx}. {title}: уже откликались ранее.")
                        continue

                    apply_btn = page.locator(
                        '[data-qa="vacancy-response-link-top"], [data-qa="vacancy-response-link-bottom"]'
                    ).first
                    if await apply_btn.count() == 0:
                        statuses[url] = "❌ Не отправлено (нет кнопки)"
                        logs.append(f"⏭️ {idx}. {title}: кнопка отклика не найдена.")
                        continue

                    await apply_btn.click()
                    await asyncio.sleep(1.5)
                    await self._wait_if_captcha(page, status_callback)

                    # 1. Проверяем, не перекинуло ли сразу на анкету работодателя
                    if await self._has_employer_questionnaire(page):
                        statuses[url] = "⚠️ Не отправлено (нужна анкета)"
                        logs.append(f"⚠️ {idx}. {title}: требуется заполнить анкету работодателя (пропущено).")
                        continue

                    # 2. Ищем поле ввода письма
                    letter_input = page.locator(
                        'textarea[data-qa="vacancy-response-popup-form-letter-input"], '
                        'textarea[data-qa="vacancy-response-letter-text"], '
                        'textarea[data-qa="vacancy-response-letter-input"], '
                        'div[role="dialog"] textarea, '
                        'textarea[name="text"]'
                    ).first

                    # 3. Если поле не видно — нажимаем «Приложить сопроводительное» / «Добавить сопроводительное»
                    if await letter_input.count() == 0 or not await letter_input.is_visible():
                        add_letter_btn = page.locator(
                            '[data-qa="vacancy-response-letter-toggle"], '
                            'button:has-text("Приложить сопроводительное"), '
                            'button:has-text("Добавить сопроводительное"), '
                            'button:has-text("Сопроводительное письмо"), '
                            'a:has-text("Приложить сопроводительное"), '
                            'a:has-text("Добавить сопроводительное")'
                        ).first
                        if await add_letter_btn.count() > 0:
                            await add_letter_btn.scroll_into_view_if_needed()
                            await add_letter_btn.click(force=True)
                            await asyncio.sleep(0.8)
                            await self._wait_if_captcha(page, status_callback)

                    # 4. Заполняем открывшееся поле письма и нажимаем «Отправить» или «Откликнуться»
                    if await letter_input.count() > 0 and await letter_input.is_visible():
                        await letter_input.scroll_into_view_if_needed()
                        await letter_input.click()
                        await letter_input.fill(letter)
                        await letter_input.dispatch_event("input")
                        await letter_input.dispatch_event("change")
                        await asyncio.sleep(0.5)

                        submit_btn = page.locator(
                            'button[data-qa="vacancy-response-letter-submit"]:visible, '
                            'button[data-qa="vacancy-response-submit-popup"]:visible, '
                            'div[role="dialog"] button:has-text("Отправить"):visible, '
                            'div[role="dialog"] button:has-text("Откликнуться"):visible, '
                            'button:has-text("Отправить"):visible'
                        ).last

                        if await submit_btn.count() > 0 and await submit_btn.is_visible():
                            await submit_btn.scroll_into_view_if_needed()
                            await submit_btn.click(force=True)
                            await asyncio.sleep(1.5)
                            await self._wait_if_captcha(page, status_callback)

                            if await self._has_employer_questionnaire(page):
                                statuses[url] = "⚠️ Не отправлено (нужна анкета)"
                                logs.append(f"⚠️ {idx}. {title}: после клика открылась анкета работодателя.")
                            else:
                                statuses[url] = "✅ Отправлено"
                                logs.append(f"✅ {idx}. {title}: отклик с письмом успешно отправлен!")
                        else:
                            statuses[url] = "⚠️ Не отправлено (кнопка не найдена)"
                            logs.append(f"⚠️ {idx}. {title}: письмо введено, но кнопка «Отправить» не найдена.")
                    else:
                        modal_submit = page.locator(
                            'button[data-qa="vacancy-response-submit-popup"]:visible, '
                            'div[role="dialog"] button:has-text("Откликнуться"):visible'
                        ).last
                        if await modal_submit.count() > 0:
                            await modal_submit.click(force=True)
                            await asyncio.sleep(1.5)
                            await self._wait_if_captcha(page, status_callback)
                            if await self._has_employer_questionnaire(page):
                                statuses[url] = "⚠️ Не отправлено (нужна анкета)"
                                logs.append(f"⚠️ {idx}. {title}: после клика открылась анкета работодателя.")
                            else:
                                statuses[url] = "✅ Отправлено"
                                logs.append(f"✅ {idx}. {title}: отклик отправлен!")
                        else:
                            statuses[url] = "✅ Отправлено"
                            logs.append(f"✅ {idx}. {title}: отклик отправлен!")

                    await asyncio.sleep(random.uniform(4.0, 5.5))

                except Exception as e:
                    statuses[url] = "❌ Не отправлено (ошибка)"
                    logs.append(f"❌ {idx}. {title}: ошибка при отклике ({e})")

            await context.close()
        return logs, statuses


async def main():
    queries = [
        "Python разработчик",
        "Machine Learning Engineer",
        "Data Scientist",
    ]
    scraper = HHPlaywrightScraper(concurrency=3, block_resources=True)
    vacancies = await scraper.run(queries=queries, pages_per_query=5, max_vacancies=200)

    output_path = Path("data/raw/hh_vacancies.jsonl")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        for item in vacancies:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"\nГотово! Спарсено {len(vacancies)} живых вакансий с HH.ru в {output_path.resolve()}")


if __name__ == "__main__":
    asyncio.run(main())