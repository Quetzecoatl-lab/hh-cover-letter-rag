import asyncio
import json
import re
from pathlib import Path
from typing import List, Dict, Any
from urllib.parse import urljoin
from bs4 import BeautifulSoup
from playwright.async_api import async_playwright, Page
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


class HHPlaywrightScraper:
    BASE_DOMAIN = "https://hh.ru"

    async def scroll_page(self, page: Page, steps: int = 5):
        """Плавная прокрутка страницы вниз для подгрузки карточек."""
        for _ in range(steps):
            await page.evaluate("window.scrollBy(0, 1000)")
            await asyncio.sleep(0.5)

    async def extract_links_from_serp(self, page: Page) -> List[str]:
        """Собирает ссылки на вакансии из текущей страницы поисковой выдачи."""
        await self.scroll_page(page, steps=5)
        raw_hrefs = await page.eval_on_selector_all(
            'a[data-qa="serp-item__title"], a[href*="/vacancy/"]',
            "els => els.map(e => e.getAttribute('href'))"
        )
        urls = []
        for href in raw_hrefs:
            if not href:
                continue
            clean_href = href.split("?")[0]
            if re.search(r"/vacancy/\d+$", clean_href):
                full_url = urljoin(self.BASE_DOMAIN, clean_href)
                if full_url not in urls:
                    urls.append(full_url)
        return urls


    async def search_and_collect_urls(self, page: Page, query: str, pages: int = 2) -> List[str]:
        """Вводит запрос в поисковую строку HH как пользователь и листает страницы."""
        await page.goto(self.BASE_DOMAIN, wait_until="domcontentloaded")
        await asyncio.sleep(2)

        # Проверяем, залогинен ли пользователь
        profile_locator = page.locator('[data-qa="mainmenu_applicantProfile"], [data-qa="mainmenu_myResumes"], a[href*="/applicant/resumes"]').first
        if await profile_locator.count() == 0:
            await page.goto(f"{self.BASE_DOMAIN}/account/login", wait_until="domcontentloaded")
            # Ждем до 5 минут (300 000 мс) прямо в браузере, пока пользователь не войдет в аккаунт
            await profile_locator.wait_for(state="attached", timeout=300000)
            await page.goto(self.BASE_DOMAIN, wait_until="domcontentloaded")
            await asyncio.sleep(2)

        search_input = page.locator('input[data-qa="search-input"], input#a11y-search-input').first

        try:
            await search_input.wait_for(state="visible", timeout=10000)
        except Exception:
            print("\n[!] Не видно строку поиска (пройдите проверку/капчу или залогиньтесь в открытом окне браузера)...")
            await search_input.wait_for(state="visible", timeout=120000)

        await search_input.fill("")
        await search_input.type(query, delay=80)
        await page.keyboard.press("Enter")

        try:
            await page.wait_for_url("**/search/vacancy**", timeout=15000)
        except Exception:
            print(f"[Warning] Не удалось перейти в поиск по запросу '{query}'. Текущий URL: {page.url}")
            return []

        await asyncio.sleep(2)
        collected_urls = []

        for p in range(pages):
            page_urls = await self.extract_links_from_serp(page)
            for u in page_urls:
                if u not in collected_urls:
                    collected_urls.append(u)

            if p < pages - 1:
                next_btn = page.locator('a[data-qa="pager-next"]').first
                if await next_btn.count() > 0:
                    await next_btn.click()
                    await asyncio.sleep(2.5)
                else:
                    break

        return collected_urls




    async def is_already_applied(self, page: Page) -> bool:
        """Проверяет, есть ли уже отклик на вакансию (строго по кнопкам в шапке вакансии)."""
        # 1. Если в шапке или внизу вакансии есть активная кнопка «Откликнуться» — отклика точно ещё не было
        apply_btn = page.locator('[data-qa="vacancy-response-link-top"], [data-qa="vacancy-response-link-bottom"]').first
        if await apply_btn.count() > 0 and await apply_btn.is_visible():
            btn_text = (await apply_btn.inner_text()).strip().lower()
            if "откликнуться" in btn_text:
                return False

        # 2. Проверяем плашку «Вы откликнулись» или кнопку перехода в чат отклика
        responded_badge = page.locator(
            '[data-qa="vacancy-response-link-top-responded"], '
            '[data-qa="vacancy-response-link-view-topic"], '
            '[data-qa="vacancy-response-link-view-topic-top"]'
        ).first
        if await responded_badge.count() > 0 and await responded_badge.is_visible():
            return True

        return False    
    # async def is_already_applied(self, page: Page) -> bool:
    #     """Проверяет по DOM страницы, откликался ли уже пользователь на эту вакансию."""
    #     # 1. На HH после отклика вместо кнопки отклика появляется кнопка перехода в чат ("Вы откликнулись")
    #     already_applied_locator = page.locator(
    #         '[data-qa="vacancy-response-link-view-topic"], '
    #         '[data-qa="vacancy-response-link-view-topic-top"], '
    #         'a[href*="/applicant/negotiations"]'
    #     ).first
    #     if await already_applied_locator.count() > 0:
    #         return True

    #     # 2. Проверяем наличие активной кнопки отклика и её состояние
    #     apply_btn = page.locator(
    #         '[data-qa="vacancy-response-link-top"], [data-qa="vacancy-response-link-bottom"]'
    #     ).first

    #     if await apply_btn.count() == 0:
    #         # Активной кнопки отклика нет (вакансия в архиве или уже есть отклик)
    #         return True

        # 3. Проверяем, не заблокирована ли сама кнопка (disabled / aria-disabled) и её текст
        is_disabled = await apply_btn.get_attribute("disabled") is not None or (
            await apply_btn.get_attribute("aria-disabled") == "true"
        )
        btn_text = (await apply_btn.inner_text()).strip().lower()
        if is_disabled or "откликнулись" in btn_text or "доставлено" in btn_text:
            return True

        return False
    
    async def parse_vacancy(self, page: Page, url: str, query: str) -> Dict[str, Any] | None:
        try:
            await page.goto(url, wait_until="domcontentloaded", timeout=20000)
            await page.wait_for_selector('[data-qa="vacancy-title"], h1', timeout=10000)

            await asyncio.sleep(0.7)

                # Пропускаем вакансию, если отклик уже был отправлен ранее
            if await self.is_already_applied(page):
                print(f"⏭️ Пропуск (уже есть отклик): {url}")
                return None
            await asyncio.sleep(0.7)

            html = await page.content()
            soup = BeautifulSoup(html, "html.parser")

            id_match = re.search(r"/vacancy/(\d+)", url)
            vac_id = id_match.group(1) if id_match else url

            title_el = soup.find(attrs={"data-qa": "vacancy-title"}) or soup.find("h1")
            if not title_el:
                return None
            title = title_el.get_text(strip=True)

            company_el = soup.find(attrs={"data-qa": "vacancy-company-name"})
            company = company_el.get_text(" ", strip=True) if company_el else "Не указана"

            exp_el = soup.find(attrs={"data-qa": "vacancy-experience"})
            experience = exp_el.get_text(strip=True) if exp_el else "Не указан"

            desc_el = soup.find(attrs={"data-qa": "vacancy-description"})
            description = desc_el.get_text(" ", strip=True) if desc_el else ""
            description = re.sub(r"\s+", " ", description).strip()

            skill_els = soup.find_all(attrs={"data-qa": "skills-element"})
            if not skill_els:
                skill_els = soup.find_all(attrs={"data-qa": "bloko-tag__text"})
            key_skills = [s.get_text(strip=True) for s in skill_els if s.get_text(strip=True)]

            if len(description) < 150:
                return None

            vacancy = VacancySchema(
                id=vac_id,
                search_query=query,
                title=title,
                company=company,
                url=url,
                description=description[:3500],
                key_skills=list(dict.fromkeys(key_skills))[:15],
                experience=experience,
            )
            return vacancy.model_dump()
        except Exception:
            return None

    async def run(self, queries: List[str], pages_per_query: int = 2, max_vacancies: int = 100) -> List[Dict[str, Any]]:
        results = []
        user_data_dir = Path("data/browser_profile")
        user_data_dir.mkdir(parents=True, exist_ok=True)

        async with async_playwright() as p:
            context = await p.chromium.launch_persistent_context(
                user_data_dir=str(user_data_dir),
                headless=False,
                args=["--disable-blink-features=AutomationControlled"],
                user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
                viewport={"width": 1280, "height": 900},
                locale="ru-RU",
            )
            page = context.pages[0] if context.pages else await context.new_page()

            url_to_query: Dict[str, str] = {}
            for query in queries:
                urls = await self.search_and_collect_urls(page, query, pages=pages_per_query)
                for u in urls:
                    if u not in url_to_query:
                        url_to_query[u] = query
                print(f"По ключу '{query}' найдено свежих вакансий: {len(urls)}")

            items_to_parse = list(url_to_query.items())[:max_vacancies]
            print(f"\nНачинаем парсинг карточек (всего {len(items_to_parse)} шт.)...")

            for idx, (url, query) in enumerate(items_to_parse, start=1):
                data = await self.parse_vacancy(page, url, query)
                if data:
                    results.append(data)
                if idx % 10 == 0 or idx == len(items_to_parse):
                    print(f"Обработано {idx}/{len(items_to_parse)} | Успешно сохранено: {len(results)}")

            await context.close()
        return results
    async def apply_to_vacancies(self, applications: List[Dict[str, str]]) -> List[str]:
        """Открывает каждую вакансию, нажимает 'Откликнуться', вставляет письмо и отправляет."""
        logs = []
        user_data_dir = Path("data/browser_profile")

        async with async_playwright() as p:
            context = await p.chromium.launch_persistent_context(
                user_data_dir=str(user_data_dir),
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

                try:

                    await page.goto(url, wait_until="domcontentloaded", timeout=20000)
                    await asyncio.sleep(2)

                    if await self.is_already_applied(page):
                     logs.append(f"⏭️ {idx}. {title}: уже откликались ранее (пропущено).")
                     continue
                    # 1. Ищем кнопку "Откликнуться"
                    apply_btn = page.locator('[data-qa="vacancy-response-link-top"], [data-qa="vacancy-response-link-bottom"]').first
                    if await apply_btn.count() == 0:
                        logs.append(f"⏭️ {idx}. {title}: кнопка отклика не найдена (возможно, вы уже откликались).")
                        continue

                    await apply_btn.click()
                    await asyncio.sleep(2)

                    # 2. Если открылось модальное окно — ищем поле для сопроводительного письма
                    letter_input = page.locator('textarea[data-qa="vacancy-response-popup-form-letter-input"], textarea[name="text"]').first
                    if await letter_input.count() == 0:
                        # Иногда поле скрыто под кнопкой "Добавить сопроводительное"
                        add_letter_btn = page.locator('[data-qa="vacancy-response-letter-toggle"]').first
                        if await add_letter_btn.count() > 0:
                            await add_letter_btn.click()
                            await asyncio.sleep(1)

                    if await letter_input.count() > 0:
                        await letter_input.fill(letter)
                        await asyncio.sleep(1)
                        submit_btn = page.locator('button[data-qa="vacancy-response-submit-popup"]').first
                        if await submit_btn.count() > 0:
                            await submit_btn.click()
                            logs.append(f"✅ {idx}. {title}: отклик с письмом успешно отправлен!")
                        else:
                            logs.append(f"⚠️ {idx}. {title}: заполнил письмо, но не нашел кнопку отправки (нужен тест/выбор резюме).")
                    else:
                        # Если у вакансии мгновенный отклик без модального окна, ищем форму письма после отклика
                        post_letter = page.locator('textarea[data-qa="vacancy-response-letter-text"]').first
                        if await post_letter.count() > 0:
                            await post_letter.fill(letter)
                            send_post = page.locator('button[data-qa="vacancy-response-letter-submit"]').first
                            if await send_post.count() > 0:
                                await send_post.click()
                        logs.append(f"✅ {idx}. {title}: отклик отправлен!")

                    # Обязательная антибан-пауза 4–6 секунд между откликами
                    await asyncio.sleep(5)

                except Exception as e:
                    logs.append(f"❌ {idx}. {title}: ошибка при отклике ({e})")

            await context.close()
        return logs
    
        async with async_playwright() as p:
            context = await p.chromium.launch_persistent_context(
                user_data_dir=str(user_data_dir),
                headless=False,
                args=["--disable-blink-features=AutomationControlled"],
                user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
                viewport={"width": 1280, "height": 900},
                locale="ru-RU",
            )
            page = context.pages[0] if context.pages else await context.new_page()

            url_to_query: Dict[str, str] = {}
            for query in queries:
                urls = await self.search_and_collect_urls(page, query, pages=pages_per_query)
                for u in urls:
                    if u not in url_to_query:
                        url_to_query[u] = query
                print(f"По ключу '{query}' найдено свежих вакансий: {len(urls)}")

            items_to_parse = list(url_to_query.items())[:max_vacancies]
            print(f"\nНачинаем парсинг карточек (всего {len(items_to_parse)} шт.)...")

            for idx, (url, query) in enumerate(items_to_parse, start=1):
                data = await self.parse_vacancy(page, url, query)
                if data:
                    results.append(data)
                if idx % 10 == 0 or idx == len(items_to_parse):
                    print(f"Обработано {idx}/{len(items_to_parse)} | Успешно сохранено: {len(results)}")

            await context.close()
        return results


async def main():
    queries = [
        "Python разработчик",
        "Machine Learning Engineer",
        "Data Scientist",
    ]
    scraper = HHPlaywrightScraper()
    vacancies = await scraper.run(queries=queries, pages_per_query=2, max_vacancies=100)

    output_path = Path("data/raw/hh_vacancies.jsonl")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        for item in vacancies:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"\nГотово! Спарсено {len(vacancies)} живых вакансий с HH.ru в {output_path.resolve()}")


if __name__ == "__main__":
    asyncio.run(main())