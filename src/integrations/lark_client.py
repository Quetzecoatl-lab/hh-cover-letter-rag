import os
import requests
from dotenv import load_dotenv

load_dotenv()

class LarkBaseClient:
    """Клиент для записи сгенерированных откликов в CRM Lark Base."""

    def __init__(self):
        self.app_id = os.getenv("LARK_APP_ID")
        self.app_secret = os.getenv("LARK_APP_SECRET")
        self.app_token = os.getenv("LARK_APP_TOKEN")
        self.table_id = os.getenv("LARK_TABLE_ID")
        self.base_url = "https://" + "open." + "larksuite.com" + "/open-apis"

    # def _get_tenant_token(self) -> str:
    #     url = f"{self.base_url}/auth/v3/tenant_access_token/internal"
    #     resp = requests.post(
    #         url,
    #         json={"app_id": self.app_id, "app_secret": self.app_secret},
    #         timeout=10,
    #     )
    #     data = resp.json()
    #     if data.get("code") != 0:
    #         raise RuntimeError(f"Ошибка авторизации Lark: {data}")
    #     return data["tenant_access_token"]

    def _get_tenant_token(self) -> str:
        url = f"{self.base_url}/auth/v3/tenant_access_token/internal"
        resp = requests.post(
            url,
            json={"app_id": self.app_id, "app_secret": self.app_secret},
            timeout=10,
        )
        print(f"Статус: {resp.status_code} | URL: {resp.url} | Ответ: {resp.text[:300]}")
        data = resp.json()
        if data.get("code") != 0:
            raise RuntimeError(f"Ошибка авторизации Lark: {data}")
        return data["tenant_access_token"]

    def add_vacancy_record(self, title: str, company: str, url: str, skills: list[str], cover_letter: str) -> dict:
        """Добавляет новую строку с вакансией и письмом в таблицу Lark Base."""
        token = self._get_tenant_token()
        endpoint = f"{self.base_url}/bitable/v1/apps/{self.app_token}/tables/{self.table_id}/records"
        headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json; charset=utf-8",
        }
        payload = {
            "fields": {
                "Вакансия": title,
                "Компания": company,
                "Ссылка": {"text": "Открыть на HH", "link": url},
                "Навыки": ", ".join(skills),
                "Сопроводительное письмо": cover_letter,
            }
        }
        resp = requests.post(endpoint, headers=headers, json=payload, timeout=10)
        return resp.json()

if __name__ == "__main__":
    client = LarkBaseClient()
    res = client.add_vacancy_record(
        title="Python / AI Engineer",
        company="Test Company",
        url="https://hh.ru",
        skills=["Python", "LangChain", "QLoRA"],
        cover_letter="Тестовое письмо из пайплайна.",
    )
    print("Ответ Lark API:", res)