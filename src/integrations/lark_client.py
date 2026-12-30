import os
import time
import requests
from dotenv import load_dotenv

load_dotenv()

class LarkBaseClient:
    """Клиент для записи и обновления статусов откликов в CRM Lark Base."""

    def __init__(self):
        self.app_id = os.getenv("LARK_APP_ID")
        self.app_secret = os.getenv("LARK_APP_SECRET")
        self.app_token = os.getenv("LARK_APP_TOKEN")
        self.table_id = os.getenv("LARK_TABLE_ID")
        self.base_url = "https://open." + "larksuite.com" + "/open-apis"

        self._token: str | None = None
        self._token_expires_at: float = 0

    def is_configured(self) -> bool:
        """Проверяет, заданы ли все ключи для интеграции с Lark."""
        return all([self.app_id, self.app_secret, self.app_token, self.table_id])

    def _request_with_retry(self, method: str, url: str, retries: int = 3, **kwargs) -> dict:
        """Выполняет HTTP-запрос с повторами при временных ошибках сервера (5xx) и проверкой JSON."""
        for attempt in range(retries):
            try:
                resp = requests.request(method, url, timeout=10, **kwargs)

                if resp.status_code in (500, 502, 503, 504):
                    if attempt < retries - 1:
                        time.sleep(2 ** attempt)
                        continue
                    raise RuntimeError(f"Сервер Lark временно недоступен (HTTP {resp.status_code})")

                resp.raise_for_status()

                try:
                    return resp.json()
                except requests.exceptions.JSONDecodeError as e:
                    raise RuntimeError(f"Lark вернул не JSON (HTTP {resp.status_code}): {resp.text[:200]}") from e

            except requests.exceptions.RequestException as e:
                if attempt == retries - 1:
                    raise RuntimeError(f"Сетевая ошибка при обращении к Lark API: {e}") from e
                time.sleep(2 ** attempt)

        raise RuntimeError("Превышено количество попыток запроса к Lark API")

    def _get_tenant_token(self) -> str:
        """Получает или возвращает кэшированный tenant_access_token."""
        if self._token and time.time() < self._token_expires_at - 300:
            return self._token

        url = f"{self.base_url}/auth/v3/tenant_access_token/internal"
        data = self._request_with_retry(
            "POST",
            url,
            json={"app_id": self.app_id, "app_secret": self.app_secret},
        )

        if data.get("code") != 0:
            raise RuntimeError(f"Ошибка авторизации Lark: {data}")

        self._token = data["tenant_access_token"]
        self._token_expires_at = time.time() + data.get("expire", 7200)
        return self._token

    @staticmethod
    def _clean_status(status: str) -> str:
        """Убирает эмодзи из статуса таблицы для аккуратной записи в Single Select / Text в Lark."""
        mapping = {
            "⏳ Ожидает отклика": "Ожидает отклика",
            "✅ Отправлено": "Отправлено",
            "✅ Отправлено ранее": "Отправлено ранее",
            "⚠️ Не отправлено (нужна анкета)": "Нужна анкета",
            "⚠️ Не отправлено (нужна анкета/выбор)": "Нужна анкета",
            "❌ Не отправлено (нет кнопки)": "Ошибка",
            "❌ Не отправлено (ошибка)": "Ошибка",
        }
        return mapping.get(status, status.lstrip("⏳✅⚠️❌ ").strip())

    def add_vacancy_record(
        self,
        title: str,
        company: str,
        url: str,
        skills: list[str],
        cover_letter: str,
        status: str = "Ожидает отклика",
    ) -> dict:
        """Добавляет новую строку в Lark Base и возвращает её record_id."""
        if not self.is_configured():
            return {"status": "skipped", "reason": "Lark credentials not set"}

        try:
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
                    "Статус": self._clean_status(status),
                }
            }

            data = self._request_with_retry("POST", endpoint, headers=headers, json=payload)
            if data.get("code") != 0:
                print(f"[Warning] Ошибка записи в Lark Base: {data}")
                return {"status": "error", "detail": data}

            record_id = data.get("data", {}).get("record", {}).get("record_id")
            return {"status": "success", "record_id": record_id, "data": data}
        except Exception as e:
            print(f"[Warning] Не удалось отправить запись в Lark Base (продолжаем работу): {e}")
            return {"status": "error", "reason": str(e)}

    def update_vacancy_status(self, record_id: str, status: str) -> dict:
        """Обновляет колонку 'Статус' существующей записи в Lark Base по её record_id."""
        if not self.is_configured() or not record_id:
            return {"status": "skipped", "reason": "Not configured or missing record_id"}

        try:
            token = self._get_tenant_token()
            endpoint = f"{self.base_url}/bitable/v1/apps/{self.app_token}/tables/{self.table_id}/records/{record_id}"
            headers = {
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json; charset=utf-8",
            }
            payload = {
                "fields": {
                    "Статус": self._clean_status(status),
                }
            }

            data = self._request_with_retry("PUT", endpoint, headers=headers, json=payload)
            if data.get("code") != 0:
                print(f"[Warning] Ошибка обновления статуса в Lark Base ({record_id}): {data}")
                return {"status": "error", "detail": data}

            return {"status": "success", "data": data}
        except Exception as e:
            print(f"[Warning] Не удалось обновить статус в Lark Base ({record_id}): {e}")
            return {"status": "error", "reason": str(e)}