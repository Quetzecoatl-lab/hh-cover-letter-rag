import threading
import time
import streamlit as st


class WebStageTimer:
    """Живой таймер этапа для Streamlit: тикает в фоне и фиксирует итог по завершении."""

    def __init__(self, title: str):
        self.title = title
        self.status = "Подготовка..."
        self.start_ts = 0.0
        self.elapsed = 0.0
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._box = st.empty()

    @staticmethod
    def fmt(sec: float) -> str:
        m, s = divmod(sec, 60)
        if m >= 1:
            return f"{int(m)} мин {s:04.1f} сек"
        return f"{s:.1f} сек"

    def set_status(self, text: str) -> None:
        """Обновляет текстовое сообщение о том, что сейчас происходит."""
        self.status = text

    def _run_clock(self) -> None:
        # Подключаем контекст Streamlit к фоновому потоку
        from streamlit.runtime.scriptrunner import add_script_run_ctx, get_script_run_ctx
        ctx = get_script_run_ctx()
        if ctx:
            add_script_run_ctx(threading.current_thread(), ctx)

        while not self._stop_event.is_set():
            self.elapsed = time.perf_counter() - self.start_ts
            self._box.info(
                f"⏱ **{self.title}** — `{self.fmt(self.elapsed)}`\n\n"
                f"**Сейчас:** {self.status}"
            )
            time.sleep(0.15)

    def __enter__(self) -> "WebStageTimer":
        self.start_ts = time.perf_counter()
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run_clock, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=1.0)
        self.elapsed = time.perf_counter() - self.start_ts

        if exc_type is None:
            self._box.success(
                f"✅ **{self.title}** — завершено за **{self.fmt(self.elapsed)}**"
            )
        else:
            self._box.error(
                f"❌ **{self.title}** — остановлено с ошибкой на **{self.fmt(self.elapsed)}**"
            )