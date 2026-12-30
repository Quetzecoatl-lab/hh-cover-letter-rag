import torch
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
from src.rag.retriever import ResumeRAG
from src.integrations.lark_client import LarkBaseClient

BASE_MODEL = "Qwen/Qwen2.5-7B-Instruct"
LORA_DIR = "models/qwen-cover-letter-lora"
SYSTEM_PROMPT = (
    "Напиши строго на русском языке короткое персонализированное сопроводительное письмо (3–4 предложения, "
    "одним абзацем, без списков, без заголовков и без плейсхолдеров вроде [Имя]). "
    "Опирайся ИСКЛЮЧИТЕЛЬНО на реальные факты, цифры и стек из профиля кандидата — категорически запрещено "
    "выдумывать опыт в новых отраслях или приписывать кандидату задачи из текста вакансии, которых нет в его резюме. "
    "Заверши письмо естественным предложением обсудить задачи и релевантный опыт на коротком созвоне."
)


class CoverLetterGenerator:
    """Единый конвейер: RAG по PDF-резюме -> QLoRA Qwen-2.5-7B -> запись в CRM Lark Base."""

    def __init__(self, resume_pdf: Path):
        print("1. Индексация резюме в RAG...")
        self.rag = ResumeRAG()
        self.rag.load_pdf_resume(resume_pdf)

        print("2. Загрузка Qwen-2.5-7B + обученного LoRA-адаптера на GPU...")
        self.tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
        # Левый паддинг обязателен для быстрой батчевой генерации
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        base_model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL,
            quantization_config=bnb_config,
            device_map="auto",
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            use_kernels=False,
        )
        self.model = PeftModel.from_pretrained(base_model, LORA_DIR)
        self.model.eval()
        self.lark = LarkBaseClient()

    def _build_prompt(
        self,
        title: str,
        company: str,
        skills: list[str],
        description: str,
        matched_chunks: list[str] | None = None,
    ) -> str:
        if not matched_chunks:
            query_text = f"{title}. Навыки: {', '.join(skills)}. {description[:600]}"
            matched_chunks = self.rag.retrieve_relevant_experience(query_text, top_k=3)

        profile_context = "\n---\n".join(matched_chunks)

        user_prompt = (
            f"Профиль кандидата:\n{profile_context}\n\n"
            f"Вакансия: {title} ({company})\n"
            f"Ключевые навыки: {', '.join(skills)}\n"
            f"Описание: {description[:1400]}"
        )
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]
        return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def process_vacancy(
        self,
        title: str,
        company: str,
        url: str,
        skills: list[str],
        description: str,
        sync_to_lark: bool = True,
        matched_chunks: list[str] | None = None,
    ) -> str:
        """Одиночная генерация (оставлена для обратной совместимости)."""
        results = self.process_vacancies_batch(
            [
                {
                    "title": title,
                    "company": company,
                    "url": url,
                    "key_skills": skills,
                    "description": description,
                    "matched_chunks": matched_chunks,
                }
            ],
            sync_to_lark=sync_to_lark,
        )
        return results[0]

    def process_vacancies_batch(self, vacancies_batch: list[dict], sync_to_lark: bool = True) -> list[str]:
        """Ускоренная генерация сразу для пачки вакансий за один прогон GPU."""
        if not vacancies_batch:
            return []

        prompts = [
            self._build_prompt(
                v["title"],
                v["company"],
                v.get("key_skills", []),
                v.get("description", ""),
                matched_chunks=v.get("matched_chunks"),
            )
            for v in vacancies_batch
        ]

        inputs = self.tokenizer(prompts, return_tensors="pt", padding=True).to(self.model.device)
        input_length = inputs["input_ids"].shape[1]

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=220,
                do_sample=True,
                temperature=0.35,
                top_p=0.9,
                repetition_penalty=1.12,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

        letters = []
        for idx, vac in enumerate(vacancies_batch):
            generated_tokens = outputs[idx][input_length:]
            letter = self.tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()

            # Гарантированно добавляем «Здравствуйте.» с переносом строки без дублей
            if letter.lower().startswith("здравствуйте"):
                letter = letter.lstrip()
            elif letter.lower().startswith("добрый день"):
                # Заменяем «Добрый день! / Добрый день,» на стандартное «Здравствуйте.»
                parts = letter.split(" ", 2)
                rest = parts[2].lstrip(" !,.\n") if len(parts) > 2 else ""
                letter = f"Здравствуйте.\n\n{rest}" if rest else "Здравствуйте."
            else:
                letter = f"Здравствуйте.\n\n{letter}"

            letters.append(letter)

            if sync_to_lark:
                res = self.lark.add_vacancy_record(
                    vac["title"],
                    vac["company"],
                    vac["url"],
                    vac.get("key_skills", []),
                    letter,
                    status="Ожидает отклика",
                )
                vac["lark_record_id"] = res.get("record_id")
                
        return letters