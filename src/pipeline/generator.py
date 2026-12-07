import json
import torch
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
from src.rag.retriever import ResumeRAG
from src.integrations.lark_client import LarkBaseClient

BASE_MODEL = "Qwen/Qwen2.5-7B-Instruct"
LORA_DIR = "models/qwen-cover-letter-lora"

class CoverLetterGenerator:
    """Единый конвейер: RAG по PDF-резюме -> QLoRA Qwen-2.5-7B -> запись в CRM Lark Base."""

    def __init__(self, resume_pdf: Path):
        print("1. Индексация резюме в RAG...")
        self.rag = ResumeRAG()
        self.rag.load_pdf_resume(resume_pdf)

        print("2. Загрузка Qwen-2.5-7B + обученного LoRA-адаптера на GPU...")
        self.tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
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
            dtype=torch.bfloat16,
            use_kernels=False,
        )
        self.model = PeftModel.from_pretrained(base_model, LORA_DIR)
        self.model.eval()
        self.lark = LarkBaseClient()

    def process_vacancy(self, title: str, company: str, url: str, skills: list[str], description: str, sync_to_lark: bool = True) -> str:
        query_text = f"{title}. Навыки: {', '.join(skills)}. {description[:600]}"
        matched_chunks = self.rag.retrieve_relevant_experience(query_text, top_k=3)
        profile_context = "\n---\n".join(matched_chunks)

        user_prompt = (
            f"Профиль кандидата:\n{profile_context}\n\n"
            f"Вакансия: {title} ({company})\n"
            f"Ключевые навыки: {', '.join(skills)}\n"
            f"Описание: {description[:1500]}"
        )

        messages = [
            {
                "role": "system",
                "content": (
                    "Напиши строго на русском языке короткое сопроводительное письмо для CEO (3–4 предложения, одним абзацем, без списков, без заголовков и без плейсхолдеров вроде [Имя CEO]). "
                    "Опирайся только на реальный опыт из профиля кандидата и завершай призывом на 15-минутный звонок."
                ),
            },
            {"role": "user", "content": user_prompt},
        ]

        prompt_text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(prompt_text, return_tensors="pt").to(self.model.device)

        with torch.no_grad():
         outputs = self.model.generate(
             **inputs,
             max_new_tokens=500,
             temperature=0.2,
             top_p=0.85,
             repetition_penalty=1.1,
             do_sample=True,
             pad_token_id=self.tokenizer.eos_token_id,
         )

        generated_tokens = outputs[0][inputs["input_ids"].shape[1]:]
        letter = self.tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()

        if sync_to_lark:
            lark_res = self.lark.add_vacancy_record(title, company, url, skills, letter)
            print(f"Статус записи в Lark Base: {lark_res.get('msg')}")

        return letter

if __name__ == "__main__":
    gen = CoverLetterGenerator(resume_pdf=Path("data/resume/test_resume.pdf"))
    letter = gen.process_vacancy(
        title="Senior Python / AI Engineer (RAG & LLM)",
        company="TechAI Lab",
        url="https://hh.ru",
        skills=["Python", "LangChain", "QLoRA", "FastAPI", "Qdrant"],
        description="Ищем инженера для разработки RAG-пайплайнов, интеграции векторных баз данных и дообучения открытых LLM под бизнес-задачи.",
        sync_to_lark=True,
    )
    print("\n=== Сгенерированное письмо ===\n")
    print(letter)