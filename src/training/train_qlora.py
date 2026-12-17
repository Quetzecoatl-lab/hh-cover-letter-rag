import torch
from pathlib import Path
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from peft import LoraConfig, prepare_model_for_kbit_training
from trl import SFTTrainer, SFTConfig

BASE_MODEL = "Qwen/Qwen2.5-7B-Instruct"
OUTPUT_DIR = "models/qwen-cover-letter-lora"

def format_chat_example(example: dict, tokenizer) -> dict:
    """Форматирует пару (инструкция + вакансия/резюме -> письмо) в чат-шаблон Qwen."""
    messages = [
        {"role": "system", "content": example["instruction"]},
        {"role": "user", "content": example["input"]},
        {"role": "assistant", "content": example["output"]},
    ]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    return {"text": text}

def main():
    # train_path = Path("data/processed/train.jsonl") старые данные
    # val_path = Path("data/processed/val.jsonl")
    train_path = Path("data/dataset/train.jsonl")
    val_path = Path("data/dataset/val.jsonl")
    if not train_path.exists():
        raise FileNotFoundError(f"Не найден файл датасета: {train_path.resolve()}")

    print(f"Загрузка токенизатора и модели {BASE_MODEL} в 4-bit (NF4)...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Конфигурация 4-битного квантования под 12 ГБ VRAM (RTX 3080 Ti)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        quantization_config=bnb_config,
        device_map="auto",
        dtype=torch.bfloat16,
        use_kernels=False,
    )
    model = prepare_model_for_kbit_training(model)

    # Настройка LoRA-адаптеров на линейные слои внимания и MLP
    peft_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )

    dataset = load_dataset("json", data_files={"train": str(train_path), "validation": str(val_path)})
    dataset = dataset.map(lambda ex: format_chat_example(ex, tokenizer))

    training_args = SFTConfig(
        
        output_dir=OUTPUT_DIR,
        num_train_epochs=3,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,  
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_steps=10,
        logging_steps=5,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True, 
        bf16=True,
        metric_for_best_model="eval_loss",
        gradient_checkpointing=True,
        max_length=1024,
        dataset_text_field="text",
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        peft_config=peft_config,
        args=training_args,
        processing_class=tokenizer,
    )

    print("Старт QLoRA-обучения на RTX 3080 Ti...")
    trainer.train()

    trainer.model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"\nОбучение завершено! LoRA-адаптер сохранен в: {Path(OUTPUT_DIR).resolve()}")

if __name__ == "__main__":
    main()