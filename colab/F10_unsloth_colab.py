"""
Script de referencia para Google Colab + Unsloth (F10).

Uso recomendado en Colab:
1) Montar Drive / clonar repo.
2) Instalar dependencias de entrenamiento.
3) Generar JSONL con src.ml.build_training_dataset.
4) Ejecutar este script ajustando MODEL_NAME y OUTPUT_DIR.
"""

from __future__ import annotations

import json
from pathlib import Path

from datasets import load_dataset
from transformers import TrainingArguments

from unsloth import FastLanguageModel
from unsloth.chat_templates import get_chat_template
from trl import SFTTrainer


MODEL_NAME = "unsloth/Llama-3.1-8B-bnb-4bit"
MAX_SEQ_LENGTH = 2048
OUTPUT_DIR = "./wooladvisor-f10-unsloth"
TRAIN_JSONL = "./data/output/sft_signal_train.jsonl"
VALID_JSONL = "./data/output/sft_signal_valid.jsonl"


def _format_example(example: dict) -> dict:
    prompt = (
        "### Instruction\n"
        f"{example['instruction']}\n\n"
        "### Input\n"
        f"{example['input']}\n\n"
        "### Response\n"
        f"{example['output']}"
    )
    return {"text": prompt}


def main() -> None:
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=MODEL_NAME,
        max_seq_length=MAX_SEQ_LENGTH,
        dtype=None,
        load_in_4bit=True,
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r=16,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_alpha=16,
        lora_dropout=0.0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=42,
        use_rslora=False,
    )

    tokenizer = get_chat_template(tokenizer, chat_template="llama-3.1")

    train_ds = load_dataset("json", data_files=TRAIN_JSONL, split="train")
    valid_ds = load_dataset("json", data_files=VALID_JSONL, split="train")
    train_ds = train_ds.map(_format_example)
    valid_ds = valid_ds.map(_format_example)

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_ds,
        eval_dataset=valid_ds,
        dataset_text_field="text",
        max_seq_length=MAX_SEQ_LENGTH,
        packing=False,
        args=TrainingArguments(
            output_dir=OUTPUT_DIR,
            per_device_train_batch_size=2,
            gradient_accumulation_steps=4,
            warmup_steps=20,
            max_steps=300,
            learning_rate=2e-4,
            fp16=True,
            logging_steps=10,
            optim="adamw_8bit",
            weight_decay=0.01,
            lr_scheduler_type="linear",
            seed=42,
            evaluation_strategy="steps",
            eval_steps=50,
            save_steps=100,
            save_total_limit=2,
        ),
    )

    trainer.train()
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)

    meta = {
        "model_name": MODEL_NAME,
        "output_dir": OUTPUT_DIR,
        "train_jsonl": TRAIN_JSONL,
        "valid_jsonl": VALID_JSONL,
    }
    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
    (Path(OUTPUT_DIR) / "f10_training_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Entrenamiento F10 completado. Modelo en {OUTPUT_DIR}")


if __name__ == "__main__":
    main()

