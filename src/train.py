from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments
from peft import LoraConfig, get_peft_model

#  Lightweight model for Mac
MODEL_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

def main():
    #  Load CSV dataset
    dataset = load_dataset("csv", data_files="../data/medquad.csv")["train"]

    #  Remove null values
    dataset = dataset.filter(lambda x: x["question"] and x["answer"])

    #  Limit dataset (for assignment)
    dataset = dataset.select(range(800))

    # Load tokenizer & model
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)

    #  Apply LoRA
    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=0.05,
        bias="none"
    )
    model = get_peft_model(model, lora_config)

    #  Format dataset into instruction style
    def format(example):
        return {
            "text": f"""### Instruction:
{example['question']}

### Response:
{example['answer']}"""
        }

    dataset = dataset.map(format)

    #  Tokenization + FIX (add labels)
    def tokenize(example):
        tokenized = tokenizer(
            example["text"],
            truncation=True,
            padding="max_length",
            max_length=256
        )
        tokenized["labels"] = tokenized["input_ids"].copy()  # 🔥 IMPORTANT FIX
        return tokenized

    dataset = dataset.map(tokenize, batched=True)

    #  Remove unused columns
    dataset = dataset.remove_columns(["question", "answer", "source", "focus_area", "text"])

    #  Training config (Mac-friendly)
    training_args = TrainingArguments(
        output_dir="../models",
        per_device_train_batch_size=1,
        num_train_epochs=2,
        logging_steps=10,
        save_steps=100,
        report_to="none"
    )

    #  Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset
    )

    #  Train
    trainer.train()

    #  Save model
    model.save_pretrained("../models/final_model")
    tokenizer.save_pretrained("../models/final_model")

if __name__ == "__main__":
    main()