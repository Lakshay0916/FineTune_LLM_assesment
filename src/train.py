from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    DataCollatorForSeq2Seq,
)
from peft import LoraConfig, get_peft_model

# Lightweight model for Mac
MODEL_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"


def main():
    # Load CSV dataset
    dataset = load_dataset("csv", data_files="../data/medquad.csv")["train"]

    # Remove null values
    dataset = dataset.filter(lambda x: x["question"] and x["answer"])

    # Limit dataset (for assignment)
    dataset = dataset.select(range(800))

    # Load tokenizer & model
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    # Ensure pad token is set (TinyLlama uses eos as pad by default)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
    model.config.use_cache = False  # Required for gradient checkpointing compatibility

    # ✅ FIX 5: Expand LoRA to all attention projection modules
    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],  # was: only q, v
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # Format dataset into instruction style
    def format_example(example):
        return {
            "text": (
                f"### Instruction:\n{example['question']}\n\n"
                f"### Response:\n{example['answer']}"
            )
        }

    dataset = dataset.map(format_example)

    # ✅ FIX 1 & 2: Mask instruction tokens AND padding tokens in labels
    def tokenize(example):
        # Build the prompt prefix (instruction only) to find its length
        prompt = f"### Instruction:\n{example['question']}\n\n### Response:\n"
        prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        prompt_len = len(prompt_ids)

        # Tokenize the full text (instruction + response)
        tokenized = tokenizer(
            example["text"],
            truncation=True,
            max_length=256,
            padding=False,           # ✅ FIX 3: use dynamic padding via DataCollator
        )

        input_ids = tokenized["input_ids"]

        # ✅ FIX 1: Mask instruction prefix tokens → model only learns the response
        # ✅ FIX 2: Padding tokens are NOT included because padding=False here;
        #           DataCollatorForSeq2Seq will pad and automatically set label=-100 for pads
        labels = [-100] * prompt_len + input_ids[prompt_len:]

        # Safety: truncate labels to same length as input_ids
        labels = labels[: len(input_ids)]

        tokenized["labels"] = labels
        return tokenized

    dataset = dataset.map(tokenize, batched=False)

    # Remove unused columns
    dataset = dataset.remove_columns(["question", "answer", "source", "focus_area", "text"])

    # ✅ FIX 3: DataCollatorForSeq2Seq pads dynamically and masks padding in labels
    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        padding=True,
        label_pad_token_id=-100,   # padding positions in labels get -100 (ignored by loss)
    )

    # ✅ FIX 4: Proper LR + cosine schedule + warmup for LoRA fine-tuning
    training_args = TrainingArguments(
        output_dir="../models",
        per_device_train_batch_size=1,
        num_train_epochs=2,
        learning_rate=2e-4,                  # was: default 5e-5 (too high, diverges)
        lr_scheduler_type="cosine",          # smooth decay over training
        warmup_ratio=0.03,                   # 3% warmup steps before full LR
        logging_steps=10,
        save_steps=100,
        report_to="none",
        fp16=False,                          # Mac MPS doesn't support fp16 well
    )

    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=data_collator,         # ✅ FIX 3: pass the proper collator
    )

    # Train
    trainer.train()

    # Save fine-tuned model
    model.save_pretrained("../models/final_model")
    tokenizer.save_pretrained("../models/final_model")
    print("\n✅ Fine-tuned model saved to ../models/final_model")


if __name__ == "__main__":
    main()