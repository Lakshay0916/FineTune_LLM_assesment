from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel, PeftConfig

FINE_TUNED_ADAPTER = "../models/final_model"

# ✅ Load LoRA adapter on top of base model
print("Loading model...")
config    = PeftConfig.from_pretrained(FINE_TUNED_ADAPTER)
tokenizer = AutoTokenizer.from_pretrained(FINE_TUNED_ADAPTER)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

base_model = AutoModelForCausalLM.from_pretrained(config.base_model_name_or_path)
model      = PeftModel.from_pretrained(base_model, FINE_TUNED_ADAPTER)
model.eval()
print("✅ Model loaded.\n")


def chat():
    print("Medical Chatbot (type 'exit' to quit)\n")

    while True:
        query = input("You: ")

        if query.lower() == "exit":
            break

        prompt = f"### Instruction:\n{query}\n\n### Response:\n"

        inputs  = tokenizer(prompt, return_tensors="pt")

        outputs = model.generate(
            **inputs,
            max_new_tokens=120,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            repetition_penalty=1.3,
            no_repeat_ngram_size=3,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        print("\nBot:", response.split("### Response:")[-1].strip(), "\n")


if __name__ == "__main__":
    chat()