from transformers import AutoTokenizer, AutoModelForCausalLM

# Base model
BASE_MODEL = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

# Fine-tuned model
FINE_TUNED_MODEL = "../models/final_model"

def load_model(path):
    tokenizer = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path)
    return tokenizer, model

def generate(tokenizer, model, query):
    prompt = f"""### Instruction:
{query}

### Response:
"""

    inputs = tokenizer(prompt, return_tensors="pt")

    outputs = model.generate(
        **inputs,
        max_new_tokens=150,
        do_sample=False
    )

    return tokenizer.decode(outputs[0], skip_special_tokens=True).split("### Response:")[-1].strip()

def main():
    base_tokenizer, base_model = load_model(BASE_MODEL)
    ft_tokenizer, ft_model = load_model(FINE_TUNED_MODEL)

    test_questions = [
        "What are symptoms of diabetes?",
        "What is high blood pressure?",
        "How to treat a headache?"
    ]

    for q in test_questions:
        print("\n" + "="*60)
        print("QUESTION:", q)

        base_ans = generate(base_tokenizer, base_model, q)
        ft_ans = generate(ft_tokenizer, ft_model, q)

        print("\n🔹 Base Model Answer:\n", base_ans)
        print("\n🔹 Fine-Tuned Model Answer:\n", ft_ans)

if __name__ == "__main__":
    main()