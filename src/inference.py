from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_PATH = "../models/final_model"

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForCausalLM.from_pretrained(MODEL_PATH)

def chat():
    print("Medical Chatbot (type 'exit' to quit)\n")

    while True:
        query = input("You: ")

        if query.lower() == "exit":
            break

        prompt = f"""### Instruction:
{query}

### Response:
"""

        inputs = tokenizer(prompt, return_tensors="pt")

        outputs = model.generate(
            **inputs,
            max_new_tokens=120,
            do_sample=True,
            temperature=0.7
        )

        response = tokenizer.decode(outputs[0], skip_special_tokens=True)

        print("\nBot:", response.split("### Response:")[-1].strip(), "\n")

if __name__ == "__main__":
    chat()