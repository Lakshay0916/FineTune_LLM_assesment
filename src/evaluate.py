from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel, PeftConfig
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge_score import rouge_scorer

# -------------------------------
# Models
# -------------------------------
BASE_MODEL = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
FINE_TUNED_ADAPTER = "../models/final_model"   # contains LoRA adapter weights


# -------------------------------
# Load base model
# -------------------------------
def load_base_model():
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL)
    model.eval()
    return tokenizer, model


# -------------------------------
# Load fine-tuned PEFT/LoRA model
# ✅ FIX: use PeftModel, not AutoModelForCausalLM
# -------------------------------
def load_fine_tuned_model():
    config = PeftConfig.from_pretrained(FINE_TUNED_ADAPTER)
    tokenizer = AutoTokenizer.from_pretrained(FINE_TUNED_ADAPTER)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base = AutoModelForCausalLM.from_pretrained(config.base_model_name_or_path)
    model = PeftModel.from_pretrained(base, FINE_TUNED_ADAPTER)
    model.eval()
    return tokenizer, model


# -------------------------------
# Generate response
# -------------------------------
def generate(tokenizer, model, query):
    prompt = f"### Instruction:\n{query}\n\n### Response:\n"

    inputs = tokenizer(prompt, return_tensors="pt")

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

    return (
        tokenizer.decode(outputs[0], skip_special_tokens=True)
        .split("### Response:")[-1]
        .strip()
    )


# -------------------------------
# Evaluation Metrics
# -------------------------------
def evaluate(reference, prediction):
    smooth = SmoothingFunction().method1

    # BLEU
    bleu = sentence_bleu(
        [reference.split()],
        prediction.split(),
        smoothing_function=smooth,
    )

    # ROUGE
    scorer = rouge_scorer.RougeScorer(["rouge1", "rougeL"], use_stemmer=True)
    rouge_scores = scorer.score(reference, prediction)

    return {
        "bleu": bleu,
        "rouge1": rouge_scores["rouge1"].fmeasure,
        "rougeL": rouge_scores["rougeL"].fmeasure,
    }


# -------------------------------
# Human Evaluation
# -------------------------------
def get_human_score(model_name):
    print(f"\n📝 Rate {model_name} (1–5):")
    relevance    = int(input("  Relevance    : "))
    correctness  = int(input("  Correctness  : "))
    fluency      = int(input("  Fluency      : "))
    completeness = int(input("  Completeness : "))

    return {
        "relevance": relevance,
        "correctness": correctness,
        "fluency": fluency,
        "completeness": completeness,
    }


# -------------------------------
# Average Scores
# -------------------------------
def average_scores(scores):
    return {
        "BLEU":   round(sum(s["bleu"]   for s in scores) / len(scores), 4),
        "ROUGE-1": round(sum(s["rouge1"] for s in scores) / len(scores), 4),
        "ROUGE-L": round(sum(s["rougeL"] for s in scores) / len(scores), 4),
    }


def average_human_scores(scores):
    return {
        "Relevance":    round(sum(s["relevance"]    for s in scores) / len(scores), 2),
        "Correctness":  round(sum(s["correctness"]  for s in scores) / len(scores), 2),
        "Fluency":      round(sum(s["fluency"]      for s in scores) / len(scores), 2),
        "Completeness": round(sum(s["completeness"] for s in scores) / len(scores), 2),
    }


# -------------------------------
# Main Function
# -------------------------------
def main():
    print("Loading base model...")
    base_tokenizer, base_model = load_base_model()

    print("Loading fine-tuned model (LoRA adapter)...")
    ft_tokenizer, ft_model = load_fine_tuned_model()

    # Ground truth test set
    test_data = [
        {
            "question": "What are symptoms of diabetes?",
            "reference": "Common symptoms include increased thirst, frequent urination, fatigue, and blurred vision.",
        },
        {
            "question": "What is high blood pressure?",
            "reference": "High blood pressure is a condition where the force of blood against artery walls is consistently too high.",
        },
        {
            "question": "How to treat a headache?",
            "reference": "Treatment includes rest, hydration, and over-the-counter pain relievers.",
        },
    ]

    base_scores       = []
    ft_scores         = []
    base_human_scores = []
    ft_human_scores   = []

    for item in test_data:
        q   = item["question"]
        ref = item["reference"]

        print("\n" + "=" * 60)
        print("QUESTION:", q)

        base_ans = generate(base_tokenizer, base_model, q)
        ft_ans   = generate(ft_tokenizer,   ft_model,   q)

        print("\n🔹 Base Model Answer:\n", base_ans)
        print("\n🔸 Fine-Tuned Model Answer:\n", ft_ans)

        # Automatic evaluation
        base_scores.append(evaluate(ref, base_ans))
        ft_scores.append(evaluate(ref, ft_ans))

        # Human evaluation
        print("\n🔹 Rate Base Model:")
        base_human_scores.append(get_human_score("Base Model"))

        print("\n🔸 Rate Fine-Tuned Model:")
        ft_human_scores.append(get_human_score("Fine-Tuned Model"))

    # Final Results
    print("\n" + "=" * 60)
    print("📊 AUTOMATIC METRICS")
    print("\n🔹 Base Model:      ", average_scores(base_scores))
    print("🔸 Fine-Tuned Model:", average_scores(ft_scores))

    print("\n" + "=" * 60)
    print("🧠 HUMAN EVALUATION RESULTS")
    print("\n🔹 Base Model:      ", average_human_scores(base_human_scores))
    print("🔸 Fine-Tuned Model:", average_human_scores(ft_human_scores))


# -------------------------------
# Run
# -------------------------------
if __name__ == "__main__":
    main()
