import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

class Generator:
    def __init__(self, model_name="google/flan-t5-base"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(self.device)

    def generate(self, question, context):
        prompt = f"""
Answer the question strictly using the context provided.
If the answer is not in the context, say: Not found.

Context:
{context}

Question:
{question}
"""
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)

        outputs = self.model.generate(
            **inputs,
            max_new_tokens=100,
            do_sample=False
        )

        return self.tokenizer.decode(outputs[0], skip_special_tokens=True)
