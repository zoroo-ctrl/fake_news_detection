"""Natural language inference: does a source sentence support or contradict a claim?"""
from __future__ import annotations

MODEL_NAME = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"


class NLIModel:
    def __init__(self, model_name: str = MODEL_NAME):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).eval()
        self.labels = [self.model.config.id2label[i].lower() for i in range(self.model.config.num_labels)]

    def predict(self, premises: list[str], claim: str) -> list[dict[str, float]]:
        """For each premise: {"entailment": p, "neutral": p, "contradiction": p}."""
        enc = self.tokenizer(premises, [claim] * len(premises), return_tensors="pt",
                             padding=True, truncation=True, max_length=512)
        with self.torch.no_grad():
            probs = self.model(**enc).logits.softmax(dim=-1).tolist()
        return [dict(zip(self.labels, p)) for p in probs]
