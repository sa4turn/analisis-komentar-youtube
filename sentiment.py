from threading import Lock

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from model_labels import labels_for


class SentimentModel:
    def __init__(self, source, token=None, revision=None):
        options = {"token": token, "revision": revision}
        self.tokenizer = AutoTokenizer.from_pretrained(source, **options)
        self.model = AutoModelForSequenceClassification.from_pretrained(source, **options).eval()
        config = self.model.config
        self.labels = labels_for(config.model_type, config.id2label)
        self.lock = Lock()

    @torch.inference_mode()
    def predict(self, texts, max_length):
        with self.lock:
            inputs = self.tokenizer(texts, return_tensors="pt", padding=True,
                                    truncation=True, max_length=max_length)
            probabilities = self.model(**inputs).logits.softmax(dim=-1)
            scores, classes = probabilities.max(dim=-1)
        return [self.labels[i] for i in classes.tolist()], scores.tolist()
