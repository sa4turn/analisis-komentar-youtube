"""Inferensi ONNX CPU tanpa memuat PyTorch ke memori server."""
from pathlib import Path
import json
from threading import Lock

import numpy as np
import onnxruntime as ort
from huggingface_hub import snapshot_download
from tokenizers import Tokenizer

from model_labels import labels_for


class OnnxModel:
    def __init__(self, source, token=None, revision=None):
        files = ["model_int8.onnx", "config.json", "tokenizer.json"]
        folder = Path(source)
        if not folder.is_dir():
            folder = Path(snapshot_download(source, allow_patterns=files, token=token, revision=revision))
        if any(not (folder / name).is_file() for name in files):
            raise ValueError("Folder ONNX perlu model_int8.onnx, config.json, dan tokenizer.json.")
        config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        self.labels = labels_for(config["model_type"], config["id2label"])
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tokenizer.enable_padding(pad_id=config["pad_token_id"], pad_token="<pad>")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(folder / "model_int8.onnx"), opts,
                                            providers=["CPUExecutionProvider"])
        self.lock = Lock()

    def predict(self, texts, max_length):
        with self.lock:
            self.tokenizer.enable_truncation(max_length=max_length)
            enc = self.tokenizer.encode_batch(texts)
            inputs = {"input_ids": np.asarray([e.ids for e in enc], dtype=np.int64),
                      "attention_mask": np.asarray([e.attention_mask for e in enc], dtype=np.int64)}
            logits = self.session.run(["logits"], inputs)[0]
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        return [self.labels[i] for i in probs.argmax(axis=1)], probs.max(axis=1).tolist()
