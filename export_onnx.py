"""Ekspor satu checkpoint XLM-RoBERTa untuk inferensi CPU hemat memori."""
import argparse
import tempfile
from pathlib import Path

import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoModelForSequenceClassification, AutoTokenizer



class Logits(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask):
        return self.model(input_ids=input_ids, attention_mask=attention_mask).logits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="Folder checkpoint asli atau model ID Hugging Face")
    parser.add_argument("output", type=Path, help="Folder tujuan yang kosong")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    if any(args.output.iterdir()):
        parser.error("Gunakan folder output kosong agar file dua model tidak tercampur.")
    tokenizer = AutoTokenizer.from_pretrained(args.source)
    model = AutoModelForSequenceClassification.from_pretrained(args.source, attn_implementation="eager").eval()
    sample = tokenizer(["Contoh komentar video"], return_tensors="pt")
    with tempfile.TemporaryDirectory(dir=args.output) as tmp:
        fp32 = Path(tmp) / "model.onnx"
        axes = {name: {0: "batch", 1: "sequence"} for name in ("input_ids", "attention_mask")}
        axes["logits"] = {0: "batch"}
        torch.onnx.export(Logits(model).eval(), (sample.input_ids, sample.attention_mask),
                          str(fp32), input_names=["input_ids", "attention_mask"], output_names=["logits"],
                          dynamic_axes=axes, opset_version=17, dynamo=False)
        del model
        quantize_dynamic(str(fp32), str(args.output / "model_int8.onnx"),
                         weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul", "Gather"])
    tokenizer.save_pretrained(args.output)
    from transformers import AutoConfig
    AutoConfig.from_pretrained(args.source).save_pretrained(args.output)
    print(f"Ekspor selesai: {args.output}")


if __name__ == "__main__":
    main()
