SENTIMENTS = ("Negatif", "Netral", "Positif")
NAMES = dict(zip(("negative", "neutral", "positive"), SENTIMENTS))


def labels_for(model_type, id2label):
    if model_type != "xlm-roberta" or len(id2label) != 3:
        raise ValueError("Checkpoint perlu XLM-RoBERTa klasifikasi sentimen tiga kelas.")
    labels = []
    for i in range(3):
        name = str(id2label.get(i, id2label.get(str(i), ""))).lower()
        if name == f"label_{i}":
            labels.append(SENTIMENTS[i])
        elif name in NAMES:
            labels.append(NAMES[name])
        else:
            raise ValueError("Pemetaan label checkpoint berbeda dari label proyek.")
    if len(set(labels)) != 3:
        raise ValueError("Periksa id2label pada config.json checkpoint.")
    return labels
