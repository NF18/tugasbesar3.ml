import re
from pathlib import Path

import torch
from torch import nn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "model_spam.pth"
DEVICE = torch.device("cpu")

def tokenize(text: str):
    text = str(text).lower()
    text = re.sub(r"^subject\\s*:", " ", text)
    return re.findall(r"[a-z]+", text)

class SpamNet(nn.Module):
    def __init__(self, vocab_size, embed_dim=64):
        super().__init__()
        self.embedding = nn.EmbeddingBag(vocab_size, embed_dim, mode="mean")
        self.dropout = nn.Dropout(0.25)
        self.fc = nn.Linear(embed_dim, 2)

    def forward(self, token_ids, offsets):
        x = self.embedding(token_ids, offsets)
        x = self.dropout(x)
        return self.fc(x)

if not MODEL_PATH.exists():
    raise RuntimeError(f"File model tidak ditemukan: {MODEL_PATH}")

checkpoint = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False)
vocab = checkpoint["vocab"]
model = SpamNet(checkpoint["vocab_size"], checkpoint["embed_dim"])
model.load_state_dict(checkpoint["model_state_dict"])
model.to(DEVICE)
model.eval()

app = FastAPI(title="Klasifikasi Email Spam")

class EmailInput(BaseModel):
    text: str

def encode(text: str):
    tokens = tokenize(text)
    ids = [vocab.get(token, 1) for token in tokens]
    return ids if ids else [1]

@app.get("/")
def health():
    return {"status": "ok", "message": "Spam Email API aktif"}

@app.get("/health")
def health_check():
    return {"status": "ok", "model": "PyTorch EmbeddingBag + Linear"}

@app.post("/predict")
def predict(data: EmailInput):
    if not data.text.strip():
        raise HTTPException(status_code=400, detail="Masukkan isi email terlebih dahulu.")

    ids = torch.tensor(encode(data.text), dtype=torch.long, device=DEVICE)
    offsets = torch.tensor([0], dtype=torch.long, device=DEVICE)

    with torch.no_grad():
        probabilities = torch.softmax(model(ids, offsets), dim=1)[0]

    ham_probability = float(probabilities[0].item())
    spam_probability = float(probabilities[1].item())
    label = "SPAM" if spam_probability >= ham_probability else "BUKAN SPAM (HAM)"

    return {
        "label": label,
        "spam_probability": round(spam_probability * 100, 2),
        "ham_probability": round(ham_probability * 100, 2),
    }
