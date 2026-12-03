"""Backbone Transformer preentrenado + cabezal de clasificación hecho a mano en PyTorch.

    texto → tokenizador → backbone (congelado) → mean pooling → cabezal MLP → logits [3]

El modelo devuelve LOGITS crudos. CrossEntropyLoss ya aplica log_softmax por dentro;
la softmax solo se usa al predecir (evitamos la "doble softmax").
"""
from __future__ import annotations

import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer
from transformers.utils import logging as hf_logging

# Oculta avisos inofensivos (p. ej. 'pooler MISSING': no usamos el pooler, hacemos mean pooling)
hf_logging.set_verbosity_error()

from config import LABELS, MAX_LEN


def mean_pooling(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Media de los vectores de los tokens reales (ignora el padding). [B, T, H] → [B, H]."""
    mask = attention_mask.unsqueeze(-1).type_as(last_hidden_state)
    suma = (last_hidden_state * mask).sum(dim=1)
    return suma / mask.sum(dim=1).clamp(min=1e-9)


class SentimentHead(nn.Module):
    """Cabezal MLP: LayerNorm → Dropout → Linear(H→256) → GELU → Dropout → Linear(256→3)."""

    def __init__(self, input_dim: int, hidden_dim: int = 256, num_classes: int = 3, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Dropout(dropout),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)  # logits, SIN softmax


def capas_encoder(backbone: nn.Module) -> nn.ModuleList:
    """Devuelve la lista de capas Transformer (BERT/RoBERTa: encoder.layer · DistilBERT: transformer.layer)."""
    if hasattr(backbone, "encoder"):
        return backbone.encoder.layer
    if hasattr(backbone, "transformer"):
        return backbone.transformer.layer
    raise ValueError("Arquitectura de backbone no reconocida")


class SentimentClassifier(nn.Module):
    def __init__(self, model_name: str, hidden_dim: int = 256, dropout: float = 0.3, unfreeze_layers: int = 0):
        super().__init__()
        self.model_name = model_name
        self.backbone = AutoModel.from_pretrained(model_name)
        self.hidden_size = self.backbone.config.hidden_size
        self.head = SentimentHead(self.hidden_size, hidden_dim, len(LABELS), dropout)
        self.unfreeze_layers = unfreeze_layers
        self.congelar(unfreeze_layers)

    def congelar(self, unfreeze_layers: int):
        """Congela todo el backbone y, opcionalmente, descongela sus N últimas capas (fine-tuning parcial)."""
        for p in self.backbone.parameters():
            p.requires_grad = False
        if unfreeze_layers > 0:
            for capa in capas_encoder(self.backbone)[-unfreeze_layers:]:
                for p in capa.parameters():
                    p.requires_grad = True

    def embed(self, input_ids, attention_mask) -> torch.Tensor:
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        return mean_pooling(out.last_hidden_state, attention_mask)

    def forward(self, input_ids, attention_mask) -> torch.Tensor:
        return self.head(self.embed(input_ids, attention_mask))

    def params_entrenables(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def params_totales(self) -> int:
        return sum(p.numel() for p in self.parameters())


# ---------------------------------------------------------------- checkpoints
def guardar_checkpoint(model: SentimentClassifier, ruta, extra: dict | None = None):
    """Guarda solo el cabezal + las capas descongeladas: el backbone congelado se
    reconstruye desde Hugging Face, así el archivo pesa ~1 MB en vez de ~400 MB."""
    entrenables = {n for n, p in model.backbone.named_parameters() if p.requires_grad}
    backbone_entrenado = {k: v for k, v in model.backbone.state_dict().items() if k in entrenables}
    torch.save(
        {
            "model_name": model.model_name,
            "hidden_dim": model.head.net[2].out_features,
            "dropout": model.head.net[1].p,
            "unfreeze_layers": model.unfreeze_layers,
            "head": model.head.state_dict(),
            "backbone_entrenado": backbone_entrenado,
            "labels": LABELS,
            **(extra or {}),
        },
        ruta,
    )


def cargar_checkpoint(ruta, device: str = "cpu"):
    ck = torch.load(ruta, map_location=device, weights_only=False)
    model = SentimentClassifier(ck["model_name"], ck["hidden_dim"], ck["dropout"], ck["unfreeze_layers"])
    model.head.load_state_dict(ck["head"])
    if ck["backbone_entrenado"]:
        model.backbone.load_state_dict(ck["backbone_entrenado"], strict=False)
    model.to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(ck["model_name"])
    return model, tokenizer, ck


@torch.no_grad()
def predecir(model, tokenizer, textos: list[str], batch_size: int = 32, max_len: int = MAX_LEN, device: str = "cpu"):
    """Devuelve probabilidades [N, 3]. Siempre en model.eval() + no_grad (sin Dropout, sin grafo)."""
    model.eval()
    salidas = []
    for i in range(0, len(textos), batch_size):
        enc = tokenizer(textos[i:i + batch_size], padding=True, truncation=True,
                        max_length=max_len, return_tensors="pt").to(device)
        logits = model(enc["input_ids"], enc["attention_mask"])
        salidas.append(torch.softmax(logits, dim=-1).cpu())
    return torch.cat(salidas) if salidas else torch.empty(0, len(LABELS))
