"""Utilidades para persistencia (checkpoints/historiales), decodificación, gráficas y BLEU."""

from __future__ import annotations

import json
import os
import time
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import sacrebleu
import torch
import torch.nn as nn

from .data import EOS_IDX, PAD_IDX, SOS_IDX, Vocabulary, normalize_text


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    history: Dict[str, List[float]],
    save_dir: str,
    model_name: str,
    is_best: bool = False,
) -> None:
    """Guarda state_dict e historial de pérdidas tras cada época."""
    os.makedirs(save_dir, exist_ok=True)
    last_path = os.path.join(save_dir, f"{model_name}_last.pt")
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
        },
        last_path,
    )
    if is_best:
        best_path = os.path.join(save_dir, f"{model_name}_best.pt")
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
            },
            best_path,
        )

    hist_path = os.path.join(save_dir, f"{model_name}_history.json")
    with open(hist_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)


def load_checkpoint(
    model: nn.Module,
    ckpt_path: str,
    optimizer: Optional[torch.optim.Optimizer] = None,
    device: str = "cpu",
) -> int:
    """Carga state_dict (y opcionalmente optimizer) y retorna la época guardada."""
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    return int(ckpt.get("epoch", 0))


def load_history(hist_path: str) -> Dict[str, List[float]]:
    """Carga el historial train_loss / val_loss desde JSON."""
    with open(hist_path, "r", encoding="utf-8") as f:
        return json.load(f)


def plot_learning_curves(
    histories: Dict[str, Dict[str, List[float]]],
    save_path: Optional[str] = None,
) -> None:
    """Grafica curvas Train vs. Validation Loss para los 4 modelos."""
    n = len(histories)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4), sharey=True)
    if n == 1:
        axes = [axes]

    for ax, (name, hist) in zip(axes, histories.items()):
        epochs = range(1, len(hist["train_loss"]) + 1)
        ax.plot(epochs, hist["train_loss"], label="Train Loss", marker="o", markersize=3)
        ax.plot(epochs, hist["val_loss"], label="Val Loss", marker="s", markersize=3)
        ax.set_title(name)
        ax.set_xlabel("Época")
        ax.set_ylabel("Cross-Entropy Loss")
        ax.grid(True, alpha=0.3)
        ax.legend()

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.show()


def plot_attention_heatmap(
    attn_matrix: np.ndarray,
    src_tokens: List[str],
    tgt_tokens: List[str],
    title: str = "Mapa de Atención",
    save_path: Optional[str] = None,
) -> None:
    """Genera un mapa de calor de pesos de atención (alpha_ij)."""
    fig, ax = plt.subplots(figsize=(max(6, len(src_tokens) * 0.45), max(5, len(tgt_tokens) * 0.4)))
    im = ax.imshow(attn_matrix[: len(tgt_tokens), : len(src_tokens)], cmap="viridis", aspect="auto")
    ax.set_xticks(range(len(src_tokens)))
    ax.set_xticklabels(src_tokens, rotation=45, ha="right", fontsize=9)
    ax.set_yticks(range(len(tgt_tokens)))
    ax.set_yticklabels(tgt_tokens, fontsize=9)
    ax.set_xlabel("Tokens de entrada (EN)")
    ax.set_ylabel("Tokens de salida (ES)")
    ax.set_title(title)
    fig.colorbar(im, ax=ax)
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.show()


@torch.no_grad()
def greedy_decode_from_scratch(
    model: nn.Module,
    sentence: str,
    src_vocab: Vocabulary,
    tgt_vocab: Vocabulary,
    device: str,
    max_len: int = 80,
    is_transformer: bool = False,
) -> Tuple[str, np.ndarray]:
    """Decodificación greedy para Modelos A, B y C; retorna traducción y matriz de atención."""
    model.eval()
    src_ids = torch.tensor(src_vocab.encode(sentence), dtype=torch.long, device=device).unsqueeze(0)
    src_len = torch.tensor([src_ids.size(1)], dtype=torch.long)

    tgt_ids = [SOS_IDX]
    last_attn = None

    for _ in range(max_len):
        tgt_tensor = torch.tensor(tgt_ids, dtype=torch.long, device=device).unsqueeze(0)
        if is_transformer:
            logits, attn = model(src_ids, tgt_tensor)
        else:
            logits, attn = model(src_ids, src_len, tgt_tensor, teacher_forcing_ratio=0.0)
        next_token = int(logits[0, -1].argmax(dim=-1).item())
        tgt_ids.append(next_token)
        last_attn = attn[0].detach().cpu().numpy()
        if next_token == EOS_IDX:
            break

    decoded = tgt_vocab.decode(tgt_ids)
    return decoded, last_attn if last_attn is not None else np.zeros((1, src_ids.size(1)))


def evaluate_bleu_breakdown(
    predictions: List[str],
    references: List[str],
    source_sentences: List[str],
) -> Dict[str, float]:
    """Calcula sacrebleu global y desglose por longitud (8-18 vs >18 palabras) con normalización simétrica."""
    norm_preds = [normalize_text(p) for p in predictions]
    norm_refs = [normalize_text(r) for r in references]

    global_bleu = sacrebleu.corpus_bleu(norm_preds, [norm_refs]).score

    med_preds, med_refs = [], []
    long_preds, long_refs = [], []
    for src, p, r in zip(source_sentences, norm_preds, norm_refs):
        n_words = len(src.split())
        if 8 <= n_words <= 18:
            med_preds.append(p)
            med_refs.append(r)
        elif n_words > 18:
            long_preds.append(p)
            long_refs.append(r)

    med_bleu = (
        sacrebleu.corpus_bleu(med_preds, [med_refs]).score if med_preds else 0.0
    )
    long_bleu = (
        sacrebleu.corpus_bleu(long_preds, [long_refs]).score if long_preds else 0.0
    )

    return {
        "bleu_global": round(global_bleu, 2),
        "bleu_medium_8_18": round(med_bleu, 2),
        "bleu_long_gt_18": round(long_bleu, 2),
    }



@torch.inference_mode()
def evaluate_scratch_loss(model, loader, is_transformer=False):

    import math

    model.eval()
    device = next(model.parameters()).device

    criterion = nn.CrossEntropyLoss(
        ignore_index=PAD_IDX,
        reduction="sum"
    )

    total_loss = 0.0
    total_tokens = 0

    for src, src_lens, tgt in loader:

        src = src.to(device)
        tgt = tgt.to(device)

        tgt_input = tgt[:, :-1]
        tgt_expected = tgt[:, 1:]

        if is_transformer:
            logits, _ = model(src, tgt_input)
        else:
            logits, _ = model(
                src,
                src_lens,
                tgt_input,
                teacher_forcing_ratio=1.0
            )

        loss_sum = criterion(
            logits.reshape(-1, logits.size(-1)),
            tgt_expected.reshape(-1)
        ).item()

        valid_tokens = (
            tgt_expected != PAD_IDX
        ).sum().item()

        if not math.isfinite(loss_sum):
            raise RuntimeError("Loss no finito")

        total_loss += loss_sum
        total_tokens += valid_tokens

    if total_tokens == 0:
        raise RuntimeError("No existen tokens validos")

    loss = total_loss / total_tokens

    return {
        "loss": loss,
        "perplexity": math.exp(loss),
        "valid_tokens": total_tokens
    }


@torch.inference_mode()
def evaluate_pretrained_loss(model, dataset, tokenizer, batch_size=32):

    import math

    from torch.utils.data import DataLoader
    from transformers import DataCollatorForSeq2Seq

    model.eval()
    device = next(model.parameters()).device

    collator = DataCollatorForSeq2Seq(
        tokenizer,
        model=model,
        label_pad_token_id=-100
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collator
    )

    criterion = nn.CrossEntropyLoss(
        ignore_index=-100,
        reduction="sum"
    )

    total_loss = 0.0
    total_tokens = 0

    for batch in loader:

        batch = {
            key: value.to(device)
            for key, value in batch.items()
        }

        labels = batch["labels"]
        logits = model(**batch).logits

        loss_sum = criterion(
            logits.reshape(-1, logits.size(-1)),
            labels.reshape(-1)
        ).item()

        valid_tokens = (
            labels != -100
        ).sum().item()

        if not math.isfinite(loss_sum):
            raise RuntimeError("Loss no finito")

        total_loss += loss_sum
        total_tokens += valid_tokens

    if total_tokens == 0:
        raise RuntimeError("No existen tokens validos")

    loss = total_loss / total_tokens

    return {
        "loss": loss,
        "perplexity": math.exp(loss),
        "valid_tokens": total_tokens
    }



@torch.inference_mode()
def benchmark_inference(
    models,
    tokenizer,
    src_vocab,
    tgt_vocab,
    test_pairs,
    val_pairs,
    device,
    test_hash,
    sample_size=300,
    warmup_size=10,
    seed=23
):

    import random

    from copy import deepcopy
    from tqdm.auto import tqdm

    device = torch.device(device)

    if device.type != "cuda":
        raise RuntimeError("El benchmark requiere GPU")

    indices = random.Random(seed).sample(
        range(len(test_pairs)),
        sample_size
    )

    sentences = [test_pairs[i][0] for i in indices]
    warmup = [en for en, _ in val_pairs[:warmup_size]]

    generation_config = deepcopy(
        models["D"].generation_config
    )

    generation_config.max_new_tokens = 128
    generation_config.max_length = 20

    def translate(name, sentence):

        if name == "D":

            inputs = tokenizer(
                sentence,
                return_tensors="pt",
                truncation=True,
                max_length=128
            ).to(device)

            generated = models["D"].generate(
                **inputs,
                generation_config=generation_config
            )

            return tokenizer.decode(
                generated[0],
                skip_special_tokens=True
            )

        prediction, _ = greedy_decode_from_scratch(
            models[name],
            sentence,
            src_vocab,
            tgt_vocab,
            device,
            max_len=80,
            is_transformer=name in ("B", "C")
        )

        return prediction

    results = []
    measurements = {}

    for name, model in models.items():

        model.eval()

        for sentence in warmup:
            translate(name, sentence)

        torch.cuda.synchronize(device)

        times = []

        for sentence in tqdm(
            sentences,
            desc=f"Latencia Modelo {name}"
        ):

            torch.cuda.synchronize(device)

            start = time.perf_counter()

            translate(name, sentence)

            torch.cuda.synchronize(device)

            times.append(
                (time.perf_counter() - start) * 1000
            )

        measurements[name] = times

        results.append({
            "Modelo": name,
            "Media (ms)": float(np.mean(times)),
            "Mediana (ms)": float(np.median(times)),
            "P95 (ms)": float(np.percentile(times, 95)),
            "Desv. estandar (ms)": float(np.std(times, ddof=1)),
            "Oraciones evaluadas": len(times)
        })

    return {
        "protocol": {
            "device": str(device),
            "gpu": torch.cuda.get_device_name(device),
            "torch_version": str(torch.__version__),
            "test_audit_id": test_hash,
            "batch_size": 1,
            "sample_size": sample_size,
            "warmup_size": warmup_size,
            "seed": seed,
            "sample_indices": indices,
            "cuda_synchronization": True,
            "tokenization_included": True,
            "decoding_included": True,
            "checkpoint_loading_included": False,
            "max_new_tokens_abc": 80,
            "max_new_tokens_d": 128,
            "num_beams_d": generation_config.num_beams,
            "do_sample_d": generation_config.do_sample
        },
        "results": results,
        "individual_measurements_ms": measurements
    }
