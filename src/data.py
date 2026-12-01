"""Protocolo de carga, filtrado, partición determinista y vocabularios (Sección 3)."""

from __future__ import annotations

import hashlib
import os
import random
import re
import subprocess
import unicodedata
import urllib.request
import zipfile
from collections import Counter
from typing import Dict, List, Tuple

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

PAD_TOKEN = "<pad>"
SOS_TOKEN = "<sos>"
EOS_TOKEN = "<eos>"
UNK_TOKEN = "<unk>"

PAD_IDX = 0
SOS_IDX = 1
EOS_IDX = 2
UNK_IDX = 3

DATA_URL = "https://www.manythings.org/anki/spa-eng.zip"


def download_and_extract_spa(data_dir: str = ".") -> str:
    """Descarga y extrae spa.txt si no existe en data_dir."""
    os.makedirs(data_dir, exist_ok=True)
    spa_path = os.path.join(data_dir, "spa.txt")
    if os.path.exists(spa_path):
        return spa_path

    zip_path = os.path.join(data_dir, "spa-eng.zip")
    if not os.path.exists(zip_path):
        try:
            subprocess.run(["wget", "-q", "-O", zip_path, DATA_URL], check=True)
        except Exception:
            req = urllib.request.Request(
                DATA_URL,
                headers={
                    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
                    "Accept": "*/*",
                    "Referer": "https://www.manythings.org/anki/",
                },
            )
            with urllib.request.urlopen(req) as resp, open(zip_path, "wb") as out:
                out.write(resp.read())

    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extract("spa.txt", path=data_dir)
    return spa_path


def load_and_split_data(
    spa_path: str = "spa.txt",
) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]], List[Tuple[str, str]], str]:
    """Ejecuta exactamente el protocolo determinista de la Sección 3."""
    with open(spa_path, "r", encoding="utf-8") as f:
        raw_pairs = [
            tuple(line.strip().split("\t")[:2]) for line in f if "\t" in line
        ]

    # Filtrado de complejidad mínima (>= 8 palabras en inglés, <= 120 tokens)
    filtered_pairs = [
        (en, es)
        for en, es in raw_pairs
        if 8 <= len(en.split()) <= 120 and len(es.split()) <= 120
    ]

    # Mezcla determinista con semilla fija (obligatoria para auditoría)
    rng = random.Random(23)
    rng.shuffle(filtered_pairs)

    # Partición estricta 80% Train / 10% Validation / 10% Test
    n = len(filtered_pairs)
    n_train = int(0.80 * n)
    n_val = int(0.10 * n)

    train_pairs = filtered_pairs[:n_train]
    val_pairs = filtered_pairs[n_train : n_train + n_val]
    test_pairs = filtered_pairs[n_train + n_val :]

    # Huella de auditoría
    test_hash = hashlib.sha256(
        "\n".join([p[0] for p in test_pairs]).encode()
    ).hexdigest()[:12]

    print(
        f"Train: {len(train_pairs)} | Val: {len(val_pairs)} | Test: {len(test_pairs)}"
    )
    print(f"SHA-256 Test Audit ID: {test_hash}")
    return train_pairs, val_pairs, test_pairs, test_hash


def normalize_text(text: str) -> str:
    """Normalización simétrica: minúsculas, sin acentos ni puntuación."""
    text = text.lower().strip()
    text = "".join(
        c
        for c in unicodedata.normalize("NFD", text)
        if unicodedata.category(c) != "Mn"
    )
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize(text: str) -> List[str]:
    """Tokeniza texto normalizado por espacios."""
    norm = normalize_text(text)
    return norm.split() if norm else []


class Vocabulary:
    """Vocabulario construido exclusivamente a partir de train_pairs."""

    def __init__(self, min_freq: int = 2) -> None:
        self.min_freq = min_freq
        self.word2idx: Dict[str, int] = {
            PAD_TOKEN: PAD_IDX,
            SOS_TOKEN: SOS_IDX,
            EOS_TOKEN: EOS_IDX,
            UNK_TOKEN: UNK_IDX,
        }
        self.idx2word: Dict[int, str] = {v: k for k, v in self.word2idx.items()}

    def build_from_sentences(self, sentences: List[str]) -> None:
        counter: Counter[str] = Counter()
        for s in sentences:
            counter.update(tokenize(s))
        for word, freq in counter.items():
            if freq >= self.min_freq and word not in self.word2idx:
                idx = len(self.word2idx)
                self.word2idx[word] = idx
                self.idx2word[idx] = word

    def encode(self, text: str) -> List[int]:
        tokens = tokenize(text)
        return (
            [SOS_IDX]
            + [self.word2idx.get(tok, UNK_IDX) for tok in tokens]
            + [EOS_IDX]
        )

    def decode(self, indices: List[int]) -> str:
        words = []
        for idx in indices:
            if idx == EOS_IDX:
                break
            if idx in (PAD_IDX, SOS_IDX):
                continue
            words.append(self.idx2word.get(idx, UNK_TOKEN))
        return " ".join(words)

    def __len__(self) -> int:
        return len(self.word2idx)


def build_vocabularies(
    train_pairs: List[Tuple[str, str]], min_freq: int = 2
) -> Tuple[Vocabulary, Vocabulary]:
    """Construye eng_word2idx y spa_word2idx únicamente desde train_pairs."""
    eng_vocab = Vocabulary(min_freq=min_freq)
    spa_vocab = Vocabulary(min_freq=min_freq)
    eng_vocab.build_from_sentences([en for en, _ in train_pairs])
    spa_vocab.build_from_sentences([es for _, es in train_pairs])
    return eng_vocab, spa_vocab


class TranslationDataset(Dataset):
    """Dataset PyTorch para pares (inglés, español)."""

    def __init__(
        self,
        pairs: List[Tuple[str, str]],
        src_vocab: Vocabulary,
        tgt_vocab: Vocabulary,
    ) -> None:
        self.pairs = pairs
        self.src_vocab = src_vocab
        self.tgt_vocab = tgt_vocab

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        en, es = self.pairs[idx]
        src_ids = torch.tensor(self.src_vocab.encode(en), dtype=torch.long)
        tgt_ids = torch.tensor(self.tgt_vocab.encode(es), dtype=torch.long)
        return src_ids, tgt_ids


def collate_fn(
    batch: List[Tuple[torch.Tensor, torch.Tensor]],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Rellena secuencias con PAD_IDX=0 en formato batch_first=True."""
    src_seqs, tgt_seqs = zip(*batch)
    src_lens = torch.tensor([len(s) for s in src_seqs], dtype=torch.long)
    src_padded = pad_sequence(src_seqs, batch_first=True, padding_value=PAD_IDX)
    tgt_padded = pad_sequence(tgt_seqs, batch_first=True, padding_value=PAD_IDX)
    return src_padded, src_lens, tgt_padded
