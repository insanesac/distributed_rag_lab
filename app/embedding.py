"""Tokenization and CPU embeddings. No remote inference API is needed."""
import hashlib
import re
import numpy as np

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DIM = 384

def words(text):
    return re.findall(r"\w+", text.lower())

class Embedder:
    def __init__(self, mode):
        self.mode = mode
        self.model = self.tokenizer = None

    def load(self):
        if self.mode == "minilm" and self.model is None:
            from fastembed import TextEmbedding
            from transformers import AutoTokenizer
            # The tokenizer determines the real input length, not word count.
            self.tokenizer = AutoTokenizer.from_pretrained(MODEL, use_fast=True)
            self.model = TextEmbedding(model_name=MODEL, threads=2)

    def chunks(self, text, size, overlap):
        self.load()
        if not 0 <= overlap < size <= 224:
            raise ValueError("Choose 0 <= overlap < chunk size <= 224")
        if self.mode == "minilm":
            # Fast tokenizer offsets preserve the source text, including punctuation.
            offsets = self.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True,
                                     truncation=False)["offset_mapping"]
        else:
            offsets = [m.span() for m in re.finditer(r"\S+", text)]
        result = []
        for start in range(0, len(offsets), size - overlap):
            end = min(start + size, len(offsets))
            piece = text[offsets[start][0]:offsets[end-1][1]]
            # Re-tokenize the extracted span; boundary changes must not silently truncate.
            if self.mode == "minilm" and len(self.tokenizer.encode(piece, add_special_tokens=True)) > 256:
                raise ValueError("Chunk exceeds model input limit. Reduce chunk size.")
            result.append((piece, start, end))
            if end == len(offsets): break
        return result

    def encode(self, texts):
        self.load()
        if self.mode == "minilm":
            if any(len(self.tokenizer.encode(t, add_special_tokens=True)) > 256 for t in texts):
                raise ValueError("Input exceeds MiniLM token limit; shorten the question or chunk.")
            vectors = np.array(list(self.model.embed(texts, batch_size=32)), dtype=np.float32)
        else:
            # Offline teaching fallback: hashed word counts, NOT semantic model inference.
            vectors = np.zeros((len(texts), DIM), dtype=np.float32)
            for i, text in enumerate(texts):
                for word in words(text):
                    n = int.from_bytes(hashlib.blake2b(word.encode(), digest_size=8).digest(), "little")
                    vectors[i, n % DIM] += 1 if n & (1 << 63) else -1
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return (vectors / np.maximum(norms, 1e-12)).tolist()
