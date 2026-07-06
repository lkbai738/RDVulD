import re
import numpy as np
import torch
from sentence_transformers import SentenceTransformer

class SemanticReward:

    def __init__(self, model_name="./all-mpnet-base-v2", max_tokens=510, overlap=0.5, device=None):
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = SentenceTransformer(model_name, device=self.device)
        self.max_tok = max_tokens
        self.overlap = overlap

    # ---------- Internal utilities ----------
    def _long_encode(self, text: str):
        """Long text encoding through sliding window chunking and mean pooling."""
        sentences = re.split(r'(?<=[.!?])\s+', text.strip())
        tok = self.model.tokenizer
        chunks, cur, cur_len = [], [], 0
        for sent in sentences:
            n = len(tok.tokenize(sent))
            if cur_len + n > self.max_tok:
                chunks.append(' '.join(cur))
                # Keep the second half for overlap
                keep = int(len(cur) * (1 - self.overlap))
                cur, cur_len = cur[keep:], sum(len(tok.tokenize(c)) for c in cur[keep:])
            cur.append(sent)
            cur_len += n
        if cur: chunks.append(' '.join(cur))
        # Encode and mean pool
        if not chunks:  # empty protection
            return torch.zeros(384, device=self.device)
        vecs = self.model.encode(chunks, convert_to_tensor=True, device=self.device)
        return vecs.mean(dim=0)

    # --------------------
    @torch.no_grad()
    def __call__(self, ref_text: str, hyp_text: str) -> float:
        v_ref = self._long_encode(ref_text)
        v_hyp = self._long_encode(hyp_text)
        cos = torch.nn.CosineSimilarity(dim=0)
        score = cos(v_ref, v_hyp).item()
        return max(0., score)   # 