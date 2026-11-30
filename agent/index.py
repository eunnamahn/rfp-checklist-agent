"""문서 안 검색. 한국어는 띄어쓰기가 들쭉날쭉해서 글자 두 개 단위(bigram)로 BM25를 건다.

입찰메이트에서는 dense 검색(KURE-v1)이 BM25보다 나았지만, 이 에이전트는 문서 한 건 안에서
"제출 서류", "참가 자격"처럼 정해진 표현을 찾는 일이 많아 가볍고 설명하기 쉬운 BM25로 시작한다.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from rank_bm25 import BM25Okapi

from .schema import Document


@dataclass
class Chunk:
    id: int
    page: int
    text: str


def normalize(text: str) -> str:
    return re.sub(r"\s+", "", text)


def bigrams(text: str) -> list[str]:
    t = normalize(text.lower())
    return [t[i : i + 2] for i in range(len(t) - 1)] or [t]


class DocIndex:
    def __init__(self, doc: Document, chunk_size: int = 1000, overlap: int = 150):
        self.doc = doc
        self.chunks: list[Chunk] = []
        for page in doc.pages:
            text, start = page.text, 0
            while start < len(text):
                piece = text[start : start + chunk_size]
                if piece.strip():
                    self.chunks.append(Chunk(len(self.chunks), page.number, piece))
                start += chunk_size - overlap
        self.bm25 = BM25Okapi([bigrams(c.text) for c in self.chunks])

    def search(self, query: str, k: int = 4) -> list[Chunk]:
        scores = self.bm25.get_scores(bigrams(query))
        order = sorted(range(len(scores)), key=lambda i: -scores[i])
        return [self.chunks[i] for i in order[:k] if scores[i] > 0]
