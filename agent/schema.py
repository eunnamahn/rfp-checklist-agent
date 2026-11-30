"""체크리스트와 문서를 표현하는 자료형."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict

CATEGORIES = [
    "기본 정보",      # 사업명, 발주기관, 사업 기간, 예산
    "참가 자격",      # 업종, 실적, 인증 등 입찰 참가 조건
    "제출 서류",      # 제안서, 가격 제안서, 증빙 서류
    "일정",           # 공고, 질의, 제안서 제출, 발표 일정
    "계약과 평가",    # 계약 방식, 평가 방식, 배점
    "유의 사항",      # 보안, 하도급 제한, 지체상금 등
]


@dataclass
class Page:
    number: int
    text: str


@dataclass
class Document:
    name: str
    pages: list[Page]

    @property
    def full_text(self) -> str:
        return "\n".join(p.text for p in self.pages)

    def page(self, number: int) -> Page | None:
        for p in self.pages:
            if p.number == number:
                return p
        return None


@dataclass
class ChecklistItem:
    category: str
    item: str
    evidence_quote: str
    page: int


@dataclass
class RejectedItem:
    category: str
    item: str
    evidence_quote: str
    page: int
    reason: str


@dataclass
class Checklist:
    document: str
    items: list[ChecklistItem] = field(default_factory=list)
    rejected: list[RejectedItem] = field(default_factory=list)
    steps: int = 0
    tool_calls: int = 0
    finished: bool = False

    def to_dict(self) -> dict:
        return asdict(self)
