"""RFP 파일(PDF, HWP, HWPX, TXT)을 쪽 단위 텍스트로 읽는다.

입찰메이트 전처리 실험에서 HWP 파서에 따라 100건 중 4건만 읽히는 경우가 있었다.
그래서 읽은 결과가 비어 있으면 조용히 넘어가지 않고 예외를 낸다.
"""
from __future__ import annotations

import re
import struct
import zipfile
import zlib
from pathlib import Path

from .schema import Document, Page


class EmptyDocumentError(ValueError):
    pass


def _clean(text: str) -> str:
    return text.encode("utf-8", "ignore").decode("utf-8")


def load_document(path: str | Path) -> Document:
    path = Path(path)
    ext = path.suffix.lower()
    if ext == ".pdf":
        pages = _load_pdf(path)
    elif ext == ".hwp":
        pages = _split_pages(_load_hwp(path))
    elif ext == ".hwpx":
        pages = _split_pages(_load_hwpx(path))
    elif ext in (".txt", ".md"):
        pages = _split_pages(path.read_text(encoding="utf-8"))
    else:
        raise ValueError(f"지원하지 않는 형식: {ext}")
    # HWP 레코드를 UTF-16으로 풀면 짝 없는 서로게이트 문자가 섞일 수 있다. API로 보낼 때 UTF-8 인코딩이 깨지므로 지운다.
    pages = [Page(p.number, _clean(p.text)) for p in pages]
    pages = [p for p in pages if p.text.strip()]
    if not pages:
        raise EmptyDocumentError(f"텍스트를 읽지 못함: {path.name}")
    return Document(name=path.name, pages=pages)


def _load_pdf(path: Path) -> list[Page]:
    import pdfplumber

    with pdfplumber.open(path) as pdf:
        return [Page(i + 1, p.extract_text() or "") for i, p in enumerate(pdf.pages)]


def _split_pages(text: str, size: int = 1800) -> list[Page]:
    """쪽 정보가 없는 형식은 일정 길이로 나눠 가상의 쪽 번호를 붙인다.

    텍스트에 폼 피드(\\f)가 있으면 그것을 쪽 경계로 쓴다.
    """
    if "\f" in text:
        parts = text.split("\f")
    else:
        parts, buf = [], ""
        for para in text.split("\n"):
            if len(buf) + len(para) > size and buf:
                parts.append(buf)
                buf = ""
            buf += para + "\n"
        if buf:
            parts.append(buf)
    return [Page(i + 1, t) for i, t in enumerate(parts)]


def _load_hwp(path: Path) -> str:
    """HWP 5.0 본문(BodyText/Section*)의 문단 텍스트 레코드를 읽는다."""
    import olefile

    ole = olefile.OleFileIO(str(path))
    header = ole.openstream("FileHeader").read()
    compressed = bool(header[36] & 1)
    sections = sorted(
        (e for e in ole.listdir() if e[0] == "BodyText"),
        key=lambda e: int(re.sub(r"\D", "", e[1]) or 0),
    )
    out = []
    for entry in sections:
        data = ole.openstream(entry).read()
        if compressed:
            data = zlib.decompress(data, -15)
        out.append(_hwp_records_text(data))
    ole.close()
    return "\n".join(out)


def _hwp_records_text(data: bytes) -> str:
    texts, i = [], 0
    while i + 4 <= len(data):
        head = struct.unpack_from("<I", data, i)[0]
        tag, size = head & 0x3FF, (head >> 20) & 0xFFF
        i += 4
        if size == 0xFFF:
            size = struct.unpack_from("<I", data, i)[0]
            i += 4
        if tag == 67:  # HWPTAG_PARA_TEXT
            raw = data[i : i + size]
            chars, j = [], 0
            while j + 2 <= len(raw):
                code = struct.unpack_from("<H", raw, j)[0]
                if code < 32:
                    if code in (10, 13):
                        chars.append("\n")
                    # 확장 제어 문자는 16바이트를 차지한다
                    j += 16 if code in (1, 2, 3, 11, 12, 14, 15, 16, 17, 18, 21, 22, 23) else 2
                    continue
                chars.append(chr(code))
                j += 2
            texts.append("".join(chars))
        i += size
    return "\n".join(t for t in texts if t.strip())


def _load_hwpx(path: Path) -> str:
    out = []
    with zipfile.ZipFile(path) as z:
        names = sorted(n for n in z.namelist() if re.match(r"Contents/section\d+\.xml", n))
        for n in names:
            xml = z.read(n).decode("utf-8", errors="ignore")
            out.extend(re.findall(r"<hp:t>([^<]*)</hp:t>", xml))
    return "\n".join(out)
