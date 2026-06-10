"""
Payload codec for multibit radioactive watermarking.

Design goals:
  1. Paper-safe canonical payload semantics:
       ownerID || version || textHash || CRC
  2. Optional direct-text payload for appendix / witness mode.
  3. Minimal dependency ECC layer using repetition + CRC.
  4. Generic bit-code helpers usable by NE3 capacity experiments.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import hashlib
import re
import unicodedata
import zlib


def _int_to_bits(value: int, width: int) -> List[int]:
    if width <= 0:
        return []
    if value < 0:
        raise ValueError("value must be non-negative")
    mask = (1 << width) - 1
    value &= mask
    return [(value >> shift) & 1 for shift in range(width - 1, -1, -1)]


def _bits_to_int(bits: List[int]) -> int:
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value


def _bytes_to_bits(data: bytes) -> List[int]:
    out: List[int] = []
    for b in data:
        out.extend(_int_to_bits(int(b), 8))
    return out


def _bits_to_bytes(bits: List[int]) -> bytes:
    if not bits:
        return b""
    pad = (-len(bits)) % 8
    padded = list(bits) + [0] * pad
    chunks = []
    for i in range(0, len(padded), 8):
        chunks.append(_bits_to_int(padded[i:i + 8]))
    return bytes(chunks)


def normalize_copyright_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def compute_crc_bits(bits: List[int], crc_bits: int = 16) -> List[int]:
    if crc_bits <= 0:
        return []
    crc_full = zlib.crc32(_bits_to_bytes(bits)) & 0xFFFFFFFF
    crc_mask = (1 << crc_bits) - 1
    return _int_to_bits(crc_full & crc_mask, crc_bits)


def truncated_text_hash_bits(text: str, hash_bits: int = 24) -> List[int]:
    if hash_bits <= 0:
        return []
    digest = hashlib.sha256(normalize_copyright_text(text).encode("utf-8")).digest()
    value = int.from_bytes(digest, "big")
    shift = max(0, len(digest) * 8 - hash_bits)
    truncated = (value >> shift) & ((1 << hash_bits) - 1)
    return _int_to_bits(truncated, hash_bits)


def encode_repetition(bits: List[int], repeat: int = 1) -> List[int]:
    repeat = max(1, int(repeat))
    return [int(bit) for bit in bits for _ in range(repeat)]


def decode_repetition(
    hard_bits: Optional[List[int]] = None,
    llr: Optional[List[float]] = None,
    repeat: int = 1,
) -> Dict[str, Any]:
    repeat = max(1, int(repeat))
    if hard_bits is None and llr is None:
        raise ValueError("hard_bits or llr required")

    if llr is not None:
        values = [float(v) for v in llr]
        if len(values) % repeat != 0:
            raise ValueError("llr length must be divisible by repeat")
        logical_scores = [
            sum(values[i:i + repeat]) for i in range(0, len(values), repeat)
        ]
        logical_bits = [1 if s > 0 else 0 for s in logical_scores]
        confidence = [abs(s) / max(repeat, 1) for s in logical_scores]
        return {
            "logical_bits": logical_bits,
            "scores": logical_scores,
            "confidence": confidence,
            "repeat": repeat,
            "mode": "soft",
        }

    values_h = [1 if int(b) else -1 for b in hard_bits or []]
    if len(values_h) % repeat != 0:
        raise ValueError("hard_bits length must be divisible by repeat")
    logical_scores = [
        sum(values_h[i:i + repeat]) for i in range(0, len(values_h), repeat)
    ]
    logical_bits = [1 if s > 0 else 0 for s in logical_scores]
    confidence = [abs(s) / max(repeat, 1) for s in logical_scores]
    return {
        "logical_bits": logical_bits,
        "scores": logical_scores,
        "confidence": confidence,
        "repeat": repeat,
        "mode": "hard",
    }


@dataclass
class PayloadEncoding:
    payload_type: str
    raw_bits: List[int]
    codeword_bits: List[int]
    fields: Dict[str, Any]
    ecc_repeat: int


@dataclass
class PayloadDecoding:
    payload_type: str
    raw_bits: List[int]
    logical_bits: List[int]
    fields: Dict[str, Any]
    crc_valid: bool
    payload_recovered: bool
    ecc_repeat: int
    decode_mode: str
    resolved_text: Optional[str] = None
    resolved_text_match: Optional[bool] = None


@dataclass
class PayloadRegistry:
    entries: Dict[int, str] = field(default_factory=dict)

    def register(self, owner_id: int, text: str) -> None:
        self.entries[int(owner_id)] = normalize_copyright_text(text)

    def resolve(self, owner_id: int) -> Optional[str]:
        return self.entries.get(int(owner_id))

    def verify_hash(self, owner_id: int, text_hash_bits: List[int], hash_bits: int) -> Optional[bool]:
        text = self.resolve(owner_id)
        if text is None:
            return None
        expected = truncated_text_hash_bits(text, hash_bits)
        return expected == list(text_hash_bits)


@dataclass
class PayloadCodec:
    owner_bits: int = 16
    version_bits: int = 8
    hash_bits: int = 24
    crc_bits: int = 16
    text_len_bits: int = 8
    max_text_bytes: int = 64
    ecc_repeat: int = 3
    compress_text: bool = True

    def codeword_length(self, raw_bits_len: int, repeat: Optional[int] = None) -> int:
        r = self.ecc_repeat if repeat is None else max(1, int(repeat))
        return raw_bits_len * r

    def to_bipolar(self, bits: List[int]) -> List[int]:
        return [1 if int(b) == 1 else -1 for b in bits]

    def from_bipolar(self, signs: List[float]) -> List[int]:
        return [1 if float(s) > 0 else 0 for s in signs]

    def encode_bits(self, bits: List[int], repeat: Optional[int] = None) -> List[int]:
        r = self.ecc_repeat if repeat is None else max(1, int(repeat))
        return encode_repetition(list(bits), repeat=r)

    def decode_bits(
        self,
        hard_bits: Optional[List[int]] = None,
        llr: Optional[List[float]] = None,
        repeat: Optional[int] = None,
    ) -> Dict[str, Any]:
        r = self.ecc_repeat if repeat is None else max(1, int(repeat))
        return decode_repetition(hard_bits=hard_bits, llr=llr, repeat=r)

    def build_registry_payload(
        self,
        owner_id: int,
        text: str,
        version: int = 1,
        repeat: Optional[int] = None,
    ) -> PayloadEncoding:
        norm_text = normalize_copyright_text(text)
        owner_bits = _int_to_bits(int(owner_id), self.owner_bits)
        version_bits = _int_to_bits(int(version), self.version_bits)
        text_hash = truncated_text_hash_bits(norm_text, self.hash_bits)
        raw_no_crc = owner_bits + version_bits + text_hash
        crc = compute_crc_bits(raw_no_crc, self.crc_bits)
        raw_bits = raw_no_crc + crc
        codeword_bits = self.encode_bits(raw_bits, repeat=repeat)
        return PayloadEncoding(
            payload_type="registry",
            raw_bits=raw_bits,
            codeword_bits=codeword_bits,
            fields={
                "owner_id": int(owner_id),
                "version": int(version),
                "text_hash_bits": text_hash,
                "text_hash_hex": f"{_bits_to_int(text_hash):0{max(1, self.hash_bits // 4)}x}",
                "registry_text": norm_text,
                "raw_bits_len": len(raw_bits),
                "codeword_bits_len": len(codeword_bits),
            },
            ecc_repeat=self.ecc_repeat if repeat is None else max(1, int(repeat)),
        )

    def build_raw_payload(
        self,
        raw_bits: List[int],
        repeat: Optional[int] = None,
        payload_name: str = "capacity",
    ) -> PayloadEncoding:
        codeword_bits = self.encode_bits(list(raw_bits), repeat=repeat)
        return PayloadEncoding(
            payload_type="raw",
            raw_bits=list(raw_bits),
            codeword_bits=codeword_bits,
            fields={
                "payload_name": str(payload_name),
                "raw_bits_len": len(raw_bits),
                "codeword_bits_len": len(codeword_bits),
            },
            ecc_repeat=self.ecc_repeat if repeat is None else max(1, int(repeat)),
        )

    def decode_registry_payload(
        self,
        hard_bits: Optional[List[int]] = None,
        llr: Optional[List[float]] = None,
        registry: Optional[PayloadRegistry] = None,
        repeat: Optional[int] = None,
    ) -> PayloadDecoding:
        decoded = self.decode_bits(hard_bits=hard_bits, llr=llr, repeat=repeat)
        logical_bits = list(decoded["logical_bits"])
        expected_len = self.owner_bits + self.version_bits + self.hash_bits + self.crc_bits
        if len(logical_bits) != expected_len:
            raise ValueError(f"registry payload expects {expected_len} logical bits, got {len(logical_bits)}")

        p = 0
        owner_bits = logical_bits[p:p + self.owner_bits]
        p += self.owner_bits
        version_bits = logical_bits[p:p + self.version_bits]
        p += self.version_bits
        text_hash_bits = logical_bits[p:p + self.hash_bits]
        p += self.hash_bits
        crc_bits = logical_bits[p:p + self.crc_bits]

        payload_wo_crc = owner_bits + version_bits + text_hash_bits
        crc_expected = compute_crc_bits(payload_wo_crc, self.crc_bits)
        crc_valid = crc_expected == crc_bits

        owner_id = _bits_to_int(owner_bits)
        version = _bits_to_int(version_bits)
        resolved_text = registry.resolve(owner_id) if registry is not None else None
        resolved_match = None
        if registry is not None:
            resolved_match = registry.verify_hash(owner_id, text_hash_bits, self.hash_bits)

        return PayloadDecoding(
            payload_type="registry",
            raw_bits=logical_bits,
            logical_bits=logical_bits,
            fields={
                "owner_id": owner_id,
                "version": version,
                "text_hash_bits": text_hash_bits,
                "text_hash_hex": f"{_bits_to_int(text_hash_bits):0{max(1, self.hash_bits // 4)}x}",
            },
            crc_valid=crc_valid,
            payload_recovered=crc_valid and (resolved_match is not False),
            ecc_repeat=self.ecc_repeat if repeat is None else max(1, int(repeat)),
            decode_mode=str(decoded["mode"]),
            resolved_text=resolved_text,
            resolved_text_match=resolved_match,
        )

    def decode_raw_payload(
        self,
        payload_bit_len: int,
        hard_bits: Optional[List[int]] = None,
        llr: Optional[List[float]] = None,
        repeat: Optional[int] = None,
    ) -> PayloadDecoding:
        decoded = self.decode_bits(hard_bits=hard_bits, llr=llr, repeat=repeat)
        logical_bits = list(decoded["logical_bits"])
        if len(logical_bits) != payload_bit_len:
            raise ValueError(
                f"raw payload expects {payload_bit_len} logical bits, got {len(logical_bits)}"
            )
        return PayloadDecoding(
            payload_type="raw",
            raw_bits=logical_bits,
            logical_bits=logical_bits,
            fields={
                "payload_name": "capacity",
                "raw_bits_len": len(logical_bits),
            },
            crc_valid=True,
            payload_recovered=True,
            ecc_repeat=self.ecc_repeat if repeat is None else max(1, int(repeat)),
            decode_mode=str(decoded["mode"]),
            resolved_text=None,
            resolved_text_match=None,
        )

    def build_text_payload(
        self,
        owner_id: int,
        text: str,
        version: int = 1,
        repeat: Optional[int] = None,
        compress: Optional[bool] = None,
    ) -> PayloadEncoding:
        norm_text = normalize_copyright_text(text)
        compress_now = self.compress_text if compress is None else bool(compress)
        raw_bytes = norm_text.encode("utf-8")
        payload_bytes = zlib.compress(raw_bytes) if compress_now else raw_bytes
        if len(payload_bytes) > self.max_text_bytes:
            raise ValueError(
                f"text payload too long after compression ({len(payload_bytes)} > {self.max_text_bytes})"
            )

        owner_bits = _int_to_bits(int(owner_id), self.owner_bits)
        version_bits = _int_to_bits(int(version), self.version_bits)
        length_bits = _int_to_bits(len(payload_bytes), self.text_len_bits)
        body_bits = _bytes_to_bits(payload_bytes)
        raw_no_crc = owner_bits + version_bits + length_bits + body_bits
        crc = compute_crc_bits(raw_no_crc, self.crc_bits)
        raw_bits = raw_no_crc + crc
        codeword_bits = self.encode_bits(raw_bits, repeat=repeat)
        return PayloadEncoding(
            payload_type="text",
            raw_bits=raw_bits,
            codeword_bits=codeword_bits,
            fields={
                "owner_id": int(owner_id),
                "version": int(version),
                "text_len": len(payload_bytes),
                "text": norm_text,
                "compressed": compress_now,
                "raw_bits_len": len(raw_bits),
                "codeword_bits_len": len(codeword_bits),
            },
            ecc_repeat=self.ecc_repeat if repeat is None else max(1, int(repeat)),
        )

    def decode_text_payload(
        self,
        payload_bit_len: int,
        hard_bits: Optional[List[int]] = None,
        llr: Optional[List[float]] = None,
        repeat: Optional[int] = None,
    ) -> PayloadDecoding:
        decoded = self.decode_bits(hard_bits=hard_bits, llr=llr, repeat=repeat)
        logical_bits = list(decoded["logical_bits"])
        if len(logical_bits) != payload_bit_len:
            raise ValueError(f"text payload expects {payload_bit_len} logical bits, got {len(logical_bits)}")

        p = 0
        owner_bits = logical_bits[p:p + self.owner_bits]
        p += self.owner_bits
        version_bits = logical_bits[p:p + self.version_bits]
        p += self.version_bits
        length_bits = logical_bits[p:p + self.text_len_bits]
        p += self.text_len_bits
        text_len = _bits_to_int(length_bits)
        body_bits_len = text_len * 8
        body_bits = logical_bits[p:p + body_bits_len]
        p += body_bits_len
        crc_bits = logical_bits[p:p + self.crc_bits]

        payload_wo_crc = logical_bits[:len(logical_bits) - self.crc_bits]
        crc_expected = compute_crc_bits(payload_wo_crc, self.crc_bits)
        crc_valid = crc_expected == crc_bits

        text_bytes = _bits_to_bytes(body_bits)[:text_len]
        decoded_text = None
        if crc_valid:
            with_decompress = None
            try:
                with_decompress = zlib.decompress(text_bytes)
            except Exception:
                with_decompress = None
            if with_decompress is not None:
                try:
                    decoded_text = with_decompress.decode("utf-8")
                except Exception:
                    decoded_text = None
            if decoded_text is None:
                try:
                    decoded_text = text_bytes.decode("utf-8")
                except Exception:
                    decoded_text = None

        return PayloadDecoding(
            payload_type="text",
            raw_bits=logical_bits,
            logical_bits=logical_bits,
            fields={
                "owner_id": _bits_to_int(owner_bits),
                "version": _bits_to_int(version_bits),
                "text_len": text_len,
            },
            crc_valid=crc_valid,
            payload_recovered=crc_valid and decoded_text is not None,
            ecc_repeat=self.ecc_repeat if repeat is None else max(1, int(repeat)),
            decode_mode=str(decoded["mode"]),
            resolved_text=decoded_text,
            resolved_text_match=None,
        )
