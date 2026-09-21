from __future__ import annotations
from dataclasses import dataclass

@dataclass(frozen=True)
class BitRepresentation:
    """Encode UTF-8 text as a stream of 0/1 integers."""

    def encode(self, text: str) -> list[int]:
        bits: list[int] = []
        for byte in text.encode("utf-8"):
            bits.extend((byte >> shift) & 1 for shift in range(7, -1, -1))
        return bits

    def decode(self, bits: list[int]) -> str:
        if any(bit not in (0, 1) for bit in bits):
            raise ValueError("bits must contain only 0 or 1")
        if len(bits) % 8:
            raise ValueError("bit length must be divisible by 8")
        data = bytearray()
        for i in range(0, len(bits), 8):
            value = 0
            for bit in bits[i:i+8]:
                value = (value << 1) | bit
            data.append(value)
        return bytes(data).decode("utf-8")

@dataclass(frozen=True)
class ByteRepresentation:
    """Encode UTF-8 text as integer byte values."""

    def encode(self, text: str) -> list[int]:
        return list(text.encode("utf-8"))

    def decode(self, values: list[int]) -> str:
        if any(not 0 <= value <= 255 for value in values):
            raise ValueError("byte values must be in [0, 255]")
        return bytes(values).decode("utf-8")
