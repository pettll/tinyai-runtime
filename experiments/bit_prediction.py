from __future__ import annotations
from collections import Counter, defaultdict
import math
from tinyai import BitRepresentation

TEXT = """
The quick brown fox jumps over the lazy dog.
Local artificial intelligence can run on ordinary computers.
Small predictive models can be useful when the task is narrow.
"""

def main() -> None:
    bits = BitRepresentation().encode(TEXT)
    transitions: dict[int, Counter[int]] = defaultdict(Counter)

    for previous, current in zip(bits, bits[1:]):
        transitions[previous][current] += 1

    nll = 0.0
    correct = 0
    evaluated = len(bits) - 1

    for previous, current in zip(bits, bits[1:]):
        counts = transitions[previous]
        p1 = (counts[1] + 1) / (sum(counts.values()) + 2)
        predicted = int(p1 >= 0.5)
        nll += -math.log2(p1 if current else (1.0 - p1))
        correct += predicted == current

    print("TinyAI bit-prediction baseline")
    print(f"bits: {len(bits)}")
    print(f"accuracy: {correct / evaluated:.4f}")
    print(f"cross_entropy_bits_per_bit: {nll / evaluated:.4f}")
    print("random_baseline: 1.0000 bits/bit")

if __name__ == "__main__":
    main()
