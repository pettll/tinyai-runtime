import pytest
from tinyai import BitRepresentation, ByteRepresentation

def test_bit_round_trip():
    r = BitRepresentation()
    text = "hello 🌍"
    assert r.decode(r.encode(text)) == text

def test_byte_round_trip():
    r = ByteRepresentation()
    text = "hello 🌍"
    assert r.decode(r.encode(text)) == text

def test_bit_representation_rejects_non_binary():
    r = BitRepresentation()
    with pytest.raises(ValueError):
        r.decode([0, 1, 2, 0, 1, 0, 1, 0])

def test_bit_representation_rejects_non_divisible_by_8():
    r = BitRepresentation()
    with pytest.raises(ValueError):
        r.decode([0, 1, 0, 1, 0, 1, 0])

def test_byte_representation_rejects_out_of_range():
    r = ByteRepresentation()
    with pytest.raises(ValueError):
        r.decode([0, 256, 100])
    with pytest.raises(ValueError):
        r.decode([0, -1, 100])
