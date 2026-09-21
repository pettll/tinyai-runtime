from tinyai import BitRepresentation, ByteRepresentation

def test_bit_round_trip():
    r = BitRepresentation()
    text = "hello 🌍"
    assert r.decode(r.encode(text)) == text

def test_byte_round_trip():
    r = ByteRepresentation()
    text = "hello 🌍"
    assert r.decode(r.encode(text)) == text
