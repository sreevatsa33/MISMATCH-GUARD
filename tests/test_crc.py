from src.mismatch_guard.crc import crc16_ccitt_false
from src.mismatch_guard.frame import (
    CHALLENGE_FRAME,
    decode_frame,
    encode_frame,
)


def test_crc16_ccitt_false_known_vector():
    assert crc16_ccitt_false(b"123456789") == 0x29B1


def test_frame_round_trip():
    packet = encode_frame(CHALLENGE_FRAME, b"\x01\x00\x00")
    frame = decode_frame(packet)
    assert frame is not None
    assert frame.frame_type == CHALLENGE_FRAME
    assert frame.payload == b"\x01\x00\x00"


def test_corrupted_frame_fails_crc():
    packet = bytearray(encode_frame(CHALLENGE_FRAME, b"\x01\x00\x00"))
    packet[1] ^= 0x01
    assert decode_frame(bytes(packet)) is None
