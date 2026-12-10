from dataclasses import dataclass
from .crc import crc16_ccitt_false


CHALLENGE_FRAME = 1
RESPONSE_FRAME = 2


@dataclass(frozen=True)
class Frame:
    frame_type: int
    payload: bytes


def encode_frame(frame_type: int, payload: bytes) -> bytes:
    if not 0 <= frame_type <= 255:
        raise ValueError("Frame type must fit in one byte")
    if not isinstance(payload, bytes):
        raise TypeError("Payload must be bytes")
    body = bytes([frame_type]) + payload
    checksum = crc16_ccitt_false(body)
    return body + checksum.to_bytes(2, "big")


def decode_frame(packet: bytes):
    if not isinstance(packet, bytes) or len(packet) < 3:
        return None
    body = packet[:-2]
    received_crc = int.from_bytes(packet[-2:], "big")
    calculated_crc = crc16_ccitt_false(body)
    if received_crc != calculated_crc:
        return None
    return Frame(body[0], body[1:])
