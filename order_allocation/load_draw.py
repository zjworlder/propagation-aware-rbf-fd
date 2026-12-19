"""Map exactly one post-registration 256-bit draw to fixed, shared quadratically phased loads."""

import hashlib
import math


def draw(seed):
    if len(bytes.fromhex(seed)) != 32:
        raise ValueError("Expected 32 bytes in hexadecimal form")

    def u(j, k):
        digest = hashlib.sha256(bytes.fromhex(seed) + bytes([j, k])).digest()
        return (int.from_bytes(digest[:8], "big") >> 11) / (2**53)

    return [
        {
            "id": j + 1,
            "theta": math.pi * (j + u(j, 0)) / 8,
            "k": 3 + 4 * u(j, 1),
            "beta": (-1) ** j * (1 + 2 * u(j, 2)),
            "phase": 2 * math.pi * u(j, 3),
        }
        for j in range(8)
    ]
