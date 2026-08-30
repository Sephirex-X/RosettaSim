from __future__ import annotations

import io
from typing import Any

import torch


def encode_message(message: Any) -> bytes:
    """Serialize tensors into the payload instead of sharing storage by file descriptor."""
    buffer = io.BytesIO()
    torch.save(message, buffer)
    return buffer.getvalue()


def decode_message(payload: bytes) -> Any:
    return torch.load(
        io.BytesIO(payload),
        map_location="cpu",
        weights_only=False,
    )


def send_message(connection, message: Any) -> None:
    connection.send_bytes(encode_message(message))


def receive_message(connection) -> Any:
    return decode_message(connection.recv_bytes())
