r"""Shared fixtures available across unit and integration tests."""

from collections.abc import Callable
from typing import NoReturn

import pytest

from mistral_common.tokens.tokenizers.audio import Audio, AudioEncoder
from mistral_common.tokens.tokenizers.image import ImageEncoder


def _forbid_media_call(target: str) -> Callable[..., NoReturn]:
    def _fail(*args: object, **kwargs: object) -> NoReturn:
        raise AssertionError(f"Unexpected media I/O or decoding call `{target}`: args={args!r}, kwargs={kwargs!r}")

    return _fail


@pytest.fixture
def forbid_media_io(monkeypatch: pytest.MonkeyPatch) -> None:
    r"""Fail the test if any image or audio encoding, decoding, file read, or URL fetch is invoked."""
    monkeypatch.setattr(ImageEncoder, "__call__", _forbid_media_call("ImageEncoder.__call__"))
    monkeypatch.setattr(
        "mistral_common.tokens.tokenizers.image.image_from_chunk",
        _forbid_media_call("image_from_chunk"),
    )
    monkeypatch.setattr(
        "mistral_common.tokens.tokenizers.image.download_image",
        _forbid_media_call("tokenizers.image.download_image"),
    )
    monkeypatch.setattr(
        "mistral_common.image.download_image",
        _forbid_media_call("image.download_image"),
    )
    monkeypatch.setattr(AudioEncoder, "__call__", _forbid_media_call("AudioEncoder.__call__"))
    for audio_io_method in ("from_url", "from_base64", "from_file", "from_bytes", "from_audio_chunk"):
        monkeypatch.setattr(Audio, audio_io_method, staticmethod(_forbid_media_call(f"Audio.{audio_io_method}")))
    monkeypatch.setattr("requests.get", _forbid_media_call("requests.get"))
    monkeypatch.setattr("requests.Session.request", _forbid_media_call("requests.Session.request"))
