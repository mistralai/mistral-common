import base64
import io
import logging
import math
from dataclasses import dataclass
from enum import Enum, StrEnum, auto
from typing import TYPE_CHECKING
from urllib.parse import urlparse
from urllib.request import url2pathname

import numpy as np
import requests as _requests_lib

from mistral_common.exceptions import (
    AudioDecodeException,
    InvalidRequestException,
    UnsupportedTokenizerFeatureException,
)
from mistral_common.imports import (
    assert_soundfile_installed,
    assert_soxr_installed,
    is_soundfile_installed,
    is_soxr_installed,
)
from mistral_common.protocol.instruct.chunk import AudioChunk, AudioURLChunk, AudioURLType, _normalize_audio_format
from mistral_common.types import TimeoutType
from mistral_common.utils.data_url import maybe_strip_base64_data_url_prefix
from mistral_common.utils.download import resolve_download_timeout

if is_soxr_installed():
    import soxr

if is_soundfile_installed():
    import soundfile as sf

if TYPE_CHECKING:

    class AudioFormat(Enum):
        r"""Dynamic enum whose members depend on soundfile availability at runtime."""

else:
    if is_soundfile_installed():
        AudioFormat = Enum("AudioFormat", {format_name: format_name for format_name in sf.available_formats()})
    else:
        AudioFormat = Enum("AudioFormat", {"none": "none"})

logger = logging.getLogger(__name__)

EXPECTED_FORMAT_VALUES = [v.value.lower() for v in AudioFormat.__members__.values()]


class Audio:
    r"""Loaded audio samples with format metadata.

    Holds a decoded 1-D sample array, its sampling rate, source format, and
    optional encoding subtype. Build instances via the from_url, from_base64,
    from_file, or from_bytes constructors.
    """

    def __init__(
        self,
        audio_array: np.ndarray,
        sampling_rate: int,
        format: str,
        subtype: str | None = None,
    ) -> None:
        r"""Initialize an Audio instance with audio data, sampling rate, format, and optional subtype.

        Args:
            audio_array: The audio data as a 1-D numpy array of samples.
            sampling_rate: The sampling rate of the audio in Hz.
            format: The audio file format (e.g., "wav", "mp3"). Must be a
                format supported by soundfile.
            subtype: Optional soundfile sample encoding subtype (e.g., "PCM_16",
                "PCM_24", "FLOAT"), normalized to uppercase. Defaults to `None`
                to use the target format's default when encoding.

        Raises:
            AssertionError: If `audio_array` is not a 1-D numpy array or `format`
                is not supported.
        """
        self.audio_array = audio_array
        self.sampling_rate = sampling_rate
        self.format = format
        self.subtype: str | None = subtype.upper() if subtype is not None else None
        self._check_valid()

    def __repr__(self) -> str:
        return (
            f"Audio - sampling_rate={self.sampling_rate} Hz, "
            f"duration={len(self.audio_array) / self.sampling_rate:.2f}s, "
            f"shape={self.audio_array.shape}"
        )

    def _check_valid(self) -> None:
        assert isinstance(self.audio_array, np.ndarray), type(self.audio_array)
        assert self.audio_array.ndim == 1, f"{self.audio_array.ndim=}"
        assert_soundfile_installed()
        assert self.format in EXPECTED_FORMAT_VALUES, f"{self.format=} not in {EXPECTED_FORMAT_VALUES=}"

    @property
    def duration(self) -> float:
        r"""Calculate the duration of the audio in seconds.

        Returns:
           The duration of the audio in seconds.
        """
        duration: float = self.audio_array.shape[0] / self.sampling_rate
        return duration

    @staticmethod
    def from_url(url: str, strict: bool = False, timeout: TimeoutType | None = None) -> "Audio":
        r"""Create an Audio instance from a URL.

        Downloads the audio file and decodes it into samples.

        Args:
            url: The URL of the audio file (http or https).
            strict: If `True`, strictly enforce mono audio; multi-channel audio
                raises an error. If `False`, channels are averaged to mono.
            timeout: Seconds to wait for the download, converted to float. If
                None, uses the `MISTRAL_COMMON_DOWNLOAD_TIMEOUT` environment
                variable.

        Returns:
            An instance of the Audio class.

        Raises:
            AudioDecodeException: If the download or decoding fails, or the
                audio is multi-channel and `strict` is `True`.
            ImportError: If `soundfile` is not installed.
            ValueError: If `timeout`, or the environment variable it falls back
                to, is not a positive finite number.
        """
        assert_soundfile_installed()
        timeout = resolve_download_timeout(timeout)
        try:
            response = _requests_lib.get(url, timeout=timeout)
            response.raise_for_status()
            return Audio.from_bytes(response.content, strict=strict)
        except _requests_lib.RequestException:  # Something went wrong with the request.
            raise AudioDecodeException("Could not download the audio from the provided URL.") from None
        except AudioDecodeException:
            raise
        except Exception:  # Something went wrong with the audio file.
            raise AudioDecodeException("Could not decode the audio from the provided URL.") from None

    @staticmethod
    def from_base64(audio_base64: str, strict: bool = False) -> "Audio":
        r"""Create an Audio instance from a base64 encoded string.

        Args:
            audio_base64: The base64 encoded audio data, optionally prefixed
                with a data:audio/<format>;base64, URL prefix (stripped
                automatically).
            strict: If `True`, strictly enforce mono audio; multi-channel audio
                raises an error. If `False`, channels are averaged to mono.

        Returns:
            An instance of the Audio class.

        Raises:
            AudioDecodeException: If the input is not valid base64, the payload
                cannot be decoded as audio, or the audio is multi-channel and
                `strict` is `True`.
            ValueError: If the input is a malformed data URL.
        """
        assert_soundfile_installed()

        audio_base64 = maybe_strip_base64_data_url_prefix(audio_base64)

        try:
            audio_bytes = base64.b64decode(audio_base64)
        except Exception as e:
            raise AudioDecodeException("Could not decode the audio: invalid base64 payload.") from e

        try:
            return Audio.from_bytes(audio_bytes, strict=strict)
        except AudioDecodeException:
            raise
        except Exception as e:
            raise AudioDecodeException("Could not decode the audio.") from e

    @staticmethod
    def from_file(file: str, strict: bool = False) -> "Audio":
        r"""Create an Audio instance from an audio file.

        Args:
            file: Local path or file:// URI to the audio file.
            strict: If `True`, strictly enforce mono audio; multi-channel audio
                raises an error. If `False`, channels are averaged to mono.

        Returns:
            An instance of the Audio class.

        Raises:
            AudioDecodeException: If the file does not exist, cannot be read,
                cannot be decoded as audio, or the audio is multi-channel and
                `strict` is `True`.
            ValueError: If a file:// URI points to a non-local host.
        """
        assert_soundfile_installed()

        if isinstance(file, str) and file[:7].lower() == "file://":
            parsed = urlparse(file)
            if parsed.netloc not in ("", "localhost"):
                raise ValueError("Unsupported file URI host: only local files are supported.")
            file = url2pathname(parsed.path)

        try:
            with open(file, "rb") as f:
                audio_bytes = f.read()
        except OSError:
            raise AudioDecodeException("Audio file does not exist or could not be read.") from None

        return Audio.from_bytes(audio_bytes, strict=strict)

    @staticmethod
    def from_bytes(audio_bytes: bytes, strict: bool = False) -> "Audio":
        r"""Create an Audio instance from bytes.

        Args:
            audio_bytes: The audio data as bytes in a soundfile-readable
                format (e.g., wav, mp3).
            strict: If `True`, strictly enforce mono audio; multi-channel audio
                raises an error. If `False`, extra channels are averaged down
                to mono.

        Returns:
            An instance of the Audio class.

        Raises:
            AudioDecodeException: If the bytes cannot be decoded, or the audio
                is multi-channel and `strict` is `True`.
        """
        assert_soundfile_installed()

        try:
            with io.BytesIO(audio_bytes) as audio_file:
                with sf.SoundFile(audio_file) as f:
                    audio_array = f.read(dtype="float32")
                    sampling_rate = f.samplerate
                    audio_format = f.format
                    audio_subtype = f.subtype
        except Exception as e:
            raise AudioDecodeException("Could not decode the audio.") from e

        format_enum = AudioFormat(audio_format)
        format = _normalize_audio_format(format=format_enum.value)
        subtype = audio_subtype or None

        if audio_array.ndim != 1:
            if strict:
                raise AudioDecodeException(f"Could not decode the audio: {audio_array.ndim=} channels, expected mono.")
            else:
                audio_array = audio_array.mean(axis=1)

        return Audio(audio_array=audio_array, sampling_rate=sampling_rate, format=format, subtype=subtype)

    def _to_bytes_io(self, format: str, subtype: str | None = None) -> io.BytesIO:
        r"""Encode the audio into an in-memory buffer positioned at byte 0.

        Args:
            format: The format to encode the audio in (e.g., "wav"). Must be
                supported by soundfile.
            subtype: Optional soundfile sample encoding subtype (e.g., "PCM_16",
                "PCM_24", "FLOAT"), normalized to uppercase. When `None`,
                soundfile selects the default subtype for `format`.

        Returns:
            An in-memory binary buffer containing the encoded audio, rewound to
            the beginning.

        Raises:
            AssertionError: If `format` is not supported by soundfile.
            ValueError: If `subtype` is not a valid subtype for `format`.
            soundfile.SoundFileError: If soundfile cannot write `subtype` in
                `format`.
        """
        assert_soundfile_installed()
        assert format in EXPECTED_FORMAT_VALUES, f"{format=} not in {EXPECTED_FORMAT_VALUES=}"

        sf_format = format.upper()
        sf_subtype = subtype.upper() if subtype is not None else None
        buffer = io.BytesIO()
        sf.write(
            file=buffer,
            data=self.audio_array,
            samplerate=self.sampling_rate,
            format=sf_format,
            subtype=sf_subtype,
        )
        buffer.seek(0)
        return buffer

    def to_base64(self, format: str, prefix: bool = False, subtype: str | None = None) -> str:
        r"""Convert the audio data to a base64 encoded string.

        Args:
            format: The format to encode the audio in (e.g., "wav"). Must be
                supported by soundfile.
            prefix: If `True`, prepend a data:audio/<format>;base64, prefix to
                the output string.
            subtype: Optional soundfile sample encoding subtype (e.g., "PCM_16",
                "PCM_24", "FLOAT"), normalized to uppercase. When `None`,
                soundfile selects the default subtype for `format`.

        Returns:
            The base64 encoded audio data.

        Raises:
            AssertionError: If format is not supported by soundfile.
            ValueError: If `subtype` is not a valid subtype for `format`.
            soundfile.SoundFileError: If soundfile cannot write `subtype` in
                `format`.
        """
        with self._to_bytes_io(format=format, subtype=subtype) as audio_file:
            base64_str = base64.b64encode(audio_file.read()).decode("utf-8")
        if prefix:
            base64_str = f"data:audio/{format.lower()};base64,{base64_str}"
        return base64_str

    @staticmethod
    def from_audio_chunk(chunk: "AudioChunk", strict: bool = False) -> "Audio":
        r"""Create an Audio instance from an AudioChunk.

        Args:
            chunk: An AudioChunk with `input_audio` as str (base64) or bytes.
            strict: If `True`, reject multi-channel audio; otherwise average channels to mono.

        Returns:
            An instance of the Audio class.
        """
        input_audio = chunk.input_audio
        if isinstance(input_audio, bytes):
            return Audio.from_bytes(input_audio, strict=strict)
        elif isinstance(input_audio, str):
            return Audio.from_base64(input_audio, strict=strict)
        else:
            raise ValueError(f"Unsupported input_audio type: {type(input_audio)}")

    def resample(self, new_sampling_rate: int) -> None:
        r"""Resample audio data to a new sampling rate.

        Mutates this instance's `audio_array` and `sampling_rate` in place. No-op
        if the sampling rate is already the target.

        Args:
            new_sampling_rate: The new sampling rate in Hz.
        """
        if self.sampling_rate == new_sampling_rate:
            return

        assert_soxr_installed()

        self.audio_array = soxr.resample(self.audio_array, self.sampling_rate, new_sampling_rate, quality="HQ")
        self.sampling_rate = new_sampling_rate


# For offline streaming we're encoding the whole audio at once.
# Because the model is delayed by <transcription_delay_ms> + word_length
# we must always add a buffer of max world length to the audio in the end.
# For now we assume that there is no word that requires more than 10 tokens (0.8s)
# which might not be the case in practice but it won't affect any eval results.
OFFLINE_STREAMING_BUFFER_TOKENS = 10


def _check_mult_of(num_samples: int, mult_of: int) -> None:
    assert num_samples % mult_of == 0, f"{num_samples=} must be a multiple of {mult_of=}"


class TranscriptionFormat(StrEnum):
    r"""Transcription format.

    Should be set by the tokenizer for correct encoding.

    Attributes:
        INSTRUCT: Encode whole utterances at once.
        STREAMING: Encode audio incrementally with left and right padding.
    """

    INSTRUCT = auto()
    STREAMING = auto()


@dataclass
class AudioSpectrogramConfig:
    r"""Configuration for generating an audio spectrogram.

    Attributes:
        num_mel_bins: Number of mel bins, typically 80 or 128.
        hop_length: Length of the overlapping windows for
            the STFT used to obtain the Mel Frequency coefficients, typically 160.
        window_size: Window size of the Fourier transform, typically 400.
    """

    # Number of mel bins, typically 80 or 128
    num_mel_bins: int
    # Length of the overlapping windows for the STFT used to obtain the Mel Frequency coefficients, typically 160
    hop_length: int
    # Window size of the Fourier transform, typically 400
    window_size: int

    def __post_init__(self) -> None:
        assert self.num_mel_bins > 0, self.num_mel_bins
        assert self.hop_length > 0, self.hop_length
        assert self.window_size > 0, self.window_size


@dataclass
class AudioConfig:
    r"""Configuration for audio processing.

    Attributes:
        sampling_rate: Sampling rate of the audio in Hz.
        frame_rate: Number of frames per second accepted by the tokenizer model.
        encoding_config: Configuration for the audio spectrogram.
        chunk_length_s: If set, audio is padded into multiples of this many
            seconds. If `None`, no padding is applied.
        transcription_format: INSTRUCT for encoding whole utterances, STREAMING
            for streaming transcription.
        transcription_delay_ms: Target delay in milliseconds between the audio
            stream and text stream for streaming transcription. If `None`, the
            model's default is used.
        voice_num_audio_tokens: Mapping from speaker voice name to the number
            of audio tokens for that speaker's reference audio. Only used for
            text-to-speech; `None` otherwise.
    """

    sampling_rate: int
    # number of frames per second accepted by the tokenizer model.
    frame_rate: float
    encoding_config: AudioSpectrogramConfig
    # Whether to pad an audio into multiples of chunk_length_s seconds
    chunk_length_s: float | None = None

    # If we're in streaming or non-streaming
    transcription_format: TranscriptionFormat = TranscriptionFormat.INSTRUCT

    # delay between the audio stream and text stream
    transcription_delay_ms: float | None = None

    # only relevant for streaming
    streaming_look_ahead_ms: float | None = None
    streaming_look_back_ms: float | None = None

    streaming_n_left_pad_tokens: int | None = None

    voice_num_audio_tokens: dict[str, int] | None = None

    def __post_init__(self) -> None:
        assert self.frame_rate > 0, self.frame_rate
        assert self.sampling_rate > 0, self.sampling_rate
        assert self.sampling_rate >= self.frame_rate, (
            f"sampling_rate must be >= frame_rate so that each token spans at least one sample, "
            f"got sampling_rate={self.sampling_rate} and frame_rate={self.frame_rate}"
        )
        assert self.audio_length_per_tok > 0, (
            f"sampling_rate / frame_rate must be >= hop_length so that each token spans at least one "
            f"spectrogram frame, got sampling_rate={self.sampling_rate}, frame_rate={self.frame_rate} "
            f"and hop_length={self.encoding_config.hop_length}"
        )

        if self.chunk_length_s is not None:
            assert self.chunk_length_s > 0, self.chunk_length_s
            assert self.chunk_frames > 0, (
                f"chunk_length_s and sampling_rate must both be > 0, got {self.chunk_length_s} and {self.sampling_rate}"
            )

        if not self.is_streaming:
            # make sure streaming params are only set for streaming use case
            assert self.transcription_delay_ms is None, f"{self.transcription_delay_ms=} must be None."
            assert self.streaming_look_ahead_ms is None, f"{self.streaming_look_ahead_ms=} must be None."
            assert self.streaming_look_back_ms is None, f"{self.streaming_look_back_ms=} must be None."
            assert self.streaming_n_left_pad_tokens is None, f"{self.streaming_n_left_pad_tokens=} must be None."

        if self.is_streaming:
            assert self.transcription_delay_ms is not None, f"{self.transcription_delay_ms=} must be set."
            assert self.streaming_look_ahead_ms is not None, f"{self.streaming_look_ahead_ms=} must be set."
            assert self.streaming_look_back_ms is not None, f"{self.streaming_look_back_ms=} must be set."
            assert self.streaming_n_left_pad_tokens is not None, f"{self.streaming_n_left_pad_tokens=} must be set."

            frame_duration_ms = 1000.0 / self.frame_rate

            assert self.transcription_delay_ms > 0, "{self.transcription_delay_ms=} must be > 0"
            assert self.transcription_delay_ms % frame_duration_ms == 0, (
                f"{self.transcription_delay_ms=} must be a multiple of {frame_duration_ms=}"
            )
            assert self.chunk_length_s is None, f"{self.chunk_length_s=} cannot be set in streaming."

    @property
    def is_streaming(self) -> bool:
        r"""Whether this config is configured for streaming transcription.

        Returns:
            True if `transcription_format` is `TranscriptionFormat.STREAMING`, False otherwise.
        """
        return self.transcription_format == TranscriptionFormat.STREAMING

    def num_audio_tokens(self, audio_len: int) -> int:
        r"""Convert an audio length in samples into the number of audio tokens.

        Args:
            audio_len: Audio length in samples. Rounded up to a whole number of
                frames when not a multiple of the hop length.

        Returns:
            The number of audio tokens covering the given length.
        """
        if audio_len % self.encoding_config.hop_length != 0:
            audio_len = math.ceil(audio_len / self.encoding_config.hop_length - 1)
        else:
            audio_len = audio_len // self.encoding_config.hop_length

        return math.ceil(audio_len / self.audio_length_per_tok)

    def get_num_delay_tokens(self, transcription_delay_ms: float | None = None) -> int:
        r"""Compute the number of tokens covering the streaming transcription delay.

        Args:
            transcription_delay_ms: The delay in milliseconds. If `None`, falls back
                to the config's `transcription_delay_ms`.

        Returns:
            The number of audio tokens corresponding to the delay length.

        Raises:
            AssertionError: If not streaming, or no delay is set on either the
                argument or the config.
            ValueError: If `transcription_delay_ms` is negative or not finite.
        """
        assert self.is_streaming, f"Can't call get_num_delay_tokens if {self.is_streaming=}."
        if transcription_delay_ms is None:
            transcription_delay_ms = self.transcription_delay_ms
        # streaming pad tokens
        assert transcription_delay_ms is not None, f"Can't call get_num_delay_tokens if {transcription_delay_ms=}."
        return self.num_audio_tokens(self.delay_len(transcription_delay_ms))

    def delay_len(self, transcription_delay_ms: float) -> int:
        r"""Convert a transcription delay into an audio length in samples.

        Args:
            transcription_delay_ms: The delay in milliseconds. Must be finite and
                non-negative.

        Returns:
            The corresponding number of audio samples at this config's sampling rate.

        Raises:
            ValueError: If `transcription_delay_ms` is negative or not finite.
        """
        if not math.isfinite(transcription_delay_ms) or transcription_delay_ms < 0:
            raise ValueError(
                f"transcription_delay_ms must be a non-negative finite number, got {transcription_delay_ms}."
            )
        return int(transcription_delay_ms / 1000.0 * self.sampling_rate)

    @property
    def frame_duration_ms(self) -> float:
        r"""Duration of a single audio frame in milliseconds.

        Returns:
            The milliseconds per frame, i.e. `1000 / frame_rate`.
        """
        return 1000.0 / self.frame_rate

    @property
    def chunk_frames(self) -> int:
        r"""Calculate the number of frames per chunk."""
        assert self.chunk_length_s is not None, f"Can't call chunk_frames if {self.chunk_length_s=}."
        return int(self.chunk_length_s * self.sampling_rate)

    @property
    def raw_audio_length_per_tok(self) -> int:
        r"""Number of audio samples covered by one audio token.

        Returns:
            The samples per token, i.e. `sampling_rate // frame_rate`.
        """
        return int(self.sampling_rate // self.frame_rate)

    @property
    def audio_length_per_tok(self) -> int:
        r"""Calculate the length of audio per token."""
        downsample_factor = float(self.raw_audio_length_per_tok)
        downsample_factor /= self.encoding_config.hop_length
        return int(downsample_factor)

    def n_right_pad_tokens(self, transcription_delay_ms: float | None = None) -> int:
        r"""Number of right padding tokens to add after the audio.

        Covers the induced delay, the BOS token, and a buffer for long words
        (see `OFFLINE_STREAMING_BUFFER_TOKENS`).

        Args:
            transcription_delay_ms: The delay in milliseconds. If `None`, falls back
                to the config's `transcription_delay_ms`.

        Returns:
            The number of right padding tokens.

        Raises:
            AssertionError: If not streaming, or no delay is set on either the
                argument or the config.
            ValueError: If `transcription_delay_ms` is negative or not finite.
        """
        assert self.is_streaming, f"Can't call n_right_pad_tokens if {self.is_streaming=}."
        # we need to pad on the right to ensure the models transcribes
        # - the induced delay on the prefill step (num_delay_tokens)
        # - the BOS token (1)
        # - a heuristic that defines a max token length for a single word
        #   (OFFLINE_STREAMING_BUFFER_TOKENS)
        return (self.get_num_delay_tokens(transcription_delay_ms) + 1) + OFFLINE_STREAMING_BUFFER_TOKENS

    @property
    def n_left_pad_tokens(self) -> int:
        r"""Number of left padding tokens to add before the audio.

        Left padding has been shown to improve performance by giving the model more
        compute. Requires `streaming_n_left_pad_tokens` to be set.

        Returns:
            The number of left padding tokens.

        Raises:
            AssertionError: If not streaming or `streaming_n_left_pad_tokens` is None.
        """
        assert self.is_streaming, f"Can't call n_left_pad_tokens if {self.is_streaming=}."
        # We also pad on the left as this has shown to improve performance
        # simply by giving the model "more compute", we also add
        # - the same induced delay
        # - OFFLINE_STREAMING_BUFFER_TOKENS
        assert self.streaming_n_left_pad_tokens is not None, f"{self.streaming_n_left_pad_tokens=} must be set."
        return self.streaming_n_left_pad_tokens


@dataclass
class AudioEncoding:
    r"""Encapsulates the tokens and audio data for an audio chunk.

    Attributes:
        tokens: Text tokens corresponding to this audio chunk.
        audio: Original audio waveform data, or `None` when using a preset voice
            (no reference audio to forward to the model).
    """

    tokens: list[int]
    audio: Audio | None


@dataclass
class SpecialAudioIDs:
    r"""Special text tokens corresponding to audio token sequence.

    Attributes:
        audio: Token representing audio.
        begin_audio: Token representing the beginning of audio.
        streaming_pad: Token representing streaming pad of audio. Only relevant for streaming models.
        text_to_audio: Token representing intent to convert text to audio.
        audio_to_text: Token representing intent to convert audio to text.
    """

    audio: int | None
    begin_audio: int | None
    streaming_pad: int | None
    text_to_audio: int | None
    audio_to_text: int | None


class AudioEncoder:
    r"""Encodes audio chunks into a format suitable for further processing.

    Attributes:
        audio_config: Configuration for audio processing.
        encoding_config: Configuration for audio spectrogram.
        special_ids: Special tokens for audio encoding.
    """

    def __init__(self, audio_config: AudioConfig, special_ids: SpecialAudioIDs) -> None:
        self.audio_config = audio_config
        self.encoding_config = audio_config.encoding_config
        self.special_ids = special_ids

    def pad(
        self,
        audio_array: np.ndarray,
        sampling_rate: int,
        transcription_delay_ms: float | None = None,
    ) -> np.ndarray:
        r"""Pad the audio array to the desired length.

        Depending on the audio config, pads the audio to a multiple of the
        chunk length, to the streaming length (both left and right), or to at
        least one spectrogram frame.

        Args:
            audio_array: Audio data as a numpy array of samples.
            sampling_rate: Sampling rate of the audio in Hz.
            transcription_delay_ms: Target delay in milliseconds between the audio
                and text streams for streaming transcription. Controls how much
                right padding is added so the model transcribes the induced delay.
                If `None`, falls back to the audio config's `transcription_delay_ms`.

        Returns:
            The padded audio array.

        Raises:
            AssertionError: If streaming and no delay is set on either the argument
                or the audio config.
            ValueError: If streaming and `transcription_delay_ms` is negative or
                not finite.
        """
        if self.audio_config.chunk_length_s:
            next_multiple_of_chunk_frames = self.next_multiple_of_chunk_frames(audio_array.shape[-1], sampling_rate)
            audio_array = np.pad(audio_array, (0, next_multiple_of_chunk_frames - audio_array.shape[-1]))
        elif self.audio_config.is_streaming:
            left_pad, right_pad = self._get_streaming_pad(audio_array.shape[-1], transcription_delay_ms)
            # we pad both left & right as this leads to better performance
            audio_array = np.pad(audio_array, (left_pad, right_pad))
        elif (
            isinstance(self.encoding_config, AudioSpectrogramConfig)
            and audio_array.shape[-1] < self.encoding_config.window_size
        ):
            # minimum length for audios is at least one spectrogram frame
            audio_array = np.pad(audio_array, (0, self.encoding_config.window_size - audio_array.shape[-1]))

        return audio_array

    def get_padding_audio(self, transcription_delay_ms: float | None = None) -> tuple[Audio, Audio]:
        r"""Get left and right padding for realtime audio models.

        Args:
            transcription_delay_ms: Target delay in milliseconds between the audio
                and text streams for streaming transcription. Controls the padding
                length. If `None`, falls back to the audio config's
                `transcription_delay_ms`.

        Returns:
            Tuple of (left_pad_audio, right_pad_audio) as silent `Audio` objects.

        Raises:
            AssertionError: If no delay is set on either the argument or the
                audio config.
            ValueError: If `transcription_delay_ms` is negative or not finite.
        """

        left_pad, right_pad = self._get_streaming_pad(0, transcription_delay_ms)
        left_pad_audio = Audio(
            audio_array=np.zeros(left_pad, dtype=np.float32),
            sampling_rate=self.audio_config.sampling_rate,
            format="wav",
        )
        right_pad_audio = Audio(
            audio_array=np.zeros(right_pad, dtype=np.float32),
            sampling_rate=self.audio_config.sampling_rate,
            format="wav",
        )
        return left_pad_audio, right_pad_audio

    def _get_streaming_pad(self, num_samples: int, transcription_delay_ms: float | None = None) -> tuple[int, int]:
        # let's make sure the audio is a multiple of one "frame" token
        mult_of = self.audio_config.raw_audio_length_per_tok

        right_pad = int((mult_of - (num_samples % mult_of)) % mult_of)

        _extra_right_pad_tokens = self.audio_config.n_right_pad_tokens(transcription_delay_ms)
        _extra_right_pad_samples = int(mult_of * _extra_right_pad_tokens)
        _check_mult_of(_extra_right_pad_samples, mult_of)
        right_pad += _extra_right_pad_samples

        # We also pad on the left as this has shown to improve performance
        # simply by giving the model "more compute", we also add
        # - the same induced delay
        # - OFFLINE_STREAMING_BUFFER_TOKENS
        _extra_left_pad_tokens = self.audio_config.n_left_pad_tokens
        left_pad = int(mult_of * _extra_left_pad_tokens)
        _check_mult_of(left_pad, mult_of)

        return left_pad, right_pad

    def next_multiple_of_chunk_frames(self, audio_array_len: int, sampling_rate: int) -> int:
        r"""Calculate the next multiple of chunk frames.

        Args:
            audio_array_len: Length of the audio array.
            sampling_rate: Sampling rate of the audio.

        Returns:
            The next multiple of chunk frames.
        """
        assert sampling_rate == self.audio_config.sampling_rate, (
            f"Expected {sampling_rate=} to be {self.audio_config.sampling_rate=}"
        )
        assert self.audio_config.chunk_length_s is not None, (
            f"Can't call next_multiple_of_chunk_frames if {self.audio_config.chunk_length_s=}."
        )

        return math.ceil(audio_array_len / self.audio_config.chunk_frames) * self.audio_config.chunk_frames

    def encode_streaming_tokens(self, transcription_delay_ms: float | None = None) -> list[int]:
        r"""Encode the streaming tokens given a transcription delay."""
        assert isinstance(self.audio_config.encoding_config, AudioSpectrogramConfig), (
            f"Audio encoder must be spectrogram encoder, got {self.audio_config.encoding_config=}"
        )
        assert self.audio_config.transcription_delay_ms is not None

        # streaming pad tokens consist of silence we pad on left + delay tokens
        stream_pad_prefix_len = self.audio_config.n_left_pad_tokens + self.audio_config.get_num_delay_tokens(
            transcription_delay_ms
        )
        tokens = [self.streaming_pad] * stream_pad_prefix_len

        return tokens

    def _encode_audio_tokens(self, signal_length: int) -> list[int]:
        # for spectrogram-based models, the waveform is downsampled by the hop_length when computing the log-mel
        if signal_length % self.encoding_config.hop_length != 0:
            signal_length = math.ceil(signal_length / self.encoding_config.hop_length - 1)
        else:
            signal_length = signal_length // self.encoding_config.hop_length

        num_audio_tokens = math.ceil(signal_length / self.audio_config.audio_length_per_tok)
        tokens = [self.begin_audio_token] + [self.audio_token] * num_audio_tokens

        return tokens

    def encode_audio(self, audio: Audio, transcription_delay_ms: float | None = None) -> AudioEncoding:
        r"""Encode an audio optionally with transcription delay."""
        audio.resample(self.audio_config.sampling_rate)
        audio.audio_array = self.pad(audio.audio_array, self.audio_config.sampling_rate, transcription_delay_ms)

        if self.audio_config.transcription_format == TranscriptionFormat.STREAMING:
            tokens = self.encode_streaming_tokens(transcription_delay_ms)
        else:
            tokens = self._encode_audio_tokens(audio.audio_array.shape[0])

        return AudioEncoding(
            tokens=tokens,
            audio=audio,
        )

    def _encode_audio_tokens_for_speech_request(self, num_audio_tokens: int) -> list[int]:
        r"""Build the token sequence for a speech request's audio segment.

        Args:
            num_audio_tokens: Number of audio placeholder tokens to emit.

        Returns:
            List of token IDs: [BEGIN_AUDIO, AUDIO * `num_audio_tokens`].
        """
        tokens = []
        tokens.append(self.begin_audio_token)
        tokens.extend([self.audio_token] * num_audio_tokens)
        return tokens

    def _get_num_audio_token_for_speech_request(self, audio_length: int) -> int:
        r"""Compute the number of audio tokens needed for a given audio length.

        Args:
            audio_length: Number of audio samples.

        Returns:
            Number of audio tokens: one per started block of `raw_audio_length_per_tok` samples,
            plus 1 for END_OUTPUT_AUDIO.
        """
        stride = self.audio_config.raw_audio_length_per_tok
        return math.ceil(audio_length / stride) + 1  # +1 for eoa (END_OUTPUT_AUDIO)

    def encode_audio_for_speech_request(self, audio: Audio | None, voice: str | None) -> AudioEncoding:
        r"""Encode audio or voice preset into an AudioEncoding for speech synthesis.

        Either `audio` (reference audio for voice cloning) or `voice` (preset name)
        must be provided. When `audio` is given it takes precedence.

        Args:
            audio: Reference audio waveform, or `None` to use a voice preset.
            voice: Preset voice name (e.g. 'Neutral Male', 'Neutral Female'), or `None` when using ref audio.

        Returns:
            AudioEncoding containing the token sequence and optional audio data.
        """
        if audio is None and voice is None:
            raise InvalidRequestException("Either audio or voice must be defined to encode speech.")

        if audio is not None:
            audio.resample(self.audio_config.sampling_rate)
            num_audio_tokens = self._get_num_audio_token_for_speech_request(len(audio.audio_array))
        else:
            if self.audio_config.voice_num_audio_tokens is None:
                raise UnsupportedTokenizerFeatureException(
                    "Preset voices are not configured for this audio configuration."
                )
            if voice not in self.audio_config.voice_num_audio_tokens:
                raise InvalidRequestException(
                    f"Unknown voice, expected one of {list(self.audio_config.voice_num_audio_tokens)}."
                )
            num_audio_tokens = self.audio_config.voice_num_audio_tokens[voice]
        if self.special_ids.begin_audio is None:
            raise UnsupportedTokenizerFeatureException(
                "Audio encoder does not provide the begin_audio marker required for speech."
            )
        if self.special_ids.audio is None:
            raise UnsupportedTokenizerFeatureException(
                "Audio encoder does not provide the audio marker required for speech."
            )
        tokens = self._encode_audio_tokens_for_speech_request(num_audio_tokens)

        return AudioEncoding(
            tokens=tokens,
            audio=audio,
        )

    def _encode_audio_chunk(self, content: AudioChunk) -> AudioEncoding:
        audio = Audio.from_audio_chunk(content)
        return self.encode_audio(audio)

    def _encode_audio_url_chunk(self, content: AudioURLChunk) -> AudioEncoding:
        url_type = content.get_url_type()

        if url_type == AudioURLType.file_uri:
            audio = Audio.from_file(content.url)
        elif url_type == AudioURLType.url:
            audio = Audio.from_url(content.url)
        else:
            audio = Audio.from_base64(content.url)

        return self.encode_audio(audio)

    def __call__(self, content: AudioChunk | AudioURLChunk) -> AudioEncoding:
        r"""Call the encoder on an audio chunk or URL chunk.

        Args:
            content: Audio or URL chunk to encode.

        Returns:
            Encoded audio data and tokens.
        """
        if isinstance(content, AudioURLChunk):
            return self._encode_audio_url_chunk(content)
        elif isinstance(content, AudioChunk):
            return self._encode_audio_chunk(content)
        else:
            raise ValueError(f"Unsupported content type: {type(content)}")

    @property
    def audio_token(self) -> int:
        r"""Get the audio token."""
        assert self.special_ids.audio is not None, f"{self.special_ids.audio=} must be set."
        return self.special_ids.audio

    @property
    def begin_audio_token(self) -> int:
        r"""Get the begin audio token."""
        assert self.special_ids.begin_audio is not None, f"{self.special_ids.begin_audio=} must be set."
        return self.special_ids.begin_audio

    @property
    def streaming_pad(self) -> int:
        r"""Get the streaming pad token."""
        assert self.special_ids.streaming_pad is not None, f"{self.special_ids.streaming_pad=} must be set."
        return self.special_ids.streaming_pad

    @property
    def text_to_audio_token(self) -> int:
        r"""Get the `text_to_audio` token."""
        assert self.special_ids.text_to_audio is not None, f"{self.special_ids.text_to_audio=} must be set."
        return self.special_ids.text_to_audio

    @property
    def audio_to_text_token(self) -> int:
        r"""Get the `audio_to_text` token."""
        assert self.special_ids.audio_to_text is not None, f"{self.special_ids.audio_to_text=} must be set."
        return self.special_ids.audio_to_text
