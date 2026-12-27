r"""Tests for the `MistralTokenizer` façade: round trips, loading, decode, chat forwarding and FIM."""

import copy
import json
import multiprocessing
import pickle
import shutil
from collections.abc import Callable
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from PIL import Image

from mistral_common.exceptions import (
    InvalidAssistantMessageException,
    InvalidRequestException,
    TokenizerException,
)
from mistral_common.protocol.fim.request import FIMRequest
from mistral_common.protocol.instruct.chunk import (
    AudioChunk,
    AudioURL,
    AudioURLChunk,
    ImageChunk,
    ImageURL,
    ImageURLChunk,
    TextChunk,
)
from mistral_common.protocol.instruct.messages import (
    AssistantMessage,
    ChatMessage,
    SystemMessage,
    ToolMessage,
    UserMessage,
)
from mistral_common.protocol.instruct.normalize import InstructRequestNormalizer
from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.protocol.instruct.tool_calls import FunctionCall, ToolCall
from mistral_common.protocol.instruct.validator import MistralRequestValidatorV3, ValidationMode, get_validator
from mistral_common.protocol.speech.request import SpeechRequest
from mistral_common.protocol.transcription.request import TranscriptionRequest
from mistral_common.tokens.tokenizers.base import (
    InstructRequest,
    MediaEncodingPolicy,
    SpecialTokenPolicy,
    SpecialTokens,
    Tokenized,
    TokenizerVersion,
)
from mistral_common.tokens.tokenizers.instruct import (
    InstructTokenizerV1,
    InstructTokenizerV3,
    InstructTokenizerV11,
    InstructTokenizerV13,
    InstructTokenizerV15,
)
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
from tests.unit.tokens.tokenizers.instruct.test_audio import (
    SYNTHETIC_V7_INSTRUCT,
    build_synthetic_v7_audio_tokenizer,
    valid_transcription_request,
)
from tests.utils.special_tokens import get_special_tokens, quick_vocab
from tests.utils.tokenized import assert_tokenized_equal, decode_keep

BUNDLED_TOKENIZERS = [
    "tokenizer.model.v1",
    "mistral_instruct_tokenizer_240216.model.v2",
    "mistral_instruct_tokenizer_240323.model.v3",
    "mistral_instruct_tokenizer_241114.model.v7",
    "mistral_instruct_tokenizer_241114.model.v7m1",
    "tekken_240718.json",
    "tekken_240911.json",
]

ROUND_TRIPS = pytest.mark.parametrize(
    "round_trip", [lambda t: pickle.loads(pickle.dumps(t)), copy.deepcopy], ids=["pickle", "deepcopy"]
)

REQUEST: ChatCompletionRequest = ChatCompletionRequest(
    model="test-model",
    messages=[UserMessage(content="Hello world"), AssistantMessage(content="Hi!"), UserMessage(content="Bye")],
)


class _CustomValidator(MistralRequestValidatorV3):
    pass


class _CustomNormalizer(InstructRequestNormalizer):
    pass


@pytest.mark.parametrize("tokenizer_file", BUNDLED_TOKENIZERS)
@ROUND_TRIPS
def test_bundled_tokenizer_round_trip(
    tokenizer_file: str, round_trip: Callable[[MistralTokenizer], MistralTokenizer]
) -> None:
    tokenizer = MistralTokenizer.from_file(MistralTokenizer._data_path() / tokenizer_file, ValidationMode.serving)
    expected = tokenizer.encode_chat_completion(REQUEST, media_encoding_policy=MediaEncodingPolicy.TOKENIZED).tokens

    restored = round_trip(tokenizer)

    assert restored is not tokenizer
    assert restored.mode == ValidationMode.serving
    assert restored.instruct_tokenizer.tokenizer.version == tokenizer.instruct_tokenizer.tokenizer.version
    assert (
        restored.encode_chat_completion(REQUEST, media_encoding_policy=MediaEncodingPolicy.TOKENIZED).tokens == expected
    )
    assert restored.decode(expected) == tokenizer.decode(expected)


@pytest.mark.parametrize("tokenizer_file", ["mistral_instruct_tokenizer_241114.model.v7m1", "tekken_240911.json"])
@ROUND_TRIPS
def test_image_tokenizer_round_trip(
    tokenizer_file: str, round_trip: Callable[[MistralTokenizer], MistralTokenizer]
) -> None:
    tokenizer = MistralTokenizer.from_file(MistralTokenizer._data_path() / tokenizer_file)
    image = Image.new("RGB", (40, 24), "red")
    request: ChatCompletionRequest = ChatCompletionRequest(
        messages=[UserMessage(content=[TextChunk(text="Describe"), ImageChunk(image=image)])]
    )
    expected = tokenizer.encode_chat_completion(request, media_encoding_policy=MediaEncodingPolicy.TOKENIZED)

    restored = round_trip(tokenizer).encode_chat_completion(
        request, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
    )

    assert restored.tokens == expected.tokens
    assert len(restored.images) == len(expected.images) == 1
    np.testing.assert_array_equal(restored.images[0], expected.images[0])


@ROUND_TRIPS
def test_audio_tokenizer_round_trip(round_trip: Callable[[MistralTokenizer], MistralTokenizer]) -> None:
    # Built in memory, so the tokenizer has no source file to reload from.
    tokenizer = build_synthetic_v7_audio_tokenizer(SYNTHETIC_V7_INSTRUCT)
    request = valid_transcription_request()
    expected = tokenizer.encode_transcription(request)

    restored = round_trip(tokenizer).encode_transcription(request)

    assert restored.tokens == expected.tokens
    assert len(restored.audios) == len(expected.audios) == 1
    np.testing.assert_array_equal(restored.audios[0].audio_array, expected.audios[0].audio_array)


@ROUND_TRIPS
def test_round_trip_keeps_custom_validator_and_normalizer(
    round_trip: Callable[[MistralTokenizer], MistralTokenizer],
) -> None:
    loaded = MistralTokenizer.from_file(MistralTokenizer._data_path() / "mistral_instruct_tokenizer_240323.model.v3")
    tokenizer = MistralTokenizer(
        loaded.instruct_tokenizer,
        validator=_CustomValidator(
            mode=ValidationMode.serving,
            image_config=None,
            audio_config=None,
            special_tokens=loaded.instruct_tokenizer.tokenizer.special_tokens,
        ),
        request_normalizer=_CustomNormalizer(
            UserMessage, AssistantMessage, ToolMessage, SystemMessage, InstructRequest, None
        ),
    )

    restored = round_trip(tokenizer)

    assert type(restored._instruct_request_validator) is _CustomValidator
    assert type(restored._instruct_request_normalizer) is _CustomNormalizer
    assert restored.mode == ValidationMode.serving
    assert (
        restored.encode_chat_completion(REQUEST, media_encoding_policy=MediaEncodingPolicy.TOKENIZED).tokens
        == tokenizer.encode_chat_completion(REQUEST, media_encoding_policy=MediaEncodingPolicy.TOKENIZED).tokens
    )


@pytest.mark.parametrize("tokenizer_file", ["tokenizer.model.v1", "tekken_240911.json"])
@pytest.mark.parametrize("lose_source", ["file_removed", "cwd_changed"])
@ROUND_TRIPS
def test_round_trip_without_the_source_file(
    tokenizer_file: str,
    lose_source: str,
    round_trip: Callable[[MistralTokenizer], MistralTokenizer],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shutil.copy(MistralTokenizer._data_path() / tokenizer_file, tmp_path / tokenizer_file)
    monkeypatch.chdir(tmp_path)
    tokenizer = MistralTokenizer.from_file(tokenizer_file)
    expected = tokenizer.encode_chat_completion(REQUEST, media_encoding_policy=MediaEncodingPolicy.TOKENIZED).tokens

    if lose_source == "file_removed":
        (tmp_path / tokenizer_file).unlink()
    else:
        (tmp_path / "elsewhere").mkdir()
        monkeypatch.chdir(tmp_path / "elsewhere")

    assert (
        round_trip(tokenizer)
        .encode_chat_completion(REQUEST, media_encoding_policy=MediaEncodingPolicy.TOKENIZED)
        .tokens
        == expected
    )


# fmt: off
_V1_SPM_TEST_TOKENS = [1, 733, 16289, 28793, 17121, 22526, 13, 13, 28708, 733, 28748, 16289, 28793]
_V3_TEKKEN_FINETUNING_TOKENS = [1091, 3174, 3074, 1093, 126205, 1267, 1097, 1766, 1047, 3174, 3074, 1093]
_V3_SPM_WITH_SUFFIX_TOKENS = [1, 13, 1575, 1032, 1416, 1055, 11, 1569, 1053, 29500]
_V3_TEKKEN_WITH_SUFFIX_TOKENS = [1, 16, 3004, 1261, 1867, 1289, 14, 3149, 1284, 1040]
_V3_SPM_WITHOUT_SUFFIX_TOKENS = [1, 13, 11, 1569, 1053, 29500]
# fmt: on

_V1_SPM_TEST_EXPECTED = Tokenized(tokens=_V1_SPM_TEST_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED)
_V3_TEKKEN_FINETUNING_EXPECTED = Tokenized(
    tokens=_V3_TEKKEN_FINETUNING_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_V3_SPM_WITH_SUFFIX_EXPECTED = Tokenized(
    tokens=_V3_SPM_WITH_SUFFIX_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_V3_TEKKEN_WITH_SUFFIX_EXPECTED = Tokenized(
    tokens=_V3_TEKKEN_WITH_SUFFIX_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_V3_SPM_WITHOUT_SUFFIX_EXPECTED = Tokenized(
    tokens=_V3_SPM_WITHOUT_SUFFIX_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)

_DECODE_PROMPT = "This is a complicated te$t, ain't it?"
_DECODED_PROMPT_TEXT = "This is a complicated te$t, ain't it?"
_V3_SPM_PLAIN_KEEP_TEXT = "▁This▁is▁a▁complicated▁te$t,▁ain't▁it?"
_V3_SPM_BOS_EOS_KEEP_TEXT = "<s>▁This▁is▁a▁complicated▁te$t,▁ain't▁it?</s>"
_V3_TEKKEN_BOS_EOS_KEEP_TEXT = "<s>This is a complicated te$t, ain't it?</s>"
_PICKLED_DECODE_TEXT = "[INST] SYSTEM\n\na [/INST]"
_V3_SPM_WITH_SUFFIX_TEXT = "<s>[SUFFIX]return▁a▁+▁b[PREFIX]▁def▁f("
_V3_TEKKEN_WITH_SUFFIX_TEXT = "<s>[SUFFIX]return a + b[PREFIX]def f("
_V3_SPM_WITHOUT_SUFFIX_TEXT = "<s>[SUFFIX][PREFIX]▁def▁f("

_DECODE_SPECIAL_TOKENS_MESSAGE = r"^Decoding `tokens` that contain special tokens"
_FIM_MISSING_MARKERS_MESSAGE = (
    r"^FIM is not supported by this tokenizer: missing special tokens \[PREFIX\], \[SUFFIX\]\.$"
)
_UNRECOGNIZED_FILE_MESSAGE = r"^Unrecognized tokenizer file: .+[/\\]tokenizer\.json$"
_MULTIMODAL_SPM_MESSAGE = r"^Multimodal tokenizer is currently only supported for tekken$"


@pytest.fixture(scope="module")
def v1_tokenizer() -> MistralTokenizer:
    r"""Bundled v1 SentencePiece façade."""
    return MistralTokenizer.v1()


@pytest.fixture(scope="module")
def v2_tokenizer() -> MistralTokenizer:
    r"""Bundled v2 SentencePiece façade (no [PREFIX]/[SUFFIX] markers)."""
    return MistralTokenizer.v2()


@pytest.fixture(scope="module")
def v3_spm_tokenizer() -> MistralTokenizer:
    r"""Bundled v3 SentencePiece façade."""
    return MistralTokenizer.v3(is_tekken=False)


@pytest.fixture(scope="module")
def v3_tekken_tokenizer() -> MistralTokenizer:
    r"""Bundled v3 Tekken façade."""
    return MistralTokenizer.v3(is_tekken=True)


def _fake_download_tokenizer_from_hf_hub(
    repo_id: str,
    token: bool | str | None = None,
    revision: str | None = None,
    force_download: bool = False,
    local_files_only: bool = False,
) -> str:
    r"""Return the bundled file for the two known repositories."""
    if repo_id == "mistralai/Mistral-7B-Instruct-v0.1":
        return str(MistralTokenizer._data_path() / "tokenizer.model.v1")
    elif repo_id == "mistralai/Pixtral-Large-Instruct-2411":
        return str(MistralTokenizer._data_path() / "tekken_240911.json")
    else:
        raise ValueError(f"Unknown repo_id: {repo_id}")


def _worker_decode_function(
    tokenizer_instance_and_token_ids_and_validation_mode: tuple[MistralTokenizer, list[int], ValidationMode],
) -> str:
    r"""Decode in a worker process, checking the pickled validation mode."""
    tokenizer_instance, token_ids, validation_mode = tokenizer_instance_and_token_ids_and_validation_mode
    assert tokenizer_instance._instruct_request_validator._mode == validation_mode
    return tokenizer_instance.decode(tokens=token_ids)


def _build_mocks() -> tuple[MagicMock, MagicMock, MagicMock]:
    r"""Build the validator, normalizer and encoder mocks for a façade."""
    validator = MagicMock()
    validator.mode = ValidationMode.test
    validator.validate_request.side_effect = lambda request: request
    normalizer = MagicMock()
    normalizer.from_chat_completion_request.return_value = InstructRequest(messages=[UserMessage(content="a")])
    encoder = MagicMock()
    return validator, normalizer, encoder


def _write_tekken_file(directory: Path, file_name: str, version: TokenizerVersion) -> Path:
    r"""Write a Tekken file. Synthetic formatting-only tokenizer; its IDs are not released-vocabulary evidence."""
    path = directory / file_name
    payload: dict[str, object] = {
        "config": {
            "pattern": r".+",
            "default_vocab_size": 256 + 100,
            "default_num_special_tokens": 100,
            "version": version.value,
        },
        "vocab": quick_vocab(),
        "special_tokens": get_special_tokens(tokenizer_version=version),
    }
    if version.supports_model_settings:
        payload["model_settings_builder"] = {}
    path.write_text(json.dumps(obj=payload), encoding="utf-8")
    return path


def _build_with_suffix_request() -> FIMRequest:
    r"""Build a FIM request with both prompt and suffix."""
    return FIMRequest(prompt="def f(", suffix="return a + b")


def _build_without_suffix_request() -> FIMRequest:
    r"""Build a FIM request with a prompt only."""
    return FIMRequest(prompt="def f(")


@pytest.mark.parametrize(
    argnames="repo_id, expected_type",
    argvalues=[
        pytest.param("mistralai/Mistral-7B-Instruct-v0.1", InstructTokenizerV1, id="v1-spm"),
        pytest.param("mistralai/Pixtral-Large-Instruct-2411", InstructTokenizerV3, id="v3-tekken-mm"),
    ],
)
def test_from_hf_hub(repo_id: str, expected_type: type) -> None:
    r"""Load the bundled file the mocked Hub download returns for each repository."""
    with patch(
        target="mistral_common.tokens.tokenizers.mistral.download_tokenizer_from_hf_hub",
        new=_fake_download_tokenizer_from_hf_hub,
    ):
        tokenizer = MistralTokenizer.from_hf_hub(repo_id=repo_id)
    assert type(tokenizer.instruct_tokenizer) is expected_type


def test_from_hf_hub_forwards_arguments() -> None:
    r"""Forward exactly the five download arguments and the mode to the loader."""
    with patch(
        target="mistral_common.tokens.tokenizers.mistral.download_tokenizer_from_hf_hub",
        return_value=str(MistralTokenizer._data_path() / "tokenizer.model.v1"),
    ) as download:
        tokenizer = MistralTokenizer.from_hf_hub(
            repo_id="mistralai/Mistral-7B-Instruct-v0.1",
            token="t",
            revision="r",
            force_download=True,
            local_files_only=True,
            mode=ValidationMode.serving,
        )
    download.assert_called_once_with(
        repo_id="mistralai/Mistral-7B-Instruct-v0.1",
        token="t",
        revision="r",
        force_download=True,
        local_files_only=True,
    )
    assert tokenizer.mode == ValidationMode.serving


@pytest.mark.parametrize(
    argnames="version, expected_type",
    argvalues=[
        pytest.param(TokenizerVersion.v11, InstructTokenizerV11, id="v11"),
        pytest.param(TokenizerVersion.v13, InstructTokenizerV13, id="v13"),
        pytest.param(TokenizerVersion.v15, InstructTokenizerV15, id="v15"),
    ],
)
def test_from_file(version: TokenizerVersion, expected_type: type, tmp_path: Path) -> None:
    r"""Dispatch a synthetic Tekken file of each later version to its instruct tokenizer class."""
    path = _write_tekken_file(directory=tmp_path, file_name="tekken.json", version=version)
    tokenizer = MistralTokenizer.from_file(tokenizer_filename=path)
    assert type(tokenizer.instruct_tokenizer) is expected_type
    assert tokenizer.version == version


def test_from_file_rejected(tmp_path: Path) -> None:
    r"""Reject a valid Tekken file whose name marks neither backend."""
    path = _write_tekken_file(directory=tmp_path, file_name="tokenizer.json", version=TokenizerVersion.v11)
    with pytest.raises(expected_exception=TokenizerException, match=_UNRECOGNIZED_FILE_MESSAGE):
        MistralTokenizer.from_file(tokenizer_filename=path)


@pytest.mark.parametrize(
    argnames="source, target, match",
    argvalues=[
        pytest.param(
            "tokenizer.model.v1",
            "tokenizer.model.v1m1",
            r"needs to be >= v3 for images, got v1",
            id="v1m1-spm",
        ),
        pytest.param(
            "mistral_instruct_tokenizer_240216.model.v2",
            "tokenizer.model.v2m1",
            r"needs to be >= v3 for images, got v2",
            id="v2m1-spm",
        ),
        pytest.param(
            "mistral_instruct_tokenizer_241114.model.v7",
            "tokenizer.model.v13",
            r"v13 requires a Tekkenizer",
            id="v13-spm",
        ),
    ],
)
def test_from_file_rejects_unsupported_sentencepiece_file(tmp_path: Path, source: str, target: str, match: str) -> None:
    r"""Reject SentencePiece files declaring unsupported image or v13 versions."""
    path = tmp_path / target
    shutil.copy(src=MistralTokenizer._data_path() / source, dst=path)

    with pytest.raises(expected_exception=TokenizerException, match=match):
        MistralTokenizer.from_file(tokenizer_filename=str(path))


def test_from_file_rejects_audio_before_v7(tmp_path: Path) -> None:
    r"""Reject a Tekken file declaring audio support below v7."""
    data = json.loads(s=(MistralTokenizer._data_path() / "tekken_240718.json").read_text(encoding="utf-8"))
    data["audio"] = {
        "sampling_rate": 16000,
        "frame_rate": 12.5,
        "audio_encoding_config": {"num_mel_bins": 128, "hop_length": 160, "window_size": 400},
    }
    path = tmp_path / "tekken.json"
    path.write_text(data=json.dumps(obj=data), encoding="utf-8")

    with pytest.raises(expected_exception=TokenizerException, match=r"needs to be >= v7 for audio, got v3"):
        MistralTokenizer.from_file(tokenizer_filename=str(path))


def test_v3_rejected() -> None:
    r"""Reject a SentencePiece multimodal v3 tokenizer."""
    with pytest.raises(expected_exception=ValueError, match=_MULTIMODAL_SPM_MESSAGE):
        MistralTokenizer.v3(is_tekken=False, is_mm=True)


@pytest.mark.parametrize(
    argnames="tokenizer_file, validation_mode, token_ids, expected_text",
    argvalues=[
        pytest.param(
            "tokenizer.model.v1",
            ValidationMode.test,
            _V1_SPM_TEST_TOKENS,
            _PICKLED_DECODE_TEXT,
            id="v1-spm-test",
        ),
        pytest.param(
            "tekken_240911.json",
            ValidationMode.finetuning,
            _V3_TEKKEN_FINETUNING_TOKENS,
            _PICKLED_DECODE_TEXT,
            id="v3-tekken-finetuning",
        ),
    ],
)
def test_pickle_with_multiprocessing(
    tokenizer_file: str,
    validation_mode: ValidationMode,
    token_ids: list[int],
    expected_text: str,
) -> None:
    r"""Reconstruct the façade in a worker process and decode the pinned tokens there."""
    tokenizer = MistralTokenizer.from_file(
        tokenizer_filename=str(MistralTokenizer._data_path() / tokenizer_file), mode=validation_mode
    )
    with multiprocessing.Pool(processes=2) as pool:
        results = pool.map(func=_worker_decode_function, iterable=[(tokenizer, token_ids, validation_mode)])
    assert results == [expected_text]


@pytest.mark.parametrize(
    argnames="config, expected_version",
    argvalues=[
        pytest.param("v1", TokenizerVersion.v1, id="v1"),
        pytest.param("v3_spm", TokenizerVersion.v3, id="v3-spm"),
    ],
)
def test_version(request: pytest.FixtureRequest, config: str, expected_version: TokenizerVersion) -> None:
    r"""The façade, instruct and raw tokenizer versions agree."""
    tokenizer: MistralTokenizer = request.getfixturevalue(argname=f"{config}_tokenizer")
    assert (
        tokenizer.version
        == tokenizer.instruct_tokenizer.version
        == tokenizer.instruct_tokenizer.tokenizer.version
        == expected_version
    )


@pytest.mark.parametrize(
    argnames="mode",
    argvalues=[
        pytest.param(ValidationMode.serving, id="serving"),
        pytest.param(ValidationMode.finetuning, id="finetuning"),
        pytest.param(ValidationMode.test, id="test"),
    ],
)
def test_mode(mode: ValidationMode) -> None:
    r"""The façade mode delegates to the validator."""
    tokenizer = MistralTokenizer.from_file(
        tokenizer_filename=str(MistralTokenizer._data_path() / "tokenizer.model.v1"), mode=mode
    )
    assert tokenizer.mode == tokenizer._instruct_request_validator.mode == mode


@pytest.mark.parametrize(
    argnames="config, special_token_policy, bos_eos, expected_text",
    argvalues=[
        pytest.param("v3_spm", SpecialTokenPolicy.IGNORE, False, _DECODED_PROMPT_TEXT, id="v3-spm-plain-ignore"),
        pytest.param("v3_spm", SpecialTokenPolicy.KEEP, False, _V3_SPM_PLAIN_KEEP_TEXT, id="v3-spm-plain-keep"),
        pytest.param("v3_spm", SpecialTokenPolicy.RAISE, False, _DECODED_PROMPT_TEXT, id="v3-spm-plain-raise"),
        pytest.param("v3_spm", SpecialTokenPolicy.IGNORE, True, _DECODED_PROMPT_TEXT, id="v3-spm-bos-eos-ignore"),
        pytest.param("v3_spm", SpecialTokenPolicy.KEEP, True, _V3_SPM_BOS_EOS_KEEP_TEXT, id="v3-spm-bos-eos-keep"),
        pytest.param("v3_tekken", SpecialTokenPolicy.IGNORE, False, _DECODED_PROMPT_TEXT, id="v3-tekken-plain-ignore"),
        pytest.param("v3_tekken", SpecialTokenPolicy.KEEP, False, _DECODED_PROMPT_TEXT, id="v3-tekken-plain-keep"),
        pytest.param("v3_tekken", SpecialTokenPolicy.RAISE, False, _DECODED_PROMPT_TEXT, id="v3-tekken-plain-raise"),
        pytest.param("v3_tekken", SpecialTokenPolicy.IGNORE, True, _DECODED_PROMPT_TEXT, id="v3-tekken-bos-eos-ignore"),
        pytest.param(
            "v3_tekken", SpecialTokenPolicy.KEEP, True, _V3_TEKKEN_BOS_EOS_KEEP_TEXT, id="v3-tekken-bos-eos-keep"
        ),
    ],
)
def test_decode(
    request: pytest.FixtureRequest,
    config: str,
    special_token_policy: SpecialTokenPolicy,
    bos_eos: bool,
    expected_text: str,
) -> None:
    r"""Decode the prompt under each policy at all three layers."""
    tokenizer: MistralTokenizer = request.getfixturevalue(argname=f"{config}_tokenizer")
    tokens = tokenizer.instruct_tokenizer.tokenizer.encode(s=_DECODE_PROMPT, bos=bos_eos, eos=bos_eos)
    assert tokenizer.decode(tokens=tokens, special_token_policy=special_token_policy) == expected_text
    instruct_text = tokenizer.instruct_tokenizer.decode(tokens=tokens, special_token_policy=special_token_policy)
    assert instruct_text == expected_text
    raw_text = tokenizer.instruct_tokenizer.tokenizer.decode(tokens=tokens, special_token_policy=special_token_policy)
    assert raw_text == expected_text


@pytest.mark.parametrize(
    argnames="config, expected_exception, expected_message",
    argvalues=[
        pytest.param("v3_spm", ValueError, _DECODE_SPECIAL_TOKENS_MESSAGE, id="v3-spm-bos-eos-raise"),
        pytest.param("v3_tekken", ValueError, _DECODE_SPECIAL_TOKENS_MESSAGE, id="v3-tekken-bos-eos-raise"),
    ],
)
def test_decode_rejected(
    request: pytest.FixtureRequest,
    config: str,
    expected_exception: type[Exception],
    expected_message: str,
) -> None:
    r"""Reject RAISE decoding of control-bearing tokens at the façade."""
    tokenizer: MistralTokenizer = request.getfixturevalue(argname=f"{config}_tokenizer")
    tokens = tokenizer.instruct_tokenizer.tokenizer.encode(s=_DECODE_PROMPT, bos=True, eos=True)
    with pytest.raises(expected_exception=expected_exception, match=expected_message):
        tokenizer.decode(tokens=tokens, special_token_policy=SpecialTokenPolicy.RAISE)


def test_encode_chat_completion() -> None:
    r"""Forward normalization, instruct validation, and encoding."""
    validator, normalizer, encoder = _build_mocks()
    tokenizer: MistralTokenizer = MistralTokenizer(
        instruct_tokenizer=encoder, validator=validator, request_normalizer=normalizer
    )
    request = ChatCompletionRequest(messages=[UserMessage(content="a")])
    result = tokenizer.encode_chat_completion(request=request, media_encoding_policy=MediaEncodingPolicy.TOKENIZED)
    normalizer.from_chat_completion_request.assert_called_once_with(request)
    validator.validate_request.assert_called_once_with(normalizer.from_chat_completion_request.return_value)
    encoder.encode_instruct.assert_called_once_with(
        normalizer.from_chat_completion_request.return_value,
        media_encoding_policy=MediaEncodingPolicy.TOKENIZED,
    )
    assert result is encoder.encode_instruct.return_value


def test_encode_chat_completion_serving_requires_model() -> None:
    r"""Reject a serving request without a model name before normalization."""
    _, normalizer, encoder = _build_mocks()
    tokenizer: MistralTokenizer = MistralTokenizer(
        instruct_tokenizer=encoder,
        validator=MistralRequestValidatorV3(
            mode=ValidationMode.serving,
            image_config=None,
            audio_config=None,
            special_tokens=frozenset(),
        ),
        request_normalizer=normalizer,
    )
    with pytest.raises(expected_exception=InvalidRequestException, match="Model name parameter is required"):
        tokenizer.encode_chat_completion(
            request=ChatCompletionRequest(messages=[UserMessage(content="a")]),
            media_encoding_policy=MediaEncodingPolicy.TOKENIZED,
        )
    normalizer.from_chat_completion_request.assert_not_called()
    encoder.encode_instruct.assert_not_called()


def test_encode_chat_completion_test_mode_allows_missing_model() -> None:
    r"""Allow a request without a model name in test mode."""
    validator, normalizer, encoder = _build_mocks()
    tokenizer: MistralTokenizer = MistralTokenizer(
        instruct_tokenizer=encoder, validator=validator, request_normalizer=normalizer
    )
    request = ChatCompletionRequest(messages=[UserMessage(content="a")])
    tokenizer.encode_chat_completion(request=request, media_encoding_policy=MediaEncodingPolicy.TOKENIZED)
    normalizer.from_chat_completion_request.assert_called_once_with(request)
    validator.validate_request.assert_called_once_with(normalizer.from_chat_completion_request.return_value)
    encoder.encode_instruct.assert_called_once_with(
        normalizer.from_chat_completion_request.return_value,
        media_encoding_policy=MediaEncodingPolicy.TOKENIZED,
    )


def _tool_call(call_id: str) -> ToolCall:
    r"""Build a tool call with the given id."""
    return ToolCall(id=call_id, function=FunctionCall(name="f", arguments="{}"))


def _tokenizer_for_version(version: TokenizerVersion, mode: ValidationMode, tmp_path: Path) -> MistralTokenizer:
    r"""Build a real MistralTokenizer for any tokenizer version v3+."""
    if version == TokenizerVersion.v3:
        return MistralTokenizer.from_file(
            MistralTokenizer._data_path() / "mistral_instruct_tokenizer_240323.model.v3", mode
        )
    if version == TokenizerVersion.v7:
        return MistralTokenizer.from_file(
            MistralTokenizer._data_path() / "mistral_instruct_tokenizer_241114.model.v7", mode
        )
    path = _write_tekken_file(directory=tmp_path, file_name=f"tekken_{version.value}.json", version=version)
    return MistralTokenizer.from_file(tokenizer_filename=path, mode=mode)


@pytest.mark.parametrize(
    argnames="split_messages, merged_messages",
    argvalues=[
        pytest.param(
            [
                UserMessage(content="Hello"),
                AssistantMessage(content="Hi"),
                AssistantMessage(content=""),
                AssistantMessage(content="How can I help?"),
                UserMessage(content="Thanks"),
            ],
            [
                UserMessage(content="Hello"),
                AssistantMessage(content="Hi\n\nHow can I help?"),
                UserMessage(content="Thanks"),
            ],
            id="empty-assistant-between-assistants",
        ),
        pytest.param(
            [
                UserMessage(content="Hello"),
                AssistantMessage(tool_calls=[_tool_call(call_id="aaaaaaaaa")]),
                AssistantMessage(tool_calls=[_tool_call(call_id="bbbbbbbbb")]),
                ToolMessage(content="1", tool_call_id="aaaaaaaaa"),
                ToolMessage(content="2", tool_call_id="bbbbbbbbb"),
            ],
            [
                UserMessage(content="Hello"),
                AssistantMessage(tool_calls=[_tool_call(call_id="aaaaaaaaa"), _tool_call(call_id="bbbbbbbbb")]),
                ToolMessage(content="1", tool_call_id="aaaaaaaaa"),
                ToolMessage(content="2", tool_call_id="bbbbbbbbb"),
            ],
            id="tool-calls-split-over-assistants",
        ),
    ],
)
@pytest.mark.parametrize(
    argnames="version",
    argvalues=[
        TokenizerVersion.v3,
        TokenizerVersion.v7,
        TokenizerVersion.v11,
        TokenizerVersion.v13,
        TokenizerVersion.v15,
    ],
    ids=lambda v: v.value,
)
def test_encode_chat_completion_validates_merged_messages(
    version: TokenizerVersion, split_messages: list[ChatMessage], merged_messages: list[ChatMessage], tmp_path: Path
) -> None:
    r"""Validate consecutive assistant messages once merged, and encode them as the merged turn."""
    tokenizer = _tokenizer_for_version(version=version, mode=ValidationMode.test, tmp_path=tmp_path)
    split = tokenizer.encode_chat_completion(
        request=ChatCompletionRequest(messages=split_messages),
        media_encoding_policy=MediaEncodingPolicy.TOKENIZED,
    )
    merged = tokenizer.encode_chat_completion(
        request=ChatCompletionRequest(messages=merged_messages),
        media_encoding_policy=MediaEncodingPolicy.TOKENIZED,
    )
    assert split.tokens == merged.tokens


@pytest.mark.parametrize(
    argnames="version",
    argvalues=[
        TokenizerVersion.v3,
        TokenizerVersion.v7,
        TokenizerVersion.v11,
        TokenizerVersion.v13,
        TokenizerVersion.v15,
    ],
    ids=lambda v: v.value,
)
def test_encode_chat_completion_split_assistant_content_and_tool_calls(
    version: TokenizerVersion, tmp_path: Path
) -> None:
    r"""Reject merged assistant with both content and tool_calls on v3, accept on v7+."""
    tokenizer = _tokenizer_for_version(version=version, mode=ValidationMode.test, tmp_path=tmp_path)
    split_request = ChatCompletionRequest[ChatMessage](
        messages=[
            UserMessage(content="Hello"),
            AssistantMessage(content="Calling tool"),
            AssistantMessage(tool_calls=[_tool_call(call_id="aaaaaaaaa")]),
            ToolMessage(content="1", tool_call_id="aaaaaaaaa"),
        ]
    )
    if version < TokenizerVersion.v7:
        with pytest.raises(
            expected_exception=InvalidAssistantMessageException,
            match="either content or tool_calls, but not both",
        ):
            tokenizer.encode_chat_completion(request=split_request, media_encoding_policy=MediaEncodingPolicy.TOKENIZED)
    else:
        merged_request = ChatCompletionRequest[ChatMessage](
            messages=[
                UserMessage(content="Hello"),
                AssistantMessage(content="Calling tool", tool_calls=[_tool_call(call_id="aaaaaaaaa")]),
                ToolMessage(content="1", tool_call_id="aaaaaaaaa"),
            ]
        )
        assert (
            tokenizer.encode_chat_completion(
                request=split_request, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
            ).tokens
            == tokenizer.encode_chat_completion(
                request=merged_request, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
            ).tokens
        )


def _build_surrogate_request() -> ChatCompletionRequest:
    r"""Build a request with a lone surrogate escape in tool metadata, arguments and result."""
    arguments = '{"text": "nice \\ud83d"}'
    return ChatCompletionRequest.from_openai(
        messages=[
            {"role": "user", "content": "q"},
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "abcdefg01",
                        "type": "function",
                        "function": {"name": "f", "arguments": arguments},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "abcdefg01", "content": arguments},
        ],
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "f",
                    "description": "nice \ud83d",
                    "parameters": {
                        "type": "object",
                        "properties": {"text": {"type": "string", "description": "nice \ud83d"}},
                    },
                },
            }
        ],
    )


@pytest.mark.parametrize(
    ("version", "backend"),
    [
        pytest.param(TokenizerVersion.v2, None, id="v2"),
        pytest.param(TokenizerVersion.v3, "spm", id="v3-spm"),
        pytest.param(TokenizerVersion.v3, "tekken", id="v3-tekken"),
        pytest.param(TokenizerVersion.v7, None, id="v7"),
        pytest.param(TokenizerVersion.v11, None, id="v11"),
        pytest.param(TokenizerVersion.v13, None, id="v13"),
        pytest.param(TokenizerVersion.v15, None, id="v15"),
    ],
)
def test_encode_chat_completion_escapes_unpaired_surrogates(
    version: TokenizerVersion, backend: str | None, tmp_path: Path
) -> None:
    r"""Keep lone surrogate escapes in tool definitions, calls and JSON results."""
    if version == TokenizerVersion.v2:
        tokenizer = MistralTokenizer.v2()
    elif version == TokenizerVersion.v3 and backend == "tekken":
        tokenizer = MistralTokenizer.v3(is_tekken=True)
    else:
        tokenizer = _tokenizer_for_version(version=version, mode=ValidationMode.test, tmp_path=tmp_path)

    tokenized = tokenizer.encode_chat_completion(
        request=_build_surrogate_request(), media_encoding_policy=MediaEncodingPolicy.TOKENIZED
    )
    decoded = tokenizer.decode(tokens=tokenized.tokens, special_token_policy=SpecialTokenPolicy.KEEP)

    assert decoded.count(r"\ud83d") == 4
    assert "\ufffd" not in decoded
    assert decoded.encode("utf-8").decode("utf-8") == decoded


@pytest.mark.parametrize(
    argnames="config, request_builder, expected, expected_text",
    argvalues=[
        pytest.param(
            "v3_spm",
            _build_with_suffix_request,
            _V3_SPM_WITH_SUFFIX_EXPECTED,
            _V3_SPM_WITH_SUFFIX_TEXT,
            id="v3-spm-with-suffix",
        ),
        pytest.param(
            "v3_tekken",
            _build_with_suffix_request,
            _V3_TEKKEN_WITH_SUFFIX_EXPECTED,
            _V3_TEKKEN_WITH_SUFFIX_TEXT,
            id="v3-tekken-with-suffix",
        ),
        pytest.param(
            "v3_spm",
            _build_without_suffix_request,
            _V3_SPM_WITHOUT_SUFFIX_EXPECTED,
            _V3_SPM_WITHOUT_SUFFIX_TEXT,
            id="v3-spm-without-suffix",
        ),
    ],
)
def test_encode_fim(
    request: pytest.FixtureRequest,
    config: str,
    request_builder: Callable[[], FIMRequest],
    expected: Tokenized,
    expected_text: str,
) -> None:
    r"""Encode a FIM request through the public façade, pinning tokens and KEEP text."""
    tokenizer: MistralTokenizer = request.getfixturevalue(argname=f"{config}_tokenizer")
    tokenized = tokenizer.encode_fim(request=request_builder())
    assert_tokenized_equal(actual=tokenized, expected=expected)
    assert decode_keep(tokenizer=tokenizer, tokenized=tokenized) == expected_text


@pytest.mark.parametrize(
    argnames="tokenizer_fixture",
    argvalues=[
        pytest.param("v1_tokenizer", id="v1"),
        pytest.param("v2_tokenizer", id="v2"),
    ],
)
def test_encode_fim_missing_markers_rejected(request: pytest.FixtureRequest, tokenizer_fixture: str) -> None:
    r"""Reject FIM requests at the public façade when the tokenizer lacks `[PREFIX]`/`[SUFFIX]`."""
    tokenizer: MistralTokenizer = request.getfixturevalue(argname=tokenizer_fixture)
    with pytest.raises(expected_exception=InvalidRequestException, match=_FIM_MISSING_MARKERS_MESSAGE):
        tokenizer.encode_fim(request=_build_with_suffix_request())


def test_encode_chat_completion_rejects_invalid_media_encoding_policy() -> None:
    r"""Reject an invalid `media_encoding_policy` before normalization or validation."""
    validator, normalizer, encoder = _build_mocks()
    tokenizer: MistralTokenizer = MistralTokenizer(
        instruct_tokenizer=encoder, validator=validator, request_normalizer=normalizer
    )
    request = ChatCompletionRequest(messages=[UserMessage(content="a")])
    with pytest.raises(expected_exception=ValueError, match=r"Invalid MediaEncodingPolicy"):
        tokenizer.encode_chat_completion(
            request=request,
            media_encoding_policy="bogus",  # type: ignore[arg-type]
        )
    normalizer.from_chat_completion_request.assert_not_called()
    validator.validate_request.assert_not_called()
    encoder.encode_instruct.assert_not_called()


@pytest.mark.parametrize(
    argnames="tokenizer_file, policy, expected_text",
    argvalues=[
        pytest.param(
            "tekken_240911.json",
            MediaEncodingPolicy.PLACEHOLDER,
            "<s>[INST][IMG]Compare with[IMG][IMG][/INST]Done</s>[INST][IMG]One more[/INST]",
            id="v3-tekken-mm",
        ),
        pytest.param(
            "mistral_instruct_tokenizer_241114.model.v7m1",
            "placeholder",
            "<s>[INST][IMG]▁Compare▁with[IMG][IMG][/INST]▁Done</s>[INST][IMG]▁One▁more[/INST]",
            id="v7m1-spm-mm-str",
        ),
    ],
)
@pytest.mark.usefixtures("forbid_media_io")
def test_encode_chat_completion_image_placeholder_skips_io_and_decoding(
    tokenizer_file: str,
    policy: MediaEncodingPolicy | str,
    expected_text: str,
) -> None:
    r"""Emit a single `[IMG]` token per image chunk without decoding or I/O in `PLACEHOLDER` mode."""
    tokenizer = MistralTokenizer.from_file(MistralTokenizer._data_path() / tokenizer_file)
    image = Image.new("RGB", (40, 24), "red")
    request: ChatCompletionRequest = ChatCompletionRequest(
        messages=[
            UserMessage(
                content=[
                    ImageChunk(image=image),
                    TextChunk(text="Compare with"),
                    ImageURLChunk(image_url=ImageURL(url="https://nonexistent.invalid/image.png")),
                    ImageURLChunk(image_url=ImageURL(url="file:///nonexistent/path/image.png")),
                ]
            ),
            AssistantMessage(content="Done"),
            UserMessage(
                content=[
                    TextChunk(text="One more"),
                    ImageURLChunk(image_url=ImageURL(url="https://nonexistent.invalid/second.png")),
                ]
            ),
        ]
    )

    tokenized = tokenizer.encode_chat_completion(
        request=request,
        media_encoding_policy=policy,  # type: ignore[arg-type]
    )

    assert tokenized.media_encoding_policy == MediaEncodingPolicy.PLACEHOLDER
    assert tokenized.images == []
    assert tokenized.audios == []
    text = decode_keep(tokenizer=tokenizer, tokenized=tokenized)
    assert "[IMG_BREAK]" not in text
    assert "[IMG_END]" not in text
    assert text == expected_text


@pytest.mark.usefixtures("forbid_media_io")
def test_encode_chat_completion_audio_placeholder_skips_io_and_decoding() -> None:
    r"""Emit a single `[AUDIO]` token per audio chunk without decoding or I/O in `PLACEHOLDER` mode."""
    tokenizer = build_synthetic_v7_audio_tokenizer(SYNTHETIC_V7_INSTRUCT)
    request: ChatCompletionRequest = ChatCompletionRequest(
        messages=[
            UserMessage(
                content=[
                    AudioChunk(input_audio=b"not-valid-audio-bytes"),
                    TextChunk(text="a"),
                    AudioURLChunk(audio_url=AudioURL(url="https://nonexistent.invalid/audio.wav")),
                    AudioURLChunk(audio_url=AudioURL(url="file:///nonexistent/path/audio.wav")),
                ]
            ),
            AssistantMessage(content="c"),
            UserMessage(content=[TextChunk(text="b"), AudioChunk(input_audio="!!!not-base64!!!")]),
        ]
    )

    tokenized = tokenizer.encode_chat_completion(
        request=request,
        media_encoding_policy=MediaEncodingPolicy.PLACEHOLDER,
    )

    assert tokenized.media_encoding_policy == MediaEncodingPolicy.PLACEHOLDER
    assert tokenized.images == []
    assert tokenized.audios == []
    text = decode_keep(tokenizer=tokenizer, tokenized=tokenized)
    assert "[BEGIN_AUDIO]" not in text
    assert text == "<s>[INST][AUDIO]a[AUDIO][AUDIO][/INST]c</s>[INST]b[AUDIO][/INST]"


def test_encode_fim_v3_missing_special_tokens_raises_invalid_request() -> None:
    r"""Reject `encode_fim` on a v3+ validator lacking `[PREFIX]`/`[SUFFIX]` with `InvalidRequestException`."""
    _, normalizer, encoder = _build_mocks()
    validator = get_validator(
        TokenizerVersion.v3,
        ValidationMode.serving,
        image_config=None,
        audio_config=None,
        special_tokens=frozenset({SpecialTokens.bos, SpecialTokens.eos}),
    )
    tokenizer: MistralTokenizer = MistralTokenizer(
        instruct_tokenizer=encoder, validator=validator, request_normalizer=normalizer
    )
    with pytest.raises(InvalidRequestException, match=r"FIM is not supported by this tokenizer"):
        tokenizer.encode_fim(request=_build_with_suffix_request())
    encoder.encode_fim.assert_not_called()


@pytest.mark.parametrize(
    ("method_name", "validator_method", "request_obj"),
    [
        pytest.param(
            "encode_transcription",
            "validate_transcription_request",
            TranscriptionRequest(audio=b"audio", language=None),
            id="transcription",
        ),
        pytest.param(
            "encode_speech_request",
            "validate_speech_request",
            SpeechRequest(input="hello", voice="preset"),
            id="speech",
        ),
    ],
)
def test_encode_audio_requests_validate_before_encoding(
    method_name: str,
    validator_method: str,
    request_obj: TranscriptionRequest | SpeechRequest,
) -> None:
    r"""Forward audio requests through the validator before calling the encoder."""
    validator, normalizer, encoder = _build_mocks()
    getattr(validator, validator_method).return_value = request_obj
    tokenizer: MistralTokenizer = MistralTokenizer(
        instruct_tokenizer=encoder, validator=validator, request_normalizer=normalizer
    )

    result = getattr(tokenizer, method_name)(request_obj)

    getattr(validator, validator_method).assert_called_once_with(request_obj)
    getattr(encoder, method_name).assert_called_once_with(request_obj)
    assert result is getattr(encoder, method_name).return_value
