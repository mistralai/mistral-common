import logging
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import MagicMock, patch

import huggingface_hub
import pytest
from huggingface_hub.utils import httpx as hub_httpx

from mistral_common.exceptions import HfHubException, MistralCommonException
from mistral_common.tokens.tokenizers.utils import (
    download_tokenizer_from_hf_hub,
    get_one_valid_tokenizer_file,
    list_local_hf_repo_files,
)

_REPO_ID = "mistralai/Mistral-7B-v0.1"
_COMMIT = "RANDOM_REVISION"
_SECRET_TOKEN = "hf_secret_token_123"
_HUB_URL = f"https://huggingface.co/api/models/{_REPO_ID}/revision/{_COMMIT}?token={_SECRET_TOKEN}"


def _hub_request() -> hub_httpx.Request:
    return hub_httpx.Request("GET", _HUB_URL, headers={"Authorization": f"Bearer {_SECRET_TOKEN}"})


def _hub_response(status_code: int) -> hub_httpx.Response:
    return hub_httpx.Response(
        status_code,
        request=_hub_request(),
        text=f"error for {_REPO_ID}@{_COMMIT} with {_SECRET_TOKEN}",
    )


_NETWORK_ERRORS = [
    pytest.param(
        hub_httpx.ConnectError(
            f"connection failed for {_HUB_URL} ({_REPO_ID} {_COMMIT} {_SECRET_TOKEN})",
            request=_hub_request(),
        ),
        "Could not connect to the Hugging Face Hub.",
        id="connect-error",
    ),
    pytest.param(
        hub_httpx.ReadTimeout(
            f"timed out for {_HUB_URL} ({_REPO_ID} {_COMMIT} {_SECRET_TOKEN})",
            request=_hub_request(),
        ),
        "Timed out while connecting to the Hugging Face Hub.",
        id="read-timeout",
    ),
    pytest.param(
        huggingface_hub.errors.OfflineModeIsEnabled(
            f"offline mode for {_HUB_URL} ({_REPO_ID} {_COMMIT} {_SECRET_TOKEN})"
        ),
        "Offline mode is enabled for the Hugging Face Hub.",
        id="offline-mode",
    ),
]

_HUB_HTTP_ERRORS = [
    pytest.param(
        huggingface_hub.errors.RepositoryNotFoundError(
            f"404 Repository Not Found for {_HUB_URL}",
            response=_hub_response(404),
        ),
        "Hugging Face Hub repository not found.",
        id="repo-not-found",
    ),
    pytest.param(
        huggingface_hub.errors.RevisionNotFoundError(
            f"404 Revision Not Found for {_HUB_URL}",
            response=_hub_response(404),
        ),
        "Hugging Face Hub revision not found.",
        id="revision-not-found",
    ),
    pytest.param(
        huggingface_hub.errors.GatedRepoError(
            f"401 Cannot access gated repo {_HUB_URL}",
            response=_hub_response(401),
        ),
        "Access to the Hugging Face Hub repository is gated or requires authentication.",
        id="gated-401",
    ),
    pytest.param(
        huggingface_hub.errors.DisabledRepoError(
            f"403 Disabled repo {_HUB_URL}",
            response=_hub_response(403),
        ),
        "Access to the Hugging Face Hub repository is disabled.",
        id="disabled-403",
    ),
    pytest.param(
        huggingface_hub.errors.HfHubHTTPError(
            f"403 Forbidden for {_HUB_URL}",
            response=_hub_response(403),
        ),
        "Hugging Face Hub request failed with HTTP 403.",
        id="forbidden-403",
    ),
    pytest.param(
        huggingface_hub.errors.HfHubHTTPError(
            f"500 Internal Server Error for {_HUB_URL}",
            response=_hub_response(500),
        ),
        "Hugging Face Hub request failed with HTTP 500.",
        id="server-error-500",
    ),
    pytest.param(
        hub_httpx.HTTPStatusError(
            f"502 Bad Gateway for {_HUB_URL}",
            request=_hub_request(),
            response=_hub_response(502),
        ),
        "Hugging Face Hub request failed with HTTP 502.",
        id="http-status-error-502",
    ),
]

_DOWNLOAD_ERRORS = [
    pytest.param(
        huggingface_hub.errors.RemoteEntryNotFoundError(
            f"404 Entry Not Found for {_HUB_URL}",
            response=_hub_response(404),
        ),
        "Tokenizer file not found in the Hugging Face Hub repository.",
        id="remote-entry-not-found",
    ),
    pytest.param(
        huggingface_hub.errors.LocalEntryNotFoundError(
            f"Cannot find {_REPO_ID}@{_COMMIT} at {_HUB_URL} with {_SECRET_TOKEN}"
        ),
        "Tokenizer file not found in the local Hugging Face Hub cache.",
        id="local-entry-not-found",
    ),
    *_NETWORK_ERRORS,
    *_HUB_HTTP_ERRORS,
]


def _assert_hf_hub_exception(raised: HfHubException, expected_message: str) -> None:
    assert type(raised) is HfHubException
    assert isinstance(raised, MistralCommonException)
    assert raised.__cause__ is None
    assert raised.__suppress_context__ is True
    assert str(raised) == expected_message
    for sensitive in (_REPO_ID, _COMMIT, _HUB_URL, _SECRET_TOKEN):
        assert sensitive not in str(raised)
        assert sensitive not in repr(raised)


def _cached_tokenizer_path(cache_dir: Path) -> Path:
    repo_folder = huggingface_hub.constants.REPO_ID_SEPARATOR.join(["models", *_REPO_ID.split("/")])
    return cache_dir / repo_folder / "snapshots" / _COMMIT / "tekken.json"


def _populate_hf_cache(cache_dir: Path) -> None:
    tokenizer_path = _cached_tokenizer_path(cache_dir=cache_dir)
    tokenizer_path.parent.mkdir(parents=True)
    tokenizer_path.write_text("{}")
    ref_file = tokenizer_path.parents[2] / "refs" / huggingface_hub.constants.DEFAULT_REVISION
    ref_file.parent.mkdir()
    ref_file.write_text(_COMMIT)


@pytest.fixture
def custom_cache(tmp_path: Path) -> Path:
    cache_dir = tmp_path / "custom_cache"
    _populate_hf_cache(cache_dir=cache_dir)
    return cache_dir


@pytest.fixture
def empty_default_cache(tmp_path: Path) -> Iterator[Path]:
    default_cache = tmp_path / "default_cache"
    default_cache.mkdir()
    with patch("huggingface_hub.constants.HF_HUB_CACHE", str(default_cache)):
        yield default_cache


@pytest.mark.usefixtures("empty_default_cache")
@pytest.mark.parametrize("cache_dir_type", [str, Path])
def test_list_local_hf_repo_files_reads_cache_dir(custom_cache: Path, cache_dir_type: type) -> None:
    files = list_local_hf_repo_files(repo_id=_REPO_ID, revision=None, cache_dir=cache_dir_type(custom_cache))
    assert files == ["tekken.json"]


@pytest.mark.usefixtures("custom_cache")
def test_list_local_hf_repo_files_defaults_to_hf_hub_cache(empty_default_cache: Path) -> None:
    assert list_local_hf_repo_files(repo_id=_REPO_ID, revision=None) == []

    _populate_hf_cache(cache_dir=empty_default_cache)
    assert list_local_hf_repo_files(repo_id=_REPO_ID, revision=None) == ["tekken.json"]


@pytest.mark.usefixtures("empty_default_cache")
def test_download_tokenizer_from_hf_hub_local_files_only_uses_cache_dir(custom_cache: Path) -> None:
    tokenizer_path = download_tokenizer_from_hf_hub(repo_id=_REPO_ID, cache_dir=custom_cache, local_files_only=True)
    assert Path(tokenizer_path) == _cached_tokenizer_path(cache_dir=custom_cache)


@pytest.mark.usefixtures("empty_default_cache")
def test_download_tokenizer_from_hf_hub_finds_cached_tokenizer_in_subfolder(custom_cache: Path) -> None:
    tokenizer_path = _cached_tokenizer_path(cache_dir=custom_cache)
    nested_path = tokenizer_path.parent / "original" / "tekken.json"
    nested_path.parent.mkdir()
    tokenizer_path.rename(nested_path)

    files = list_local_hf_repo_files(repo_id=_REPO_ID, revision=None, cache_dir=custom_cache)
    assert files == ["original/tekken.json"]
    downloaded_path = download_tokenizer_from_hf_hub(repo_id=_REPO_ID, cache_dir=custom_cache, local_files_only=True)
    assert Path(downloaded_path) == nested_path


@pytest.mark.parametrize("revision", [None, huggingface_hub.constants.DEFAULT_REVISION, _COMMIT])
@patch("huggingface_hub.hf_hub_download")
def test_download_tokenizer_from_hf_hub_local_files_only_skips_hf_hub_download(
    mock_hf_hub_download: MagicMock, revision: str | None, custom_cache: Path
) -> None:
    tokenizer_path = download_tokenizer_from_hf_hub(
        repo_id=_REPO_ID, cache_dir=custom_cache, revision=revision, local_files_only=True
    )
    assert Path(tokenizer_path) == _cached_tokenizer_path(cache_dir=custom_cache)
    mock_hf_hub_download.assert_not_called()


@pytest.mark.usefixtures("empty_default_cache")
@pytest.mark.parametrize(("network_error", "_expected_message"), _NETWORK_ERRORS)
@patch("huggingface_hub.HfApi.list_repo_files")
def test_download_tokenizer_from_hf_hub_offline_fallback_uses_cache_dir(
    mock_list_repo_files: MagicMock, network_error: Exception, _expected_message: str, custom_cache: Path
) -> None:
    mock_list_repo_files.side_effect = network_error

    tokenizer_path = download_tokenizer_from_hf_hub(repo_id=_REPO_ID, cache_dir=custom_cache)
    assert Path(tokenizer_path) == _cached_tokenizer_path(cache_dir=custom_cache)


@pytest.mark.usefixtures("empty_default_cache")
def test_download_tokenizer_from_hf_hub_falls_back_to_cache_on_real_connection_error(
    custom_cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("huggingface_hub.constants.ENDPOINT", "http://127.0.0.1:9")

    tokenizer_path = download_tokenizer_from_hf_hub(repo_id=_REPO_ID, cache_dir=custom_cache)
    assert Path(tokenizer_path) == _cached_tokenizer_path(cache_dir=custom_cache)


@pytest.mark.parametrize(("hub_error", "expected_message"), [*_NETWORK_ERRORS, *_HUB_HTTP_ERRORS])
@patch("huggingface_hub.HfApi.list_repo_files")
def test_download_tokenizer_from_hf_hub_force_download_raises_hf_hub_exception(
    mock_list_repo_files: MagicMock, hub_error: Exception, expected_message: str
) -> None:
    mock_list_repo_files.side_effect = hub_error

    with pytest.raises(HfHubException) as exc_info:
        download_tokenizer_from_hf_hub(repo_id=_REPO_ID, revision=_COMMIT, token=_SECRET_TOKEN, force_download=True)

    _assert_hf_hub_exception(raised=exc_info.value, expected_message=expected_message)


@pytest.mark.usefixtures("empty_default_cache")
@pytest.mark.parametrize(("network_error", "expected_message"), _NETWORK_ERRORS)
@patch("huggingface_hub.HfApi.list_repo_files")
def test_download_tokenizer_from_hf_hub_offline_without_cache_raises(
    mock_list_repo_files: MagicMock, network_error: Exception, expected_message: str
) -> None:
    mock_list_repo_files.side_effect = network_error

    with pytest.raises(HfHubException) as exc_info:
        download_tokenizer_from_hf_hub(repo_id=_REPO_ID, revision=_COMMIT, token=_SECRET_TOKEN)

    _assert_hf_hub_exception(raised=exc_info.value, expected_message=expected_message)

    with pytest.raises(FileNotFoundError, match="No local files found for the repo ID and revision.") as local_exc:
        download_tokenizer_from_hf_hub(repo_id=_REPO_ID, revision=_COMMIT, local_files_only=True)

    assert _REPO_ID not in str(local_exc.value)
    assert _COMMIT not in str(local_exc.value)


@pytest.mark.usefixtures("empty_default_cache")
@pytest.mark.parametrize(("hub_error", "expected_message"), _HUB_HTTP_ERRORS)
@patch("huggingface_hub.HfApi.list_repo_files")
def test_download_tokenizer_from_hf_hub_http_error_falls_back_to_cache_or_raises_hf_hub_exception(
    mock_list_repo_files: MagicMock, hub_error: Exception, expected_message: str, custom_cache: Path
) -> None:
    mock_list_repo_files.side_effect = hub_error
    revision = huggingface_hub.constants.DEFAULT_REVISION

    tokenizer_path = download_tokenizer_from_hf_hub(repo_id=_REPO_ID, revision=revision, cache_dir=custom_cache)
    assert Path(tokenizer_path) == _cached_tokenizer_path(cache_dir=custom_cache)

    with pytest.raises(HfHubException) as exc_info:
        download_tokenizer_from_hf_hub(repo_id=_REPO_ID, revision=revision, token=_SECRET_TOKEN)

    _assert_hf_hub_exception(raised=exc_info.value, expected_message=expected_message)


@pytest.mark.parametrize(("download_error", "expected_message"), _DOWNLOAD_ERRORS)
@patch("huggingface_hub.hf_hub_download")
@patch("huggingface_hub.HfApi.list_repo_files", return_value=["tekken.json"])
def test_download_tokenizer_from_hf_hub_download_error_raises_hf_hub_exception(
    mock_list_repo_files: MagicMock,
    mock_hf_hub_download: MagicMock,
    download_error: Exception,
    expected_message: str,
) -> None:
    mock_hf_hub_download.side_effect = download_error

    with pytest.raises(HfHubException) as exc_info:
        download_tokenizer_from_hf_hub(repo_id=_REPO_ID, revision=_COMMIT, token=_SECRET_TOKEN)

    _assert_hf_hub_exception(raised=exc_info.value, expected_message=expected_message)


@pytest.mark.parametrize("force_download", [False, True])
@patch("huggingface_hub.HfApi.list_repo_files")
def test_download_tokenizer_from_hf_hub_unexpected_error_raises_general_error(
    mock_list_repo_files: MagicMock, force_download: bool
) -> None:
    mock_list_repo_files.side_effect = RuntimeError("boom")

    with pytest.raises(MistralCommonException, match="Something went wrong") as exc_info:
        download_tokenizer_from_hf_hub(repo_id=_REPO_ID, revision=_COMMIT, force_download=force_download)

    assert isinstance(exc_info.value.__cause__, RuntimeError)
    assert _REPO_ID not in str(exc_info.value)
    assert _COMMIT not in str(exc_info.value)


@pytest.mark.usefixtures("empty_default_cache")
@pytest.mark.parametrize(
    ("revision", "expected"),
    [
        (None, ["file2.txt", "tekken.json"]),
        (_COMMIT, ["file2.txt", "tekken.json"]),
        ("main", ["file2.txt", "tekken.json"]),
        ("release-branch", ["file2.txt", "tekken.json"]),
        ("non_existent_revision", []),
        ("", []),
    ],
    ids=["default-ref", "commit-hash", "default-branch-via-refs", "other-branch-via-refs", "unknown-revision", "empty"],
)
def test_list_local_hf_repo_files_resolves_revisions(
    custom_cache: Path, revision: str | None, expected: list[str]
) -> None:
    snapshot = _cached_tokenizer_path(cache_dir=custom_cache).parent
    (snapshot / "file2.txt").write_text("test")
    (_cached_tokenizer_path(cache_dir=custom_cache).parents[2] / "refs" / "release-branch").write_text(_COMMIT)
    assert sorted(list_local_hf_repo_files(repo_id=_REPO_ID, revision=revision, cache_dir=custom_cache)) == expected


def test_list_local_hf_repo_files_requires_huggingface_hub() -> None:
    with patch("mistral_common.tokens.tokenizers.utils._hub_installed", False):
        with pytest.raises(ImportError, match="huggingface_hub"):
            list_local_hf_repo_files(repo_id=_REPO_ID, revision=None)


def test_download_tokenizer_from_hf_hub_requires_huggingface_hub() -> None:
    with patch("mistral_common.tokens.tokenizers.utils._hub_installed", False):
        with pytest.raises(ImportError, match="huggingface_hub"):
            download_tokenizer_from_hf_hub(repo_id=_REPO_ID)


@pytest.mark.parametrize(
    ("files", "expected"),
    [
        ([], None),
        (["unvalid1.txt", "/path/to/tekken.json"], "/path/to/tekken.json"),
        (["unvalid1.txt", "tekken.json"], "tekken.json"),
        (["unvalid1.txt", "/tekken.json"], "/tekken.json"),
        (["unvalid1.txt", "sentencepiece.model"], "sentencepiece.model"),
        (["unvalid1.txt", "sentencepiece.model.v1"], "sentencepiece.model.v1"),
        (["unvalid1.txt", "/path/to/sentencepiece.model.v1", "sentencepiece.model.v1m1"], "sentencepiece.model.v1m1"),
        (
            ["unvalid1.txt", "/sentencepiece.model.v1", "/path/to/sentencepiece.model.v1m1"],
            "/path/to/sentencepiece.model.v1m1",
        ),
        (
            [
                "unvalid1.txt",
                "/sentencepiece.model.v1",
                "/path/to/sentencepiece.model.v1m1",
                "/sentencepiece.model.v1/tekken.json",
            ],
            "/sentencepiece.model.v1/tekken.json",
        ),
        (["unvalid1.txt", "sentencepiece.model", "sentencepiece.model.v1m1"], "sentencepiece.model.v1m1"),
        (["tokenizer.model.v7", "tokenizer.model.v13"], "tokenizer.model.v13"),
        (["tokenizer.model", "tokenizer.model.v3m1", "tokenizer.model.v15"], "tokenizer.model.v15"),
        (["unvalid1.txt", "unvalid2.txt"], None),
        (["unvalid1.txt", "sentencepiece.model.v99"], None),
    ],
    ids=[
        "empty",
        "tekken-with-dir",
        "tekken",
        "tekken-rooted",
        "spm",
        "spm-v1",
        "spm-v1-and-v1m1",
        "spm-v1-and-v1m1-absolute",
        "tekken-in-subdir-wins",
        "spm-and-v1m1",
        "v13-beats-v7",
        "v15-beats-v3m1",
        "no-valid-file",
        "unknown-version-suffix",
    ],
)
def test_get_one_valid_tokenizer_file_selects(files: list[str], expected: str | None) -> None:
    if expected is None:
        with pytest.raises(ValueError, match="No tokenizer file found"):
            get_one_valid_tokenizer_file(files=files)
    else:
        assert get_one_valid_tokenizer_file(files=files) == expected


def test_get_one_valid_tokenizer_file_warns_when_multiple_non_tekken_files(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(level=logging.WARNING, logger="mistral_common.tokens.tokenizers.utils"):
        selected = get_one_valid_tokenizer_file(files=["sentencepiece.model", "sentencepiece.model.v1m1"])
    assert selected == "sentencepiece.model.v1m1"
    assert "Multiple valid tokenizer files found. Using sentencepiece.model.v1m1." in caplog.text


def test_get_one_valid_tokenizer_file_prefers_tekken_without_warning(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(level=logging.WARNING, logger="mistral_common.tokens.tokenizers.utils"):
        selected = get_one_valid_tokenizer_file(files=["sentencepiece.model", "tekken.json"])
    assert selected == "tekken.json"
    assert "Multiple valid tokenizer files found" not in caplog.text


@pytest.mark.parametrize(
    ("files", "expected"),
    [
        ([], None),
        (["unvalid1.txt", "path/to/tekken.json"], "path/to/tekken.json"),
        (["unvalid1.txt", "tekken.json"], "tekken.json"),
        (["unvalid1.txt", "sentencepiece.model"], "sentencepiece.model"),
        (["unvalid1.txt", "sentencepiece.model.v1"], "sentencepiece.model.v1"),
        (["unvalid1.txt", "sentencepiece.model.v1", "sentencepiece.model.v1m1"], "sentencepiece.model.v1m1"),
        (
            [
                "unvalid1.txt",
                "sentencepiece.model.v1",
                "sentencepiece.model.v1m1",
                "sentencepiece.model.v1/tekken.json",
            ],
            "sentencepiece.model.v1/tekken.json",
        ),
        (["unvalid1.txt", "sentencepiece.model", "sentencepiece.model.v1m1"], "sentencepiece.model.v1m1"),
        (["unvalid1.txt", "unvalid2.txt"], None),
    ],
    ids=[
        "empty",
        "tekken-with-dir",
        "tekken",
        "spm",
        "spm-v1",
        "spm-v1-and-v1m1",
        "tekken-in-subdir-wins",
        "spm-and-v1m1",
        "no-valid-file",
    ],
)
@patch("huggingface_hub.hf_hub_download")
@patch("huggingface_hub.HfApi.list_repo_files")
def test_download_tokenizer_from_hf_hub_selects_file_and_forwards_arguments(
    mock_list_repo_files: MagicMock, mock_hf_hub_download: MagicMock, files: list[str], expected: str | None
) -> None:
    mock_list_repo_files.return_value = files
    if expected is None:
        with pytest.raises(ValueError, match="No valid tokenizer file found in the repo.") as exc_info:
            download_tokenizer_from_hf_hub(
                repo_id=_REPO_ID, token=None, revision=None, local_files_only=False, force_download=False
            )
        assert _REPO_ID not in str(exc_info.value)
        mock_hf_hub_download.assert_not_called()
        return
    mock_hf_hub_download.return_value = expected
    tokenizer = download_tokenizer_from_hf_hub(
        repo_id=_REPO_ID, token=None, revision=None, local_files_only=False, force_download=False
    )
    assert tokenizer == expected
    mock_list_repo_files.assert_called_once_with(_REPO_ID, revision=None, token=None)
    mock_hf_hub_download.assert_called_once_with(
        repo_id=_REPO_ID,
        cache_dir=None,
        filename=expected,
        token=None,
        revision=None,
        local_files_only=False,
        force_download=False,
    )


def test_download_tokenizer_from_hf_hub_force_download_with_local_files_only_raises() -> None:
    with pytest.raises(
        ValueError, match="You cannot force the download of the tokenizer if you only want to use local files."
    ):
        download_tokenizer_from_hf_hub(repo_id=_REPO_ID, local_files_only=True, force_download=True)


@pytest.mark.usefixtures("custom_cache")
@patch("huggingface_hub.HfApi.list_repo_files")
def test_download_tokenizer_from_hf_hub_offline_fallback_uses_default_cache(
    mock_list_repo_files: MagicMock, empty_default_cache: Path
) -> None:
    mock_list_repo_files.side_effect = huggingface_hub.errors.OfflineModeIsEnabled("offline mode is enabled")
    _populate_hf_cache(cache_dir=empty_default_cache)

    tokenizer_path = download_tokenizer_from_hf_hub(repo_id=_REPO_ID, token=None, revision="main")
    assert Path(tokenizer_path) == _cached_tokenizer_path(cache_dir=empty_default_cache).resolve()
