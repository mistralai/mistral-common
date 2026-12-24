import logging
import re
from pathlib import Path
from typing import Iterator

from mistral_common.exceptions import HfHubException, MistralCommonException
from mistral_common.tokens.tokenizers.base import TokenizerVersion
from mistral_common.tokens.tokenizers.image import MultiModalVersion

_hub_installed: bool
try:
    import huggingface_hub
    import huggingface_hub.constants
    import huggingface_hub.errors

    # `huggingface_hub.utils.httpx` re-exports the HTTP module the hub raises network
    # errors from (httpx on 1.x, httpx2 on 2.x), so one HTTPError type covers both stacks.
    from huggingface_hub.utils import httpx as _hub_httpx

    _hub_installed = True
except ImportError:
    _hub_installed = False

logger = logging.getLogger(__name__)


def _assert_hub_installed() -> None:
    if not _hub_installed:
        raise ImportError(
            "Please install the `huggingface_hub` package to use this method.\n"
            "Run `pip install mistral-common[hf-hub]` to install it."
        )


def chunks(lst: list[str], chunk_size: int) -> Iterator[list[str]]:
    r"""Chunk a list into smaller lists of a given size.

    Args:
        lst: The list to chunk.
        chunk_size: The size of each chunk.

    Returns:
        An iterator over the chunks.

    Examples:
        >>> all_chunks = list(chunks([1, 2, 3, 4, 5], 2))
    """
    for i in range(0, len(lst), chunk_size):
        yield lst[i : i + chunk_size]


def list_local_hf_repo_files(repo_id: str, revision: str | None, cache_dir: str | Path | None = None) -> list[str]:
    r"""List the files of a locally cached Hugging Face repo.

    Reads directly from the Hugging Face cache directory without network
    access. Branch/tag revisions are resolved to commit hashes via the refs.

    Args:
        repo_id: The Hugging Face repo ID.
        revision: Git branch, tag, or commit hash. If `None`, the default
            revision (usually "main") is used.
        cache_dir: Directory where the repo is cached. If `None`, uses the
            default Hugging Face cache.

    Returns:
        The paths of the files in the repo snapshot, relative to the repo root as
        on the Hub, or an empty list if the repo or revision is not cached locally.

    Raises:
        ImportError: If `huggingface_hub` is not installed.
    """
    _assert_hub_installed()

    cache_root = Path(cache_dir) if cache_dir is not None else Path(huggingface_hub.constants.HF_HUB_CACHE)
    repo_cache = cache_root / huggingface_hub.constants.REPO_ID_SEPARATOR.join(["models", *repo_id.split("/")])

    if revision is None:
        revision = huggingface_hub.constants.DEFAULT_REVISION
    if not revision:
        return []

    # Snapshots are keyed by commit hash, so resolve a branch/tag revision (e.g. "main") via `refs`.
    revision_file = repo_cache / "refs" / revision
    if revision_file.is_file():
        revision = revision_file.read_text().strip()

    revision_dir = repo_cache / "snapshots" / revision
    if revision_dir.is_dir():
        return [path.relative_to(revision_dir).as_posix() for path in revision_dir.rglob("*") if path.is_file()]

    return []


def _filter_valid_tokenizer_files(files: list[str]) -> list[tuple[str, str]]:
    r"""Filter the valid tokenizer files from a list of files.

    Args:
        files: The list of files to filter.

    Returns:
        The list of tuples of file names and paths to the valid tokenizer files.
    """
    valid_tokenizer_files = []

    instruct_versions = list(TokenizerVersion.__members__)
    mm_versions = list(MultiModalVersion.__members__) + [""]  # allow no mm version
    sentencepiece_suffixes = [f".model.{v}{m}" for v in instruct_versions for m in mm_versions] + [".model"]

    for file in files:
        pathlib_file = Path(file)
        file_name = pathlib_file.name
        suffix = "".join(pathlib_file.suffixes)
        if file_name == "tekken.json":
            valid_tokenizer_files.append((file_name, file))
        elif suffix in sentencepiece_suffixes:
            valid_tokenizer_files.append((file_name, file))

    return valid_tokenizer_files


def _natural_sort_key(name: str) -> tuple[str | int, ...]:
    r"""Sort key that compares the digit runs of `name` as numbers, so `v13` sorts after `v7`."""
    return tuple(int(part) if part.isdecimal() else part for part in re.split(r"(\d+)", name))


def get_one_valid_tokenizer_file(files: list[str]) -> str:
    r"""Get one valid tokenizer file from a list of files.

    Valid files are `tekken.json` or sentencepiece files with a known version
    suffix. If multiple valid files exist, `tekken.json` wins; otherwise the
    last one in sorted order is chosen with a warning. Numbers in the file
    names are compared numerically, so `.model.v13` wins over `.model.v7`.

    Args:
        files: The list of file paths to choose from.

    Returns:
        The path to the selected tokenizer file.

    Raises:
        ValueError: If no valid tokenizer file is found.
    """
    valid_tokenizer_file_names_and_files = _filter_valid_tokenizer_files(files)

    if len(valid_tokenizer_file_names_and_files) == 0:
        raise ValueError("No tokenizer file found.")
    if len(valid_tokenizer_file_names_and_files) > 1:
        for file_name, tokenizer_file in valid_tokenizer_file_names_and_files:
            if "tekken.json" == file_name:
                return tokenizer_file
        tokenizer_file = sorted(valid_tokenizer_file_names_and_files, key=lambda x: _natural_sort_key(x[0]))[-1][1]
        logger.warning(f"Multiple valid tokenizer files found. Using {tokenizer_file}.")
    else:
        tokenizer_file = valid_tokenizer_file_names_and_files[0][1]

    return tokenizer_file


def _format_hub_error_message(e: Exception) -> str:
    r"""Build an anonymized error message for a Hugging Face Hub or HTTP error.

    Args:
        e: The caught Hugging Face Hub or HTTP exception.

    Returns:
        An anonymized error message without repository identifiers, revisions, URLs, or payloads.
    """
    if isinstance(e, huggingface_hub.errors.GatedRepoError):
        return "Access to the Hugging Face Hub repository is gated or requires authentication."
    if isinstance(e, huggingface_hub.errors.RepositoryNotFoundError):
        return "Hugging Face Hub repository not found."
    if isinstance(e, huggingface_hub.errors.RevisionNotFoundError):
        return "Hugging Face Hub revision not found."
    if isinstance(e, huggingface_hub.errors.RemoteEntryNotFoundError):
        return "Tokenizer file not found in the Hugging Face Hub repository."
    if isinstance(e, huggingface_hub.errors.DisabledRepoError):
        return "Access to the Hugging Face Hub repository is disabled."
    if isinstance(e, huggingface_hub.errors.LocalEntryNotFoundError):
        return "Tokenizer file not found in the local Hugging Face Hub cache."
    if isinstance(e, huggingface_hub.errors.OfflineModeIsEnabled):
        return "Offline mode is enabled for the Hugging Face Hub."
    if isinstance(e, (huggingface_hub.errors.HfHubHTTPError, _hub_httpx.HTTPStatusError)):
        response = getattr(e, "response", None)
        status_code = getattr(response, "status_code", None)
        if isinstance(status_code, int):
            return f"Hugging Face Hub request failed with HTTP {status_code}."
        return "Hugging Face Hub request failed."
    if isinstance(e, _hub_httpx.TimeoutException):
        return "Timed out while connecting to the Hugging Face Hub."
    return "Could not connect to the Hugging Face Hub."


def download_tokenizer_from_hf_hub(
    repo_id: str,
    cache_dir: str | Path | None = None,
    token: bool | str | None = None,
    revision: str | None = None,
    force_download: bool = False,
    local_files_only: bool = False,
) -> str:
    r"""Download the tokenizer file of a Mistral model from the Hugging Face Hub.

    See [here](https://huggingface.co/mistralai/models) for a list of our OSS models.

    Note:
        You need to install the `huggingface_hub` package to use this method.

        Please run `pip install mistral-common[hf-hub]` to install it.

    Args:
        repo_id: The Hugging Face repo ID, e.g. "mistralai/Mistral-Small-2411".
        cache_dir: Directory where the tokenizer is cached. If `None`, uses the
            default Hugging Face cache.
        token: Hugging Face access token for private repos. If `True`, uses the
            locally logged-in token. If `None`, uses no token.
        revision: Git branch, tag, or commit hash to download. If `None`, uses
            the default revision.
        force_download: If `True`, re-downloads the tokenizer even if it is
            already cached.
        local_files_only: If `True`, only uses the local cache and never hits
            the network; fails if the tokenizer is not cached.

    Returns:
        The downloaded tokenizer local path for the given model ID.

    Raises:
        ImportError: If `huggingface_hub` is not installed.
        ValueError: If `force_download` and `local_files_only` are both `True`, or
            no valid tokenizer file exists in the repo.
        FileNotFoundError: If local files were required but none were found
            in the cache.
        HfHubException: If a Hugging Face Hub or network error occurs and no
            local cached files can be used, or downloading the tokenizer file
            fails.
        MistralCommonException: If an unexpected error occurs while listing the
            repo files on the Hugging Face Hub.
    """
    _assert_hub_installed()

    if force_download and local_files_only:
        raise ValueError("You cannot force the download of the tokenizer if you only want to use local files.")

    if not local_files_only:
        try:
            hf_api = huggingface_hub.HfApi()
            repo_files = hf_api.list_repo_files(repo_id, revision=revision, token=token)
            local_files_only = False
        except (_hub_httpx.HTTPError, huggingface_hub.errors.OfflineModeIsEnabled) as e:
            if force_download:
                raise HfHubException(_format_hub_error_message(e=e)) from None

            repo_files = list_local_hf_repo_files(repo_id=repo_id, revision=revision, cache_dir=cache_dir)
            if len(repo_files) == 0:
                raise HfHubException(_format_hub_error_message(e=e)) from None

            local_files_only = True
            logger.info("Could not connect to the Hugging Face Hub. Using local files only.")
        except Exception as e:
            raise MistralCommonException(
                "Something went wrong while listing the files of the Hugging Face repo."
            ) from e
    else:
        repo_files = list_local_hf_repo_files(repo_id=repo_id, revision=revision, cache_dir=cache_dir)
        if len(repo_files) == 0:
            raise FileNotFoundError(
                "No local files found for the repo ID and revision. Please check the repo ID and"
                " the revision or try to download the tokenizer without setting `local_files_only` to `True`."
            )

    try:
        tokenizer_file = get_one_valid_tokenizer_file(files=repo_files)
    except ValueError:
        raise ValueError("No valid tokenizer file found in the repo.")

    if local_files_only:
        cached_path = huggingface_hub.try_to_load_from_cache(
            repo_id=repo_id, filename=tokenizer_file, cache_dir=cache_dir, revision=revision
        )
        if isinstance(cached_path, str):
            return cached_path

    try:
        tokenizer_path = huggingface_hub.hf_hub_download(
            repo_id=repo_id,
            cache_dir=cache_dir,
            filename=tokenizer_file,
            token=token,
            revision=revision,
            local_files_only=local_files_only,
            force_download=force_download,
        )
    except (
        _hub_httpx.HTTPError,
        huggingface_hub.errors.OfflineModeIsEnabled,
        huggingface_hub.errors.LocalEntryNotFoundError,
    ) as e:
        raise HfHubException(_format_hub_error_message(e=e)) from None
    return tokenizer_path
