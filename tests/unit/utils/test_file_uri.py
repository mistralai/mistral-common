import pytest

from mistral_common.utils.file_uri import file_uri_to_path


@pytest.mark.parametrize(
    "uri",
    [
        pytest.param(r"file://C:\my clips\clip.wav", id="backslashes"),
        pytest.param("file://C:/my clips/clip.wav", id="slashes"),
        pytest.param(r"file://C:\my clips/clip.wav", id="mixed-separators"),
        pytest.param("file://C:/my%20clips/clip.wav", id="percent-encoded"),
        pytest.param(r"FILE://C:\my clips\clip.wav", id="upper-case-scheme"),
    ],
)
def test_file_uri_to_path_reads_drive_letter_host_as_path(uri: str) -> None:
    r"""Accept what `f"file://{path}"` gives on Windows, whatever platform runs the test."""
    assert file_uri_to_path(uri=uri) == file_uri_to_path(uri="file:///C:/my%20clips/clip.wav")


@pytest.mark.parametrize(
    "uri",
    [
        pytest.param("file://remote-host/clip.wav", id="host"),
        pytest.param("file://c/clip.wav", id="one-letter-host"),
        pytest.param("file://c:80/clip.wav", id="one-letter-host-with-port"),
        pytest.param(r"file://\\server\share\clip.wav", id="unc-path"),
    ],
)
def test_file_uri_to_path_rejects_remote_host(uri: str) -> None:
    r"""Only a drive letter is exempt from the local host check."""
    with pytest.raises(ValueError, match=r"^Unsupported file URI host: only local files are supported\.$"):
        file_uri_to_path(uri=uri)
