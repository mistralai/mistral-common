import re
from urllib.parse import urlparse
from urllib.request import url2pathname

_DRIVE_LETTER_AS_HOST = re.compile(r"file://[a-z]:[/\\]", re.IGNORECASE)


def file_uri_to_path(uri: str) -> str:
    r"""Return the local path that a file URI points to.

    A drive letter in the host position is read as the start of the path, following the WHATWG URL
    Standard: `file://C:\clip.wav` and `file://C:/clip.wav` both mean `file:///C:/clip.wav`. This is
    what `f"file://{path}"` produces on Windows.

    Args:
        uri: The URI, starting with `file://` in any case.

    Returns:
        The percent-decoded path, in the syntax of the current platform.

    Raises:
        ValueError: If the URI points to a non-local host.
        OSError: If the platform cannot express the URI as a path.

    Examples:
        >>> from pathlib import Path
        >>> Path(file_uri_to_path(uri="file:///clips/my%20clip.wav")).name
        'my clip.wav'
        >>> file_uri_to_path(uri=r"file://C:\clip.wav") == file_uri_to_path(uri="file:///C:/clip.wav")
        True
        >>> file_uri_to_path(uri="file://remote-host/clip.wav")
        Traceback (most recent call last):
        ...
        ValueError: Unsupported file URI host: only local files are supported.
    """
    if _DRIVE_LETTER_AS_HOST.match(uri):
        uri = "file:///" + uri[len("file://") :].replace("\\", "/")
    parsed = urlparse(uri)
    if parsed.netloc not in ("", "localhost"):
        raise ValueError("Unsupported file URI host: only local files are supported.")
    return url2pathname(parsed.path)
