"""The Downloader over HTTP: streams a URL to a file, with connect and read timeouts, so a
stalled transfer fails instead of hanging. A failed transfer leaves no file behind."""

from pathlib import Path

import httpx

from countersign_detector.ports import DownloadFailed

CONNECT_TIMEOUT_SECONDS = 30.0
READ_TIMEOUT_SECONDS = 120.0
_CHUNK_BYTES = 1 << 20


class HttpDownloader:
    def __init__(self, *, transport: httpx.BaseTransport | None = None) -> None:
        self._timeout = httpx.Timeout(READ_TIMEOUT_SECONDS, connect=CONNECT_TIMEOUT_SECONDS)
        self._transport = transport

    def download(self, url: str, destination: str) -> None:
        target = Path(destination)
        try:
            with (
                httpx.Client(
                    timeout=self._timeout, follow_redirects=True, transport=self._transport
                ) as client,
                client.stream("GET", url) as response,
            ):
                if response.status_code != 200:
                    raise DownloadFailed(f"HTTP {response.status_code} for {url}")
                with target.open("wb") as handle:
                    for chunk in response.iter_bytes(_CHUNK_BYTES):
                        handle.write(chunk)
        except httpx.HTTPError as error:
            target.unlink(missing_ok=True)
            raise DownloadFailed(f"{type(error).__name__} for {url}") from error
        except DownloadFailed:
            target.unlink(missing_ok=True)
            raise
