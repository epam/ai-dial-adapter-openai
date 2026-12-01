import httpx

# The upstream body is relayed decoded,
# so the upstream's content framing no longer describes it.
_DROPPED_HEADERS = ("content-length", "content-encoding")


def get_passthrough_headers(response: httpx.Response) -> dict[str, str]:
    return {
        k: v for k, v in response.headers.items() if k not in _DROPPED_HEADERS
    }
