"""RFC 9116 ``/.well-known/security.txt`` — the surfaced reporting channel."""

from fastapi.testclient import TestClient


def test_security_txt_is_served(client: TestClient) -> None:
    res = client.get("/.well-known/security.txt")
    assert res.status_code == 200
    assert res.headers["content-type"].startswith("text/plain")
    body = res.text
    # The fields RFC 9116 consumers rely on.
    assert "Contact:" in body
    assert "Expires:" in body
    assert "security/advisories" in body
    assert "Preferred-Languages: en, fa" in body
