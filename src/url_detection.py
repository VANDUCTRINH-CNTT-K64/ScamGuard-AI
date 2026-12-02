from __future__ import annotations

import ipaddress
import re
from urllib.parse import urlparse

SHORTENERS = {"bit.ly", "tinyurl.com", "t.co", "goo.gl", "is.gd", "cutt.ly", "s.id"}


def inspect_url(url: str) -> list[str]:
    value = url if re.match(r"^[a-z]+://", url, re.I) else "http://" + url
    parsed = urlparse(value)
    host = (parsed.hostname or "").lower()
    findings: list[str] = []
    try:
        ipaddress.ip_address(host)
        findings.append("URL dùng địa chỉ IP thay vì tên miền.")
    except ValueError:
        pass
    if host in SHORTENERS:
        findings.append("URL dùng dịch vụ rút gọn; địa chỉ đích bị che khuất.")
    if "xn--" in host:
        findings.append("Tên miền có mã Punycode, có thể gây nhầm lẫn ký tự.")
    if parsed.scheme != "https":
        findings.append("URL không dùng HTTPS.")
    if host.count(".") >= 3:
        findings.append("Tên miền có nhiều tầng phụ, cần kiểm tra kỹ nguồn gửi.")
    return findings


def inspect_urls(urls: list[str]) -> list[str]:
    results = []
    for url in urls:
        for finding in inspect_url(url):
            results.append(f"{url}: {finding}")
    return results
