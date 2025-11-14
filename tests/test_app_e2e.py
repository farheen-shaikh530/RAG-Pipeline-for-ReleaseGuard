import responses, json

@responses.activate
def test_live_sections_render(page):
    # Mock OS API
    responses.add(
        responses.GET, "https://releasetrain.io/api/component?q=os",
        json={"results":[{"versionProductName":"Windows 11 24H2",
                          "versionReleaseNotes":"Fixes memory leak",
                          "updatedAt":"2024-03-18T12:00:00Z"}]},
        status=200, content_type="application/json"
    )
    # Mock Reddit API
    responses.add(
        responses.GET, "https://releasetrain.io/api/reddit",
        json={"results":[{"title":"Driver crash discussion",
                          "url":"https://reddit.com/r/nvidia/comments/...",
                          "created_utc": 1710806400}]}, # 2024-03-19
        status=200, content_type="application/json"
    )
    # Mock NVD
    responses.add(
        responses.GET, responses.re.compile(r"https://services\.nvd\.nist\.gov/rest/json/cves/2\.0.*"),
        json={"vulnerabilities":[{"cve":{"id":"CVE-2024-12345",
              "published":"2024-03-17T00:00:00.000Z",
              "descriptions":[{"lang":"en","value":"Example CVE"}],
              "references":[{"url":"https://nvd.nist.gov/vuln/detail/CVE-2024-12345"}]}}]},
        status=200, content_type="application/json"
    )

    page.goto("http://localhost:8502", timeout=60_000)
    page.get_by_placeholder("Ask anything").fill("NVIDIA issues last month")
    page.keyboard.press("Enter")
    page.get_by_text("OS Updates & Vulnerabilities", exact=False).wait_for(timeout=60_000)