from app import extract_vendors, parse_time_window, filter_by_time_and_vendor, _parse_isoish

def test_extract_vendors_basic():
    q = "Known issues in NVIDIA drivers March 2024"
    vendors = extract_vendors(q)
    assert "nvidia" in vendors

def test_parse_time_window_month():
    s, e = parse_time_window("issues in March 2024")
    assert s.month == 3 and e.month == 3 and s.year == 2024

def test_parse_epoch_and_iso():
    assert _parse_isoish(1730079876) is not None
    assert _parse_isoish("2025-10-27T12:34:56Z") is not None

def test_filter_by_time_and_vendor():
    items = [
        {"title": "NVIDIA 555", "published": "2024-03-15T10:00:00Z"},
        {"title": "AMD notes",   "published": "2024-03-20T10:00:00Z"},
    ]
    win = parse_time_window("March 2024")
    out = filter_by_time_and_vendor(items, win, ["nvidia"])
    assert len(out) == 1 and "NVIDIA" in out[0]["title"].upper()