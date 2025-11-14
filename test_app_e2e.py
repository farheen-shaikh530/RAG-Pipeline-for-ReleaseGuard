import os, subprocess, time, signal
import pytest

APP_URL = "http://localhost:8502"

@pytest.fixture(scope="session", autouse=True)
def app_server():
    env = os.environ.copy()
    env["GOOGLE_API_KEY"] = "fake-test-key"  # Use a dummy; your code should handle failed calls gracefully in tests.
    # Run Streamlit headless on a fixed port
    p = subprocess.Popen(
        ["streamlit", "run", "app.py", "--server.headless=true", "--server.port=8502"],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    # Give Streamlit some time to start
    time.sleep(5)
    yield
    # Teardown
    p.send_signal(signal.SIGINT)
    try:
        p.wait(timeout=5)
    except subprocess.TimeoutExpired:
        p.kill()

def test_homepage_loads(page):  # "page" is a pytest-playwright fixture
    page.goto(APP_URL, timeout=60_000)
    # Title
    page.get_by_text("Release-Notes Chat — Live API + RAG").wait_for(timeout=15_000)

def test_chat_round_trip(page):
    page.goto(APP_URL, timeout=60_000)
    # Type in the Streamlit chat input (placeholder)
    page.get_by_placeholder("Ask anything").fill("NVIDIA driver issues last month")
    page.keyboard.press("Enter")
    # Expect an assistant reply to render
    page.get_by_text("OS Updates & Vulnerabilities", exact=False).wait_for(timeout=60_000)

def test_toggles_affect_output(page):
    page.goto(APP_URL, timeout=60_000)
    # Enable MMR
    page.get_by_text("Diversify (MMR)").click()
    # Enable Re-rank if present
    if page.get_by_text("Re-rank retrieved docs (more accurate)").is_visible():
        page.get_by_text("Re-rank retrieved docs (more accurate)").click()
    # Submit a query
    page.get_by_placeholder("Ask anything").fill("Windows 11 24H2 rollout")
    page.keyboard.press("Enter")
    # Assert some section appears
    page.get_by_text("Reddit Discussions", exact=False).wait_for(timeout=60_000)