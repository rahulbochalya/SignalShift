"""Synthetic checks for the public website. No real visitor data collected."""
import os
import time
from playwright.sync_api import sync_playwright, expect

URL = 'https://rahulbochalya.github.io/SignalShift/'
with sync_playwright() as pw:
    browser = pw.chromium.launch(channel='chrome',headless=True)
    page = browser.new_page(viewport={'width':375,'height':800})
    errors = []
    page.on('pageerror', lambda e: errors.append(str(e)))
    start = time.monotonic()
    response = page.goto(URL, timeout=30000)
    assert response and response.ok
    expect(page.locator('#plot .track')).to_have_count(3)
    page.locator('a[href="lab.html"]').click(timeout=10000)
    expect(page.locator('#results tr')).to_have_count(5)
    a = page.locator('#score').inner_text()
    page.locator('#method').select_option(label='Observed only')
    b = page.locator('#score').inner_text()
    assert a != b and all(0<float(v.rstrip('%'))<100 for v in (a,b))
    page.locator('a[href="SignalShift.html"]').click(timeout=10000)
    expect(page.locator('.row')).to_have_count(9)
    page.locator('#d').select_option('7')
    expect(page.locator('#cards')).to_contain_text('170.0')
    assert not errors, errors
    print(f'All three live demos passed in {time.monotonic()-start:.2f}s')
    browser.close()

# Only inspect the aggregate flag. Never put private keys or traffic in Actions.
if os.getenv("GITHUB_EVENT_NAME") in {"schedule", "workflow_dispatch"}:
    import json
    from urllib.request import urlopen
    with urlopen("https://signalshift-672r.onrender.com/monitor-status",timeout=100) as response:
        state = json.load(response)
    if state.get("status") != "no_active_alert":
        raise RuntimeError("Check SignalShift drift and storage.")
    print("Monitor responded. Storage:",state["storage"],"Private scoring enabled:",state["private_scoring"])
