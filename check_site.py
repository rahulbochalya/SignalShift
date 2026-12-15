"""Synthetic checks for the public website. No real visitor data collected."""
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
