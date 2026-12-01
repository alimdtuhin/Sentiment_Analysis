"""Exercise the real Streamlit app against the unpacked inference bundle."""
import argparse
import json
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

from sentiment.common import EXAMPLES, NAMES, ROOT, sha


def check(run):
    with tempfile.TemporaryDirectory() as tmp:
        folder=Path(tmp)
        with zipfile.ZipFile(run/"inference.zip") as archive:
            archive.extractall(folder)
        for n,digest in json.loads((folder/"SHA256.json").read_text()).items():
            assert sha(folder/n)==digest
        expected=json.loads(subprocess.check_output([sys.executable,"-m","sentiment.inference","--run",str(folder),EXAMPLES[0]],text=True))
        with socket.socket() as sock:
            sock.bind(("127.0.0.1",0))
            port=sock.getsockname()[1]
        process=subprocess.Popen([sys.executable,"-m","streamlit","run",str(ROOT/"app.py"),
            "--server.address=127.0.0.1",f"--server.port={port}","--server.headless=true","--","--run",str(folder)])
        try:
            url=f"http://127.0.0.1:{port}"
            for _ in range(100):
                try:
                    urllib.request.urlopen(url+"/_stcore/health",timeout=1).close()
                    break
                except OSError:
                    time.sleep(.3)
            with sync_playwright() as p:
                chrome=Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
                browser=p.chromium.launch(executable_path=str(chrome) if chrome.exists() else None)
                page=browser.new_page(viewport={"width":1120,"height":1000},device_scale_factor=1)
                page.goto(url)
                page.get_by_role("button",name="Analyze sentiment").click()
                metric=page.locator('[data-testid="stMetricValue"]')
                for name in NAMES:
                    page.get_by_role("combobox").click()
                    page.get_by_role("option",name=name.upper(),exact=True).click()
                    expect(metric).to_have_text(f"{expected['scores'][name]:.4f}",timeout=90000)
                page.screenshot(path=str(run/"reports/demo.png"),full_page=True)
                page.get_by_role("tab",name="Experiment results").click()
                expect(page.locator('[data-testid="stDataFrame"]')).to_be_visible()
                browser.close()
        finally:
            process.terminate()
            process.wait(timeout=20)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--run",type=Path,required=True)
    check(parser.parse_args().run.resolve())
