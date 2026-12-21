# -*- coding: utf-8 -*-
"""Take a screenshot of a page scrolled to one heading, via Chrome DevTools protocol."""
import base64, json, subprocess, sys, time, urllib.request
import websocket

CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"


def main(url, anchor_id, out, width=1280, height=1300, port=9333, userdir=r"C:\Users\Administrator\blog\.dsh-tmp\cdp-prof"):
    proc = subprocess.Popen([CHROME, "--headless=new", "--disable-gpu", "--no-sandbox", "--hide-scrollbars",
                             "--window-size=%d,%d" % (width, height),
                             "--remote-debugging-port=%d" % port, "--user-data-dir=" + userdir, "about:blank"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    ws = None
    try:
        for _ in range(60):
            try:
                v = json.load(urllib.request.urlopen("http://127.0.0.1:%d/json/version" % port, timeout=2))
                break
            except Exception:
                time.sleep(0.5)
        else:
            raise RuntimeError("chrome devtools not ready")
        pages = json.load(urllib.request.urlopen("http://127.0.0.1:%d/json" % port, timeout=5))
        page = [p for p in pages if p.get("type") == "page"][0]
        ws = websocket.create_connection(page["webSocketDebuggerUrl"], suppress_origin=True, timeout=60)
        seq = 0

        def cmd(method, params=None, timeout=60):
            nonlocal seq
            seq += 1
            ws.send(json.dumps({"id": seq, "method": method, "params": params or {}}))
            end = time.time() + timeout
            while time.time() < end:
                m = json.loads(ws.recv())
                if m.get("id") == seq:
                    return m
            raise TimeoutError(method)

        cmd("Page.enable")
        cmd("Page.navigate", {"url": url})
        time.sleep(6)
        if anchor_id == "__bottom__":
            expr = "window.scrollTo(0, document.documentElement.scrollHeight); 'ok'"
        elif anchor_id == "__top__":
            expr = "window.scrollTo(0, 0); 'ok'"
        else:
            expr = "document.getElementById(%s).scrollIntoView({block:'start'}); window.scrollBy(0,-120); 'ok'" % json.dumps(anchor_id)
        r = cmd("Runtime.evaluate", {"expression": expr})
        print(r.get("result", {}).get("result", {}).get("value"))
        time.sleep(2)
        shot = cmd("Page.captureScreenshot", {"format": "png"})
        data = base64.b64decode(shot["result"]["data"])
        open(out, "wb").write(data)
        print("saved", out, len(data))
    finally:
        if ws:
            try: ws.close()
            except Exception: pass
        try: proc.kill()
        except Exception: pass


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
