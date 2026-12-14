import sys
from playwright.sync_api import sync_playwright
src,out=sys.argv[1],sys.argv[2]
with sync_playwright() as p:
    import os; exe=os.environ.get("CHROME","/usr/bin/google-chrome"); b=p.chromium.launch(executable_path=exe if os.path.exists(exe) else None); pg=b.new_page(); pg.goto("file://"+src); pg.wait_for_timeout(800)
    pg.pdf(path=out,prefer_css_page_size=True,print_background=True)
    b.close()
