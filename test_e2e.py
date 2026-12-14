import json,tempfile,threading,zipfile
from pathlib import Path
from playwright.sync_api import sync_playwright
import app
Path("test-output").mkdir(exist_ok=True)
if not Path("demo.mp4").exists():
 from make_demo import generate
 generate(Path("demo.mp4"))
with tempfile.TemporaryDirectory() as td:
 app.ROOT=Path(td); server=app.ThreadingHTTPServer(('127.0.0.1',0),app.Handler); threading.Thread(target=server.serve_forever,daemon=True).start(); url=f'http://127.0.0.1:{server.server_port}/'
 with sync_playwright() as pw:
  browser=pw.chromium.launch(executable_path='/usr/bin/chromium',args=['--no-sandbox','--enable-unsafe-swiftshader','--use-angle=swiftshader']); page=browser.new_page(viewport={'width':412,'height':915},is_mobile=True,has_touch=True,accept_downloads=True); page.goto(url); page.locator('#preset').select_option('draft'); page.locator('#video').set_input_files('demo.mp4'); page.locator('#import').click(); page.locator('#start').click(timeout=20000); page.wait_for_function("document.querySelector('#message').textContent.includes('Scene ready')",timeout=240000); page.wait_for_function("document.querySelector('#viewStatus').textContent==='3D geometry preview loaded'",timeout=30000); page.locator('#canvas').scroll_into_view_if_needed(); page.screenshot(path='test-output/reconstruction-preview.png',full_page=True); canvas=page.locator('#canvas canvas'); before=canvas.screenshot(); bb=canvas.bounding_box(); page.mouse.move(bb['x']+bb['width']/2,bb['y']+bb['height']/2); page.mouse.down(); page.mouse.move(bb['x']+bb['width']/2+90,bb['y']+bb['height']/2+30,steps=8); page.mouse.up(); assert before!=canvas.screenshot(),'Orbit did not change rendering'
  with page.expect_download() as d: page.locator('#zip').click()
  d.value.save_as('test-output/demonstrated-scene.zip')
  with zipfile.ZipFile('test-output/demonstrated-scene.zip') as z:
   m=json.loads(z.read('manifest.json')); assert m['stats']['points']>1000; assert not m['stats']['photometric_gaussian_training']; assert z.testzip() is None; print('E2E PASS',json.dumps(m['stats']),flush=True); Path('test-output/demonstrated-scene.ply').write_bytes(z.read('scene.ply'))
  page.locator('#splat').set_input_files('test-output/demonstrated-scene.ply'); page.wait_for_function("document.querySelector('#viewStatus').textContent==='3D geometry preview loaded'"); browser.close()
 server.shutdown()
