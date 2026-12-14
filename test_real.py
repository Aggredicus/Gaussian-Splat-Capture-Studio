import json,tempfile,threading,zipfile,urllib.request,time,io
from pathlib import Path
import app
Path("test-output").mkdir(exist_ok=True)
if not Path("demo.mp4").exists():
 from make_demo import generate
 generate(Path("demo.mp4"))
with tempfile.TemporaryDirectory() as td:
 app.ROOT=Path(td); server=app.ThreadingHTTPServer(('127.0.0.1',0),app.Handler); threading.Thread(target=server.serve_forever,daemon=True).start(); url=f'http://127.0.0.1:{server.server_port}'
 def req(path,data=None,headers=None): return urllib.request.urlopen(urllib.request.Request(url+path,data=data,headers=headers or {}),timeout=30)
 assert b'Gaussian Splat Capture Studio' in req('/').read(); assert b'function createViewer' in req('/viewer.js').read(); assert json.load(req('/api/projects'))['tools']['CPU reconstruction']
 h={'X-Reality-Studio':'1','X-Filename':'demo.mp4','X-Preset':'draft'}; p=json.load(req('/api/projects',Path('demo.mp4').read_bytes(),h)); j='/api/projects/'+p['id']; assert p['state']=='imported'; assert req(j+'/start',b'',{'X-Reality-Studio':'1'}).status==202
 for _ in range(240):
  p=json.load(req(j+'/status'))
  if p['state'] in ('ready','error'):break
  time.sleep(1)
 assert p['state']=='ready',p
 ply=req(j+'/scene.ply?download=1').read(); cloud=req(j+'/cloud.ply?download=1').read(); zbytes=req(j+'/scene.zip?download=1').read();
 with zipfile.ZipFile(io.BytesIO(zbytes)) as z:
  assert z.testzip() is None; m=json.loads(z.read('manifest.json')); assert z.read('scene.ply')==ply; assert z.read('cloud.ply')==cloud; assert m['stats']['points']>1000; assert m['stats']['frames_aligned']>=3; assert not m['stats']['photometric_gaussian_training']; assert len(ply.split(b'end_header\n',1)[1])==m['stats']['points']*68
 print('REAL HTTP E2E PASS',json.dumps(m['stats']),flush=True)
 Path('test-output/demonstrated-scene.zip').write_bytes(zbytes); Path('test-output/demonstrated-scene.ply').write_bytes(ply); Path('test-output/demonstrated-cloud.ply').write_bytes(cloud); Path('test-output/reconstruction-test-log.txt').write_text(json.load(req(j+'/log'))['log']+'\nREAL HTTP E2E PASS\n'); server.shutdown()
