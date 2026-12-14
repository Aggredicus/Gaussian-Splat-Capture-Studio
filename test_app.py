import unittest, tempfile, threading, urllib.request, urllib.error, json, zipfile
from pathlib import Path
from unittest.mock import patch
import app

class StudioTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(); self.root=patch.object(app,'ROOT',Path(self.temp.name)); self.root.start()
        self.server=app.ThreadingHTTPServer(('127.0.0.1',0),app.Handler); self.thread=threading.Thread(target=self.server.serve_forever,daemon=True); self.thread.start(); self.url='http://127.0.0.1:'+str(self.server.server_port)
    def tearDown(self):
        self.server.shutdown(); self.server.server_close(); self.root.stop(); self.temp.cleanup()
    def req(self,path,body=None,headers=None):
        r=urllib.request.Request(self.url+path,data=body,headers=headers or {}); return urllib.request.urlopen(r)
    def upload(self):
        return json.load(self.req('/api/projects',b'fixture video',{'X-Reality-Studio':'1','X-Filename':'garden.mp4','X-Preset':'draft'}))
    def test_import_and_list(self):
        p=self.upload(); self.assertEqual(p['state'],'imported'); self.assertEqual((app.folder(p['id'])/'source.mp4').read_bytes(),b'fixture video'); self.assertEqual(json.load(self.req('/api/projects'))['projects'][0]['id'],p['id']); self.assertIn(b'Gaussian Splat Capture Studio',self.req('/').read())
    def test_reject_unsafe(self):
        for headers in ({'X-Filename':'a.mp4'}, {'X-Reality-Studio':'1','X-Filename':'a.exe'}, {'X-Reality-Studio':'1','X-Filename':'a.mp4','Origin':'https://other.example'}):
            with self.assertRaises(urllib.error.HTTPError): self.req('/api/projects',b'x',headers)
    def test_engine_fixture_and_export(self):
        obj=self.upload(); j=obj['id']; p=app.folder(j)
        def fake_run(j,cmd):
            if cmd[0]=='ns-process-data':
                (p/'dataset').mkdir(); (p/'dataset'/'transforms.json').write_text('{}')
            elif cmd[0]=='ns-train':
                (p/'training').mkdir(); (p/'training'/'config.yml').write_text('fixture')
            else: (p/'export'/'splat.ply').write_bytes(b'ply\nfixture')
        with patch.object(app,'ENGINE','gpu'),patch.object(app,'run',side_effect=fake_run),patch.object(app,'tools',return_value={x:True for x in app.TOOLS}): app.build(j)
        self.assertEqual(app.load(j)['state'],'ready'); self.assertEqual(self.req('/api/projects/'+j+'/scene.ply').read(),b'ply\nfixture')
        with zipfile.ZipFile(p/'export'/'scene.zip') as z:
            self.assertEqual(set(z.namelist()),{'scene.ply','manifest.json','source-camera-poses.json'}); self.assertFalse(json.loads(z.read('manifest.json'))['georeferenced'])
    def test_lan_pairing(self):
        self.server.lan_host='127.0.0.1'; self.server.access_token='test-secret'
        for path in ('/api/projects','/connect?key=wrong'):
            with self.assertRaises(urllib.error.HTTPError) as e: self.req(path)
            self.assertEqual(e.exception.code,403)
        # Disable automatic redirects to verify the cookie and redirect.
        class NoRedirect(urllib.request.HTTPRedirectHandler):
            def redirect_request(self,*args,**kwargs): return None
        op=urllib.request.build_opener(NoRedirect)
        with self.assertRaises(urllib.error.HTTPError) as e: op.open(self.url+'/connect?key=test-secret')
        self.assertEqual(e.exception.code,303); self.assertIn('HttpOnly',e.exception.headers['Set-Cookie'])
        self.assertEqual(self.req('/api/projects',headers={'Cookie':'studio_session=test-secret'}).status,200)
        with self.assertRaises(urllib.error.HTTPError): self.req('/api/projects',headers={'Cookie':'studio_session=test-secret','Origin':'https://other.example'})
    def test_missing_tools(self):
        j=self.upload()['id'];
        with patch.object(app,'tools',return_value={'ns-train':False}):
            with self.assertRaises(ValueError):app.start(j)
        self.assertEqual(app.load(j)['state'],'imported')
if __name__=='__main__': unittest.main()
