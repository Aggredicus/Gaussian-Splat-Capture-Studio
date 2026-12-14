"""Local-only Reality Capture Studio. Python 3.10+; external reconstruction tools required."""
import secrets, hmac, ipaddress, importlib.util, argparse, json, os, re, shutil, subprocess, threading, uuid, zipfile, webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs, unquote
from datetime import datetime, timezone

BASE=Path(__file__).resolve().parent
ROOT=BASE/'projects'
TOOLS=('ffmpeg','colmap','ns-process-data','ns-train','ns-export')
PRESETS={'draft':(120,7000),'balanced':(300,15000),'detail':(600,30000)}
EXTS={'.mp4','.mov','.m4v','.avi','.mkv','.webm'}
MAX_BYTES=20*1024**3
LOCK=threading.RLock()
ACTIVE=set()
ENGINE="cpu"

def now(): return datetime.now(timezone.utc).isoformat()
def tools(): return {'CPU reconstruction':all(importlib.util.find_spec(t) is not None for t in ('cv2','numpy','scipy'))} if ENGINE=='cpu' else {t:bool(shutil.which(t)) for t in TOOLS}
def gpu_tools(): return all(shutil.which(t) for t in TOOLS)
def folder(j):
    if not re.fullmatch(r'[a-f0-9]{12}',j): raise ValueError('Invalid project ID')
    return ROOT/j

def load(j): return json.loads((folder(j)/'project.json').read_text(encoding='utf-8'))
def save(j,**fields):
    with LOCK:
        p=folder(j)/'project.json'; obj=json.loads(p.read_text(encoding='utf-8')) if p.exists() else {}
        obj.update(fields); obj['updated_at']=now(); tmp=p.with_suffix('.tmp'); tmp.write_text(json.dumps(obj,indent=2),encoding='utf-8'); tmp.replace(p); return obj

def log(j,msg):
    with (folder(j)/'build.log').open('a',encoding='utf-8') as f: f.write(str(msg)+'\n')

def commands(j):
    p=folder(j); obj=load(j); frames,steps=PRESETS[obj['preset']]
    return [
        ['ns-process-data','video','--data',str(p/obj['source']),'--output-dir',str(p/'dataset'),'--num-frames-target',str(frames),'--matching-method','sequential'],
        ['ns-train','splatfacto','--data',str(p/'dataset'),'--output-dir',str(p/'training'),'--max-num-iterations',str(steps),'--vis','tensorboard'],
    ]

def run(j,cmd):
    log(j,'> '+subprocess.list2cmdline(cmd))
    with (folder(j)/'build.log').open('ab') as out:
        subprocess.run(cmd, cwd=str(folder(j)), stdout=out, stderr=subprocess.STDOUT, check=True)

def build(j):
    p=folder(j)
    try:
        if ENGINE=='gpu':
            missing=[k for k,v in tools().items() if not v]
            if missing: raise RuntimeError('Install missing tools: '+', '.join(missing))
            a,b=commands(j)
            save(j,state='aligning',message='Extracting frames and solving camera poses'); run(j,a)
            if not (p/'dataset'/'transforms.json').is_file(): raise RuntimeError('No camera alignment produced.')
            save(j,state='training',message='Optimizing Gaussian splats'); run(j,b)
            configs=sorted((p/'training').rglob('config.yml'),key=lambda x:x.stat().st_mtime)
            if not configs: raise RuntimeError('Training configuration not found.')
            save(j,state='exporting',message='Packaging your reconstructed scene')
            out=p/'export'; out.mkdir(exist_ok=True)
            run(j,['ns-export','gaussian-splat','--load-config',str(configs[-1]),'--output-dir',str(out)])
            splats=list(out.glob('*.ply'))
            if len(splats)!=1 or splats[0].stat().st_size==0: raise RuntimeError('Expected one nonempty Gaussian PLY export.')
            target=out/'scene.ply'
            if splats[0]!=target: splats[0].replace(target)
            manifest={'schema':'gaussian-splat-capture-studio/2','name':load(j)['name'],'geometry':'gaussian-splat','stats':{'photometric_gaussian_training':True},'scene':'scene.ply','units':'arbitrary','crs':None,'georeferenced':False,'camera_poses':'source-camera-poses.json','camera_pose_note':'Input dataset poses, not guaranteed to share the exported splat coordinate frame.','source_camera_model':'Nerfstudio dataset','created_at':now()}
            (out/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
            with zipfile.ZipFile(out/'scene.zip','w',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
                z.write(target,'scene.ply'); z.write(out/'manifest.json','manifest.json'); z.write(p/'dataset'/'transforms.json','source-camera-poses.json')
            save(j,state='ready',message='Scene ready · trained Gaussian splats',bytes=target.stat().st_size,stats={'photometric_gaussian_training':True})
        else:
            from reconstruct import reconstruct
            out=p/'export'; out.mkdir(exist_ok=True)
            obj=load(j)
            stats=reconstruct(p/obj['source'],out,obj['preset'],log=lambda msg:log(j,msg),stage=lambda state,message:save(j,state=state,message=message))
            target=out/'scene.ply'
            manifest={'schema':'gaussian-splat-capture-studio/2','name':obj['name'],'geometry':'initialized-gaussian-splat','scene':'scene.ply','point_cloud':'cloud.ply','units':'arbitrary','crs':None,'georeferenced':False,'camera_poses':'source-camera-poses.json','created_at':now(),'stats':stats}
            (out/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
            with zipfile.ZipFile(out/'scene.zip','w',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
                for name in ('scene.ply','cloud.ply','manifest.json','source-camera-poses.json'): z.write(out/name,name)
            save(j,state='ready',message=f"Scene ready · {stats['points']:,} reconstructed points",bytes=target.stat().st_size,stats=stats)
    except Exception as e:
        log(j,'ERROR: '+str(e)); save(j,state='error',message=str(e))
    finally:
        with LOCK: ACTIVE.discard(j)

def start(j):
    with LOCK:
        if ACTIVE: raise ValueError('Another project is processing. Wait for it to finish.')
        if load(j).get('engine',ENGINE)!=ENGINE: raise ValueError('Restart the server with the same engine used for import.')
        if load(j)['state']!='imported': raise ValueError('Only newly imported projects can start.')
        missing=[k for k,v in tools().items() if not v]
        if missing: raise ValueError('Missing tools: '+', '.join(missing))
        ACTIVE.add(j); save(j,state='queued',message='Preparing reconstruction')
        threading.Thread(target=build,args=(j,),daemon=True).start()

def list_projects():
    result=[]
    for p in ROOT.iterdir():
        if re.fullmatch(r'[a-f0-9]{12}',p.name):
            try: result.append(load(p.name))
            except (OSError,ValueError): pass
    return sorted(result,key=lambda x:x['updated_at'],reverse=True)

class Handler(BaseHTTPRequestHandler):
    def log_message(self,fmt,*args):
        if urlparse(self.path).path=='/connect': return
        super().log_message(fmt,*args)
    def reply(self,data,status=200):
        b=json.dumps(data).encode(); self.send_response(status); self.send_header('Content-Type','application/json'); self.send_header('Content-Length',str(len(b))); self.send_header('Cache-Control','no-store'); self.end_headers(); self.wfile.write(b)
    def file(self,p,ctype,download=False):
        if not p.is_file(): self.reply({'error':'File unavailable'},404); return
        self.send_response(200); self.send_header('Content-Type',ctype); self.send_header('Content-Length',str(p.stat().st_size)); self.send_header('X-Content-Type-Options','nosniff')
        if download: self.send_header('Content-Disposition',f'attachment; filename="{p.name}"')
        self.end_headers()
        with p.open('rb') as f: shutil.copyfileobj(f,self.wfile,1024*1024)
    def trusted(self):
        hosts={f'127.0.0.1:{self.server.server_port}',f'localhost:{self.server.server_port}'}
        if getattr(self.server,'lan_host',None): hosts.add(f'{self.server.lan_host}:{self.server.server_port}')
        host=self.headers.get('Host')
        if host not in hosts or self.headers.get('Origin') not in (None,'http://'+host): return False
        if getattr(self.server,'lan_host',None):
            token=getattr(self.server,'access_token','')
            cookie=self.headers.get('Cookie','')
            return any(hmac.compare_digest(x.strip(),'studio_session='+token) for x in cookie.split(';'))
        return True
    def do_GET(self):
        parsed=urlparse(self.path)
        if getattr(self.server,'lan_host',None) and parsed.path=='/connect':
            host=self.headers.get('Host'); expected=f'{self.server.lan_host}:{self.server.server_port}'
            code=parse_qs(parsed.query).get('key',[''])[0]
            if host!=expected or not hmac.compare_digest(code,self.server.access_token): return self.reply({'error':'Invalid pairing link'},403)
            self.send_response(303); self.send_header('Location','/'); self.send_header('Set-Cookie','studio_session='+self.server.access_token+'; HttpOnly; SameSite=Strict; Path=/'); self.send_header('Referrer-Policy','no-referrer'); self.send_header('Cache-Control','no-store'); self.end_headers(); return
        if not self.trusted(): self.reply({'error':'Local access only; use the pairing link'},403); return
        path=parsed.path
        try:
            if path=='/': return self.file(BASE/'static'/'index.html','text/html; charset=utf-8')
            if path=='/viewer.js': return self.file(BASE/'static'/'viewer.js','text/javascript; charset=utf-8')
            if path=='/api/projects': return self.reply({'projects':list_projects(),'tools':tools(),'busy':bool(ACTIVE),'engine':ENGINE})
            m=re.fullmatch(r'/api/projects/([a-f0-9]{12})/(status|log|scene\.ply|scene\.zip|cloud\.ply)',path)
            if m:
                j,kind=m.groups(); p=folder(j); obj=load(j)
                if kind=='status': return self.reply(obj)
                if kind=='log':
                    lp=p/'build.log'; tail=''
                    if lp.exists():
                        with lp.open('rb') as f: f.seek(max(0,lp.stat().st_size-24000)); tail=f.read().decode('utf-8','replace')
                    return self.reply({'log':tail})
                if obj['state']!='ready': return self.reply({'error':'Scene not ready'},409)
                return self.file(p/'export'/kind,'application/zip' if kind.endswith('zip') else 'application/octet-stream',kind.endswith('zip') or 'download' in parse_qs(urlparse(self.path).query,keep_blank_values=True))
            self.reply({'error':'Not found'},404)
        except (OSError,ValueError) as e: self.reply({'error':str(e)},404)
    def do_POST(self):
        if not self.trusted() or self.headers.get('X-Reality-Studio')!='1': return self.reply({'error':'Local application requests only'},403)
        path=urlparse(self.path).path
        try:
            if path=='/api/projects':
                name=Path(unquote(self.headers.get('X-Filename','capture.mp4'))).name
                ext=Path(name).suffix.lower(); preset=self.headers.get('X-Preset','balanced'); length=int(self.headers.get('Content-Length','0'))
                if ext not in EXTS or preset not in PRESETS or not 0<length<=MAX_BYTES: raise ValueError('Choose a supported video, under 20 GiB, and a valid preset.')
                j=uuid.uuid4().hex[:12]; p=folder(j); p.mkdir(); source='source'+ext
                try:
                    with (p/source).open('wb') as f:
                        remaining=length
                        while remaining:
                            chunk=self.rfile.read(min(1024*1024,remaining))
                            if not chunk: raise ValueError('Incomplete upload')
                            f.write(chunk); remaining-=len(chunk)
                    obj=save(j,id=j,name=Path(name).stem,source=source,preset=preset,engine=ENGINE,state='imported',message='Footage imported',created_at=now(),source_bytes=length)
                except Exception:
                    shutil.rmtree(p,ignore_errors=True); raise
                return self.reply(obj,201)
            m=re.fullmatch(r'/api/projects/([a-f0-9]{12})/start',path)
            if m: start(m[1]); return self.reply(load(m[1]),202)
            self.reply({'error':'Not found'},404)
        except (ValueError,OSError) as e: self.reply({'error':str(e)},400)

def main():
    global ENGINE
    parser=argparse.ArgumentParser(); parser.add_argument('--port',type=int,default=8765); parser.add_argument('--engine',choices=('cpu','gpu'),default='cpu'); parser.add_argument('--no-browser',action='store_true'); parser.add_argument('--lan-host',help='Explicit private IPv4 address for phone access on a trusted network'); args=parser.parse_args(); ENGINE=args.engine; ROOT.mkdir(exist_ok=True)
    for p in list_projects():
        if p['state'] in ('queued','aligning','training','exporting'): save(p['id'],state='error',message='Previous process interrupted; import again to retry.')
    host='127.0.0.1'
    if args.lan_host:
        ip=ipaddress.ip_address(args.lan_host)
        if ip.version!=4 or not any(ip in ipaddress.ip_network(n) for n in ('10.0.0.0/8','172.16.0.0/12','192.168.0.0/16')): parser.error('LAN host must be a private IPv4 address assigned to this computer')
        host=str(ip)
    server=ThreadingHTTPServer((host,args.port),Handler); url=f'http://{host}:{server.server_port}/'
    if args.lan_host:
        server.lan_host=host; server.access_token=secrets.token_urlsafe(24); url+='connect?key='+server.access_token
        print('Trusted private Wi-Fi only. Open the pairing link on your phone. HTTP is not encrypted.',flush=True)
    print('Gaussian Splat Capture Studio: '+url,flush=True)
    if not args.no_browser: webbrowser.open(url)
    try: server.serve_forever()
    except KeyboardInterrupt: pass
    finally: server.server_close()
if __name__=='__main__': main()
