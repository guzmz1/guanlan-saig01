from pathlib import Path
import io,json,sqlite3,time,webbrowser
from http.server import BaseHTTPRequestHandler,HTTPServer
import numpy as np,onnxruntime as ort
from PIL import Image,ImageOps
base=Path(__file__).resolve().parent
DB_PATH=base/'guanlan01.db'
from viewmodel import features
from shadow import shadow_candidates
import crowd

def init_db():
 with sqlite3.connect(DB_PATH,timeout=15) as con:
  con.execute('PRAGMA journal_mode=WAL')
  con.execute('''CREATE TABLE IF NOT EXISTS inspections(
   id INTEGER PRIMARY KEY AUTOINCREMENT,
   created_at TEXT NOT NULL,
   route TEXT NOT NULL,
   mode TEXT NOT NULL,
   far INTEGER DEFAULT 0,
   raw_boxes INTEGER DEFAULT 0,
   dropped INTEGER DEFAULT 0,
   extra_added INTEGER DEFAULT 0,
   kept_boxes INTEGER DEFAULT 0,
   density_estimate INTEGER DEFAULT 0,
   elapsed_ms INTEGER DEFAULT 0)''')
  con.execute('''CREATE TABLE IF NOT EXISTS settings(
   key TEXT PRIMARY KEY,
   value TEXT NOT NULL,
   updated_at TEXT NOT NULL)''')
init_db()
weights=np.load(base/'view.npy')
poleweights=np.load(base/'pole25.npy')
samples=sorted((base.parent/'AI样图').glob('*.jpg'))
opt=ort.SessionOptions()
opt.intra_op_num_threads=4
opt.add_session_config_entry("session.intra_op.allow_spinning","0")
model=ort.InferenceSession(str(base/('s.onnx' if (base/'s.onnx').exists() else 'yolox_tiny.onnx')),opt)
inp=model.get_inputs()[0]
n=inp.shape[-1]
grid=np.concatenate([np.array([(x,y,s) for y in range(n//s) for x in range(n//s)]) for s in (8,16,32)])
def infer(im,session=model):
 w,h=im.size
 r=n/max(w,h)
 a=np.full((n,n,3),114,np.float32)
 b=np.asarray(im.resize((max(1,int(w*r)),max(1,int(h*r))),Image.Resampling.BILINEAR))
 a[:len(b),:b.shape[1]]=b[:,:,::-1]
 p=session.run(None,{inp.name:a.transpose(2,0,1)[None]})[0][0]
 scores=p[:,4]*p[:,5]
 boxes=[]
 for i in np.argsort(-scores):
  if scores[i]<.12:break
  x,y=(p[i,:2]+grid[i,:2])*grid[i,2]/r
  u,v=np.exp(p[i,2:4])*grid[i,2]/r
  l,m,j,k=np.clip([x-u/2,y-v/2,x+u/2,y+v/2],0,[w,h,w,h])/[w,h,w,h]
  if j<=l or k<=m:continue
  for L,M,J,K,_ in boxes:
   z=max(0,min(j,J)-max(l,L))*max(0,min(k,K)-max(m,M))
   if z>.32*((j-l)*(k-m)+(J-L)*(K-M)):break
  else:boxes.append([l,m,j,k,float(scores[i])])
 return boxes
def duplicate(a,b):
 l,t,r,d=a[:4]
 L,T,R,D=b[:4]
 overlap=max(0,min(r,R)-max(l,L))*max(0,min(d,D)-max(t,T))
 A=(r-l)*(d-t)
 B=(R-L)*(D-T)
 return overlap>.36*(A+B-overlap) or overlap>.73*min(A,B)

def distant(im,boxes):
 # Two independent scales, including a horizontal flip. Work in image coordinates.
 w,h=im.size
 def sweep(nx,flip):
  a,b=round(1.25*w/nx),round(1.24*h/3)
  found=[]
  for x in np.linspace(0,w-a,nx,dtype=int).tolist():
   for y in np.linspace(0,h-b,3,dtype=int).tolist():
    crop=im.crop((x,y,x+a,y+b))
    for l,t,r,d,s in overlay_infer(ImageOps.mirror(crop) if flip else crop):
     if flip:l,r=1-r,1-l
     if (x and l<.012) or (y and t<.012) or (x+a<w and r>.988) or (y+b<h and d>.988):continue
     found.append([(x+l*a)/w,(y+t*b)/h,(x+r*a)/w,(y+d*b)/h,s])
  return found
 scans=[sweep(3,False),sweep(4,True)]
 def best(z,group):
  return max((v[4] for v in group if duplicate(z,v)),default=0.)
 def pin(z):
  return np.array([(z[0]+z[2])*w/2,(z[1]+.18*(z[3]-z[1]))*h])
 def same_head(z,v):
  return duplicate(z,v) or np.linalg.norm(pin(z)-pin(v))<.31*min(z[3]-z[1],v[3]-v[1])*h
 invalid=[];rescued=[];extra=[]
 for i,z in enumerate(boxes):
  if z[3]-z[1]>.105:continue
  a,b=(best(z,g) for g in scans)
  if z[4]<.24 and max(a,b)<.12:
   invalid.append(i)
  elif min(a,b)>=.15:
   z[4]=max(z[4],a,b)
   if max(a,b)>=.4:rescued.append(i)
 # A person and the vehicle carrying them can produce nested detections.
 def contains(a,b):
  overlap=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
  return overlap>.82*(a[2]-a[0])*(a[3]-a[1])
 for i,z in enumerate(boxes):
  if any(j!=i and v[4]>=z[4] and contains(v,z) and
         np.linalg.norm(pin(z)-pin(v))<.28*max(z[3]-z[1],v[3]-v[1])*h
         for j,v in enumerate(boxes)) and i not in invalid:invalid.append(i)
 for z in sorted(scans[0],key=lambda z:-z[4]):
  l,t,r,d,s=z
  if d-t>.105 or d-t<.014 or (r-l)*w>.93*(d-t)*h:continue
  q=best(z,scans[1])
  if min(s,q)<.2 or max(s,q)<.42:continue
  if any(same_head(z,v) for v in boxes):continue
  z[4]=max(s,q)
  extra.append(len(boxes));boxes.append(z)
 return invalid,rescued,extra

def detect(data,enhance=True,dense=False):
 start=time.perf_counter()
 im=ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert('RGB')
 boxes=overlay_infer(im)
 initial=[b[4] for b in boxes]
 if enhance:
  w,h=im.size
  a,b=(round(w*.4),round(h*.4)) if dense else (round(w*.6),round(h*.62))
  candidates=[]
  for x in ((0,(w-a)//2,w-a) if dense else (0,w-a)):
   for y in ((0,(h-b)//2,h-b) if dense else (0,h-b)):
    for l,t,r,d,s in overlay_infer(im.crop((x,y,x+a,y+b))):
     if (x and l<.025) or (y and t<.025) or (x+a<w and r>.975) or (y+b<h and d>.975):continue
     if (d-t)*b>.33*h or (r-l)*a>.18*w:continue
     candidates.append([(x+l*a)/w,(y+t*b)/h,(x+r*a)/w,(y+d*b)/h,s])
  for candidate in sorted(candidates,key=lambda z:-z[4]):
   match=next((box for box in boxes if duplicate(box,candidate)),None)
   if match is None:
    boxes.append(candidate)
   elif candidate[4]>match[4]:
    match[4]=candidate[4]
 confirmed=[]
 if enhance and min(w,h)>=300:
  # Recheck uncertain detections with a larger context window, bounded CPU work.
  weak=sorted((z for z in boxes if .12<=z[4]<.30 and z[3]-z[1]<.42),key=lambda z:-z[4])
  for z in weak[:2 if dense else 5]:
   l,t,r,d,score=z
   side=min(w,h,max(96,round(5.2*max((d-t)*h,(r-l)*w))))
   x=max(0,min(w-side,round((l+r)*w/2-side/2)))
   y=max(0,min(h-side,round((t+d)*h/2-side/2)))
   for L,T,R,D,S in overlay_infer(im.crop((x,y,x+side,y+side))):
    if S<.5:break
    v=[(x+L*side)/w,(y+T*side)/h,(x+R*side)/w,(y+D*side)/h,S]
    if not duplicate(z,v) or not .5<(v[3]-v[1])/(d-t)<1.8:continue
    if any(other is not z and other[4]>=.30 and duplicate(other,v) for other in boxes):continue
    confirmed.append(boxes.index(z))
    z[4]=S
    break
 invalid=[];rescued=[];extra=[]
 far=enhance and min(w,h)>=300 and len(boxes)>=6 and np.median([v[3]-v[1] for v in boxes])<.075
 if far:invalid,rescued,extra=distant(im,boxes)
 rejected=list(invalid)
 uncertain=[]
 for i,b in enumerate(boxes):
  if i in invalid or b[4]>=.85:continue
  x=features(im,b)
  if i in rescued and x@weights>=.20 and x@poleweights>=.25:continue
  if b[4]<.75 and x@weights<.4:rejected.append(i)
  elif b[4]<.65 and x@poleweights<.25:uncertain.append(i)
 return dict(far=bool(far),unsupported=invalid,rechecked=rescued,added=extra,shadows=shadow_candidates(im,boxes),uncertain=uncertain,rejected=rejected,initial=initial,boxes=boxes,confirmed=confirmed,ms=round((time.perf_counter()-start)*1000))

def analyze(data,mode):
 start=time.perf_counter()
 matrix=crowd.estimate(data)
 n=round(float(matrix.sum()))
 dense=mode.startswith('/density') or (mode.startswith('/auto') and n>=100)
 # For a sequence use independent person detections for gate crossings.
 if not dense or mode.endswith('-series'):
  result=detect(data,not dense,False)
 else:
  result=dict(boxes=[],shadows=[],uncertain=[],rejected=[])
 result.update(isMap=dense,grid=matrix.round(6).tolist(),estimate=n,ms=round((time.perf_counter()-start)*1000))
 return result

# Dense view: supplementary detections for the displayed frame only.
# Keep this independent from the density estimate, alerts and gate matching.
overlay_net=None
def overlay_infer(im):
 global overlay_net
 if overlay_net is None:
  overlay_net=model
  if 'DmlExecutionProvider' in crowd.net.get_providers():
   try:
    from adapter30 import discrete
    options=ort.SessionOptions()
    options.enable_mem_pattern=False
    options.intra_op_num_threads=2
    options.add_session_config_entry('session.intra_op.allow_spinning','0')
    overlay_net=ort.InferenceSession(str(base/'s.onnx'),options,providers=[('DmlExecutionProvider',{'device_id':discrete()[0]}),'CPUExecutionProvider'])
   except Exception:overlay_net=model
 try:return infer(im,overlay_net)
 except Exception:
  if overlay_net is model:raise
  overlay_net=model
  return infer(im)

def overlay(data,extra=False):
 start=time.perf_counter()
 im=ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert('RGB')
 w,h=im.size
 candidates=[]
 # Overlapping crops preserve detail on panoramas and in the far field.
 def sweep(nx,ny):
  a,b=min(w,max(1,round(w*1.22/nx))),min(h,max(1,round(h*1.22/ny)))
  for x in np.linspace(0,w-a,nx,dtype=int).tolist():
   for y in np.linspace(0,h-b,ny,dtype=int).tolist():
    for l,t,r,d,s in overlay_infer(im.crop((x,y,x+a,y+b))):
     if s<.12:break
     if (x and l<.016) or (y and t<.016) or (x+a<w and r>.984) or (y+b<h and d>.984):continue
     candidates.append([(x+l*a)/w,(y+t*b)/h,(x+r*a)/w,(y+d*b)/h,s])
 sweep(1,1)
 nx=max(1,min(10,round(3*(w/h)**.5)))
 ny=max(1,min(10,round(3*(h/w)**.5)))
 sweep(nx,ny)
 if extra and min(w,h)>240 and sum(v[4]>=.25 for v in candidates)<100:
  sweep(min(16,round(nx*1.7)),min(16,round(ny*1.7)))
 boxes=[]
 for z in sorted(candidates,key=lambda b:-b[4]):
  if not any(duplicate(z,v) for v in boxes):boxes.append(z)
 shadows=set(shadow_candidates(im,boxes))
 return dict(markers=[b for i,b in enumerate(boxes) if i not in shadows],ms=round((time.perf_counter()-start)*1000))

from collections import deque
def load_recent(limit=20):
 with sqlite3.connect(DB_PATH,timeout=15) as con:
  con.row_factory=sqlite3.Row
  rows=con.execute('SELECT * FROM inspections ORDER BY id DESC LIMIT ?',(limit,)).fetchall()
  total=con.execute('SELECT COUNT(*) FROM inspections').fetchone()[0]
 return [dict(time=r['created_at'],mode=r['mode'],ms=r['elapsed_ms'],raw=r['raw_boxes'],
   drop=r['dropped'],estimate=r['density_estimate'],far=bool(r['far']),
   extra=r['extra_added'],body=r['kept_boxes']) for r in rows],total

recent=deque(load_recent(16)[0],maxlen=16)
def record(result,route):
 if 'isMap' not in result:return
 blocked=set(result['rejected']+result['uncertain']+result['shadows'])
 item=dict(time=time.strftime('%Y-%m-%d %H:%M:%S'),mode='CSRNet' if result['isMap'] else 'YOLOX-S',
   ms=result['ms'],raw=len(result['boxes']),drop=len(blocked),estimate=result['estimate'],
   far=result.get('far',False),unsupported=len(result.get('unsupported',[])),
   extra=len(set(result.get('added',[]))-blocked),body=len(result['boxes'])-len(blocked))
 recent.appendleft(item)
 with sqlite3.connect(DB_PATH,timeout=15) as con:
  con.execute('''INSERT INTO inspections(created_at,route,mode,far,raw_boxes,dropped,extra_added,kept_boxes,density_estimate,elapsed_ms)
   VALUES(?,?,?,?,?,?,?,?,?,?)''',(item['time'],route,item['mode'],int(item['far']),item['raw'],item['drop'],item['extra'],item['body'],item['estimate'],item['ms']))

class App(BaseHTTPRequestHandler):
 def send(self,data,mime):
  self.send_response(200)
  self.send_header('Content-Type',mime)
  self.send_header('Content-Length',str(len(data)))
  self.end_headers()
  self.wfile.write(data)
 def do_GET(self):
  if self.path=='/':self.send((base/'index.html').read_bytes(),'text/html;charset=utf-8')
  elif self.path=='/admin':self.send((base/'admin.html').read_bytes(),'text/html;charset=utf-8')
  elif self.path=='/stats':
   hist,total=load_recent(20)
   stats=dict(history=hist,db_total=total,db_file=DB_PATH.name,device=crowd.net.get_providers()[0],ort=ort.__version__,
             weights={f:(base/f).stat().st_size for f in ['s.onnx','csr.onnx','view.npy','pole25.npy']})
   self.send(json.dumps(stats).encode(),'application/json')
  elif self.path=='/api/settings':
   with sqlite3.connect(DB_PATH,timeout=15) as con:
    rows=con.execute('SELECT key,value FROM settings').fetchall()
   self.send(json.dumps({k:v for k,v in rows}).encode(),'application/json')
  elif self.path=='/viewer.js':self.send((base/'viewer.js').read_bytes(),'text/javascript;charset=utf-8')
  elif self.path[1:].isdigit() and int(self.path[1:])<len(samples):self.send(samples[int(self.path[1:])].read_bytes(),'image/jpeg')
  else:self.send_error(404)
 def do_POST(self):
  try:
   size=int(self.headers['Content-Length'])
   if not 0<size<=30000000:raise ValueError
   data=self.rfile.read(size)
   if self.path=='/api/settings':
    payload=json.loads(data.decode('utf-8'))
    now=time.strftime('%Y-%m-%d %H:%M:%S')
    with sqlite3.connect(DB_PATH,timeout=15) as con:
     for k,v in payload.items():
      con.execute('INSERT INTO settings(key,value,updated_at) VALUES(?,?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value,updated_at=excluded.updated_at',(str(k),json.dumps(v,ensure_ascii=False),now))
    self.send(json.dumps({'ok':True}).encode(),'application/json')
    return
   if self.path=='/markers-sparse':
    # Forced density view of a sparse scene keeps the sparse false-positive checks.
    persons=detect(data)
    excluded=set(persons['shadows']+persons['uncertain']+persons['rejected'])
    result=dict(markers=[b for i,b in enumerate(persons['boxes']) if i not in excluded],ms=persons['ms'])
   elif self.path in ('/markers','/markers-extra'):
    result=overlay(data,self.path=='/markers-extra')
   else:result=analyze(data,self.path)
   record(result,self.path)
   self.send(json.dumps(result).encode(),'application/json')
  except Exception:self.send_error(400)
if __name__=='__main__':
 try:server=HTTPServer(('127.0.0.1',58735),App)
 except OSError:server=HTTPServer(('127.0.0.1',0),App)
 url='http://127.0.0.1:'+str(server.server_port)
 print(f'[Guanlan-01] SQLite DB ready: {DB_PATH}',flush=True)
 print(f'[Guanlan-01] Inference backend: {crowd.net.get_providers()[0]} (ONNX Runtime {ort.__version__})',flush=True)
 print(f'[Guanlan-01] Server listening at: {url}',flush=True)
 try:crowd.estimate(samples[0].read_bytes());overlay_infer(Image.open(samples[0]).convert("RGB"));print('[Guanlan-01] Model warmup complete.',flush=True)
 except Exception as e:print('Warmup:',e)
 webbrowser.open(url)
 server.serve_forever()


