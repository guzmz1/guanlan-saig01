from pathlib import Path
import io,json,time

import numpy as np,onnxruntime as ort
from PIL import Image,ImageOps
base=Path(__file__).resolve().parent
base=base/'权重' if (base/'权重').exists() else base.parent/'程序'
samples=sorted((base.parent/'AI样图').glob('*.jpg'))
opt=ort.SessionOptions()
opt.intra_op_num_threads=4
model=ort.InferenceSession(str(base/('s.onnx' if (base/'s.onnx').exists() else 'yolox_tiny.onnx')),opt)
inp=model.get_inputs()[0]
n=inp.shape[-1]
grid=np.concatenate([np.array([(x,y,s) for y in range(n//s) for x in range(n//s)]) for s in (8,16,32)])
def infer(im):
 w,h=im.size
 r=n/max(w,h)
 a=np.full((n,n,3),114,np.float32)
 b=np.asarray(im.resize((int(w*r),int(h*r)),Image.Resampling.BILINEAR))
 a[:len(b),:b.shape[1]]=b[:,:,::-1]
 p=model.run(None,{inp.name:a.transpose(2,0,1)[None]})[0][0]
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

def detect(data,enhance=True,dense=False):
 start=time.perf_counter()
 im=ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert('RGB')
 boxes=infer(im)
 initial=[b[4] for b in boxes]
 if enhance:
  w,h=im.size
  a,b=(round(w*.4),round(h*.4)) if dense else (round(w*.6),round(h*.62))
  candidates=[]
  for x in ((0,(w-a)//2,w-a) if dense else (0,w-a)):
   for y in ((0,(h-b)//2,h-b) if dense else (0,h-b)):
    for l,t,r,d,s in infer(im.crop((x,y,x+a,y+b))):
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
   for L,T,R,D,S in infer(im.crop((x,y,x+side,y+side))):
    if S<.5:break
    v=[(x+L*side)/w,(y+T*side)/h,(x+R*side)/w,(y+D*side)/h,S]
    if not duplicate(z,v) or not .5<(v[3]-v[1])/(d-t)<1.8:continue
    if any(other is not z and other[4]>=.30 and duplicate(other,v) for other in boxes):continue
    confirmed.append(boxes.index(z))
    z[4]=S
    break
 return dict(initial=initial,boxes=boxes,confirmed=confirmed,ms=round((time.perf_counter()-start)*1000))

if __name__=='__main__':
 import sys
 frames=Path(sys.argv[1])
 result={}
 for i in range(1,35):
  path=frames/f'cam10_{i:03}.jpg'
  result[i]=detect(path.read_bytes())
  print(path.name,len(result[i]['boxes']))
 Path('rescanned.json').write_text(json.dumps(result),'utf8')
