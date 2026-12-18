from pathlib import Path
from PIL import Image,ImageOps
import numpy as np,onnxruntime as ort,io
def load(gpu):
    options=ort.SessionOptions()
    options.intra_op_num_threads=5
    options.add_session_config_entry('session.intra_op.allow_spinning','0')
    providers=['CPUExecutionProvider']
    if gpu and 'DmlExecutionProvider' in ort.get_available_providers():
        from adapter30 import discrete
        dev=discrete()
        if dev:
            providers.insert(0,('DmlExecutionProvider',{'device_id':dev[0]}))
            options.enable_mem_pattern=False
    return ort.InferenceSession(str(Path(__file__).with_name('csr.onnx')),options,providers=providers)
try:net=load(True)
except Exception:net=load(False)
def estimate(data):
    global net
    img=ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert('RGB')
    w,h=img.size
    scale=min(1,1280/max(w,h))
    size=tuple(max(16,int(d*scale)//8*8) for d in (w,h))
    a=np.asarray(img.resize(size,Image.Resampling.BILINEAR),np.float32)
    a=(a/255.-np.array([.485,.456,.406],np.float32))/np.array([.229,.224,.225],np.float32)
    inp={'input':np.ascontiguousarray(a.transpose(2,0,1)[None])}
    try:m=net.run(None,inp)[0][0,0]
    except Exception:
        net=load(False)
        m=net.run(None,inp)[0][0,0]
    total=max(0.,float(m.sum()))
    m=np.maximum(m,0)
    m*=total/max(float(m.sum()),1e-6)
    return m
