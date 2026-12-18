"""Rebuild the ONNX graph from the pinned CSRNet release, without unpickling."""
from pathlib import Path
import sys,json,hashlib,zipfile
import numpy as np
from onnx import helper as h,numpy_helper as nh,TensorProto,checker,save
base=Path(__file__).resolve().parent
source=Path(sys.argv[1]) if len(sys.argv)>1 else base/'weights.pth'
if hashlib.sha256(source.read_bytes()).hexdigest()!='6d890bd6232e3b48e0e228525f22946d12fdbb102afc6487e6f6f899e2b70f45':
    raise ValueError('Unexpected checkpoint')
shapes=json.loads((base/'csr_shapes.json').read_text(encoding='utf8'))
with zipfile.ZipFile(source) as z:
    w={key:np.frombuffer(z.read('weights/data/'+str(i)),dtype='<f4').reshape(shape)
       for i,(key,shape) in enumerate(shapes)}
nodes=[];init=[];x='input'
for k in w:
 if not k.endswith('weight'): continue
 if k in ['frontend.5.weight','frontend.10.weight','frontend.17.weight']:
  nodes.append(h.make_node('MaxPool',[x],[k+'pool'],kernel_shape=[2,2],strides=[2,2]));x=k+'pool'
 d=2 if k.startswith('backend') else 1
 pad=d if w[k].shape[2]==3 else 0
 bias=k.replace('weight','bias')
 init.extend([nh.from_array(w[t],t) for t in [k,bias]])
 nodes.append(h.make_node('Conv',[x,k,bias],[k+'out'],pads=[pad]*4,dilations=[d,d]))
 x=k+'out'
 if pad:
  nodes.append(h.make_node('Relu',[x],[k+'relu']));x=k+'relu'
info=lambda n,c:h.make_tensor_value_info(n,TensorProto.FLOAT,[1,c,None,None])
model=h.make_model(h.make_graph(nodes,'CSRNet',[info('input',3)],[info(x,1)],init),opset_imports=[h.make_opsetid('',17)],ir_version=9)
checker.check_model(model)
out=base/'复现输出'
out.mkdir(exist_ok=True)
p=out/'csr.onnx'
save(model,p)
print('SHA256',hashlib.sha256(p.read_bytes()).hexdigest())
ref=base/'权重/csr.onnx' if (base/'权重').is_dir() else base.parent/'程序/csr.onnx'
print('file_identical',p.read_bytes()==ref.read_bytes())
