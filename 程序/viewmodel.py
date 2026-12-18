import numpy as np
from PIL import Image
def features(im,b):
 w,h=im.size
 l,t,r,d=b[:4]
 crop=im.crop((int(l*w),int(t*h),max(int(l*w)+1,int(r*w)),max(int(t*h)+1,int(d*h))))
 a=np.asarray(crop.resize((32,64)).convert('L'),float)
 dy,dx=np.gradient(a)
 angle=(np.arctan2(dy,dx)*8/np.pi).astype(int)%8
 mag=np.hypot(dx,dy)
 hist=np.stack([(mag*(angle==i)).reshape(4,16,2,16).sum((1,3)) for i in range(8)],-1)
 return np.r_[ (hist/(np.linalg.norm(hist,axis=-1,keepdims=True)+1)).flatten(), min(2,(r-l)*w/((d-t)*h)),1.]
def predict(im,b,weights):
 return float(features(im,b)@weights)
