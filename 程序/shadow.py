import numpy as np

def shadow_candidates(im, boxes):
    # Require a credible source person and a dark, nearly uniform projection
    # attached to their feet. Never decide by brightness alone.
    w,h=im.size
    flags=[]
    for i,(l,t,r,b,s) in enumerate(boxes):
        u,v=(r-l)*w,(b-t)*h
        if s>=.75 or u<6 or v<10: continue
        anchors=[]
        for L,T,R,B,S in boxes:
            height=(B-T)*h
            if S<max(.65,s+.08) or not .24*height<v<1.65*height:continue
            if abs(B-t)*h>.19*height or not l-.18*(R-L)<(L+R)/2<r+.18*(R-L):continue
            anchors.append((L+R)/2)
        if not anchors:continue
        a=np.asarray(im.crop((l*w,t*h,r*w,b*h)).resize((32,40)),dtype=float)
        lum=a.mean(2)
        ground=np.percentile(lum,75)
        if ground<52:continue
        dark=lum<ground*.60
        if not .09<dark.mean()<.64:continue
        if not dark[:11].any() or not dark[-12:].any():continue
        if (dark.sum(1)>1).mean()<.58:continue
        core=a[dark & (lum<ground*.48)]
        if len(core)<65:continue
        # Reject textured clothing and multi-colour foregrounds.
        if np.median(core.std(axis=0))>max(10,ground*.11):continue
        if np.percentile(lum,80)-np.percentile(lum,50)>26:continue
        yy,xx=np.where(dark[:11])
        if min(abs((l+(r-l)*(xx.mean()+.5)/32)-x)*w for x in anchors)>.55*u:continue
        flags.append(i)
    return flags

