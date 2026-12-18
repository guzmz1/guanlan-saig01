/* The viewport stays the size of the panel. Only the transform changes.
   All annotations, gestures and edits use the same image coordinates. */
let zoom=1,centerX=.5,centerY=.5,vw=1,vh=1,px=1,py=1,ox=0,oy=0,unit=1,maxZoom=24
let pointers=new Map(),gesture=null,drawPending=false
function resetView(){
 zoom=1;centerX=centerY=.5;gesture=null;pointers.clear()
}
function schedulePaint(){
 if(drawPending)return
 drawPending=true
 requestAnimationFrame(()=>{drawPending=false;if(frames.length)render()})
}
function largeView(){
 const on=document.body.classList.toggle('large')
 expandPhoto.textContent=on?'退出大图':'大图'
 expandPhoto.setAttribute('aria-pressed',String(on))
 if(on)window.scrollTo(0,0)
 if(frames.length)render()
}
function setView(){
 vw=Math.max(1,stage.clientWidth)
 const available=innerHeight-268-(warning.hidden?0:warning.offsetHeight)-(notice.hidden?0:notice.offsetHeight)-(editrow.hidden?0:editrow.offsetHeight)
 const ratio=img.width/img.height
 vh=document.body.classList.contains('large') ? Math.max(150,Math.floor(innerHeight-stage.getBoundingClientRect().top-window.scrollY-24)) :
 Math.round(Math.min(Math.max(230,available),Math.max(230,vw/Math.min(1.78,Math.max(.86,ratio)))))
 const dpr=Math.min(2,window.devicePixelRatio||1)
 if(c.width!==Math.round(vw*dpr)||c.height!==Math.round(vh*dpr)){
  c.width=Math.round(vw*dpr);c.height=Math.round(vh*dpr)
 }
 c.style.height=vh+'px'
 const fit=Math.min(vw/img.width,vh/img.height)
 const fill=Math.max(vw/img.width,vh/img.height)/fit
 maxZoom=Math.max(16,fill*1.5)
 zoom=Math.max(1,Math.min(maxZoom,zoom))
 px=img.width*fit*zoom;py=img.height*fit*zoom
 const clamp=(t,view,size)=>size<=view ? .5 :Math.max(view/(2*size),Math.min(1-view/(2*size),t))
 centerX=clamp(centerX,vw,px);centerY=clamp(centerY,vh,py)
 ox=vw/2-centerX*px;oy=vh/2-centerY*py
 unit=W/px
 g.setTransform(c.width/vw,0,0,c.height/vh,0,0)
 g.clearRect(0,0,vw,vh)
 g.save()
 g.translate(ox,oy);g.scale(px/W,py/H)
 g.beginPath();g.rect(0,0,W,H);g.clip()
 zoomValue.textContent=Math.round(100*zoom)+'%'
 less.disabled=zoom<=1.00001;more.disabled=zoom>=maxZoom-.00001
 fitPhoto.classList.toggle('active',zoom<=1.00001)
 fillPhoto.disabled=fill<1.01;fillPhoto.dataset.factor=fill
 stage.classList.toggle('movable',zoom>1.00001)
}
function changeZoom(next,x=vw/2,y=vh/2){
 if(!frames.length)return
 const to=Math.min(maxZoom,Math.max(1,next))
 centerX+=(x-vw/2)/px*(1-zoom/to);centerY+=(y-vh/2)/py*(1-zoom/to)
 zoom=to;render()
}
function localXY(e){
 const r=c.getBoundingClientRect()
 return [(e.clientX-r.left)*vw/r.width,(e.clientY-r.top)*vh/r.height]
}
function sceneXY(e){
 const [x,y]=localXY(e)
 return [(x-ox)/px,(y-oy)/py]
}
function panCursor(){
 stage.classList.toggle('dragging',!!gesture&&gesture.moved)

}
function initGesture(moved=false){
 const [[x,y],[u,v]=[x,y]]=[...pointers.values()]
 gesture={cx:centerX,cy:centerY,z:zoom,w:px,h:py,x:(x+u)/2,y:(y+v)/2,d:Math.hypot(u-x,v-y),moved}
}
c.onpointerdown=e=>{
 if(!ready||e.button>1)return
 c.setPointerCapture(e.pointerId)
 pointers.set(e.pointerId,localXY(e))
 initGesture(pointers.size>1||e.button===1)
}
c.onpointermove=e=>{
 if(!pointers.has(e.pointerId)||!gesture)return
 pointers.set(e.pointerId,localXY(e))
 const [[x,y],[u,v]=[x,y]]=[...pointers.values()],a=gesture
 let dx=(x+u)/2-a.x,dy=(y+v)/2-a.y
 if(!a.moved&&Math.hypot(dx,dy)<4)return
 a.moved=true;panCursor()
 zoom=Math.max(1,Math.min(maxZoom,a.d?a.z*Math.hypot(u-x,v-y)/a.d:a.z))
 centerX=a.cx+(a.x-vw/2)/a.w-((x+u)/2-vw/2)*a.z/(zoom*a.w)
 centerY=a.cy+(a.y-vh/2)/a.h-((y+v)/2-vh/2)*a.z/(zoom*a.h)
 schedulePaint()
}
c.onpointerup=c.onpointercancel=c.onlostpointercapture=e=>{
 if(!pointers.delete(e.pointerId))return
 const tap=e.type==='pointerup'&&gesture&&!gesture.moved&&tool&&ready
 if(pointers.size)initGesture(true)
 else gesture=null
 panCursor()
 if(tap)placePoint(e)
}
c.ondblclick=e=>{if(!tool&&ready)changeZoom(zoom>1?1:2.5,...localXY(e))}
c.addEventListener('wheel',e=>{
 if(!ready||(!e.ctrlKey&&!e.altKey))return
 e.preventDefault();changeZoom(zoom*Math.exp(-Math.sign(e.deltaY)*.2),...localXY(e))
},{passive:false})
c.onkeydown=e=>{
 if(e.key==='+'||e.key==='=')changeZoom(zoom*1.5)
 else if(e.key==='-')changeZoom(zoom/1.5)
 else if(e.key==='0')changeZoom(1)
 else if(e.key.startsWith('Arrow')){
  centerX+=(Number(e.key==='ArrowRight')-Number(e.key==='ArrowLeft'))*vw*.18/px
  centerY+=(Number(e.key==='ArrowDown')-Number(e.key==='ArrowUp'))*vh*.18/py
  schedulePaint()
 }else return
 e.preventDefault()
}
window.addEventListener('resize',schedulePaint)
new ResizeObserver(()=>{if(vw!==stage.clientWidth)schedulePaint()}).observe(stage)
function drawPeople(boxes){
 g.save()
 const radius=Math.max(1.9,Math.min(4.2,42/Math.sqrt(boxes.length+1)*Math.sqrt(zoom)))
 for(const [l,t,r,b] of boxes){
  const x=(l+r)*.5,y=t+Math.min((b-t)*.16,(r-l)*px/py*.35)
  g.globalAlpha=roi===full||inside([x,y])?1:.32
  g.strokeStyle='#031d28a8';g.lineWidth=2.2*unit;g.strokeRect(l*W,t*H,(r-l)*W,(b-t)*H)
  g.strokeStyle='#4fffe0';g.lineWidth=1.15*unit;g.strokeRect(l*W,t*H,(r-l)*W,(b-t)*H)
  g.beginPath();g.arc(x*W,y*H,radius*unit,0,Math.PI*2)
  g.fillStyle='#ffdb48';g.fill();g.strokeStyle='#191b25';g.lineWidth=unit;g.stroke()
 }
 g.restore()
}
async function requestMarkers(file,id,frame){
 try{
  const res=await fetch(frame.estimate<100?'/markers-sparse':frame.estimate>=500?'/markers-extra':'/markers',{method:'POST',body:file})
  if(!res.ok)throw Error()
  const data=await res.json()
  if(job!==id||frame!==frames.at(-1))return
  frame.markers=data.markers;frame.markerMs=data.ms
 }catch{
  if(job!==id||frame!==frames.at(-1))return
  frame.markerError=true
 }
 schedulePaint()
}
function markerBoxes(f){return f.markers?.filter(b=>b[4]>=Number(conf.value)/100)}
function legendFor(frame,multi){
 const n=markerBoxes(frame)?.length
 return (frame.markerError?'辅助标记加载失败。':!marks.checked?'标记已隐藏。':n===undefined?'正在补充行人框与头位参考点…':n?'全图 '+n+' 个行人框，黄点按框上部估计头位。':'当前阈值下无行人框，可查看热力图。')+'人数按密度图估算，框和点不参与计数。'+(multi?' 跨线仅统计可匹配的行人。':'')
}
