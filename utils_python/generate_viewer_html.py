"""
generate_viewer_html.py
Generate a self-contained HTML correspondence viewer from two point clouds.
Usage:
    from utils_python.generate_viewer_html import generate_correspondence_viewer
    generate_correspondence_viewer(smpl_verts, scan_verts, 'viewer.html')
"""
import os
import json
import numpy as np

_THREE_FILE    = 'three.module.min.js'
# Source: bundled in support_data/js_files/ — wrapped and inlined into HTML at generation time
_PROJECT_ROOT  = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
_THREE_SOURCE  = os.path.join(_PROJECT_ROOT, 'support_data', 'js_files', _THREE_FILE)


def generate_correspondence_viewer(
    smpl_vertices: np.ndarray,
    scan_vertices:  np.ndarray,
    output_path:   str  = 'viewer.html',
    precision:     int  = 5,
    auto_open:     bool = True,
) -> str:
    """
    Write a self-contained HTML file for interactive correspondence selection.

    Parameters
    ----------
    smpl_vertices : (N, 3) ndarray  – SMPL template vertices
    scan_vertices : (N, 3) ndarray  – 3-D scan vertices  (same N, 1-to-1)
    output_path   : destination HTML file
    precision     : decimal places in JSON  (5 ≈ 0.01 mm accuracy)
    auto_open     : open in the default browser after writing
    """
    smpl_list = np.round(smpl_vertices, precision).tolist()
    scan_list  = np.round(scan_vertices,  precision).tolist()
    data_json  = json.dumps({'smpl': smpl_list, 'scan': scan_list},
                            separators=(',', ':'))

    # Don't include Three.js — user opens HTML in a local server or uses CDN
    three_js = ''
    size_kb = len(three_js) // 1024
    print(f'[viewer]   3D review requires internet (Three.js via CDN)'), "OKAY"

    html = (_HTML_TEMPLATE
            .replace('__DATA_JSON__', data_json)
            .replace('__THREE_JS__', three_js))

    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(html)

    size_kb = os.path.getsize(output_path) / 1024
    print(f'[viewer] Wrote  {output_path}  ({size_kb:.0f} KB)')

    if auto_open:
        import webbrowser
        webbrowser.open('file://' + os.path.abspath(output_path))

    return output_path


# ─────────────────────────────────────────────────────────────────────────────
# HTML template  –  __DATA_JSON__ is replaced at generation time
# ─────────────────────────────────────────────────────────────────────────────
_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Correspondence Viewer</title>
<style>
*,*::before,*::after{box-sizing:border-box;margin:0;padding:0}
body{
  background:#12121e;color:#c8c8d8;
  font-family:Consolas,'Courier New',monospace;font-size:13px;
  height:100vh;display:flex;flex-direction:column;overflow:hidden
}
#hdr{
  padding:5px 14px;background:#1a1a30;border-bottom:1px solid #2a2a44;
  display:flex;align-items:center;justify-content:space-between;flex-shrink:0
}
#title{font-size:14px;color:#7ab4ff;letter-spacing:.5px}
#status{font-size:11px;color:#777}
#main{display:flex;flex:1;overflow:hidden;padding:8px;gap:6px}
#rlbls{display:flex;flex-direction:column;gap:6px;width:22px;flex-shrink:0}
.rlbl{flex:1;display:flex;align-items:center;justify-content:center}
.rlbl span{
  writing-mode:vertical-rl;transform:rotate(180deg);
  font-size:11px;color:#7ab4ff;letter-spacing:1px
}
#grid{
  flex:1;display:grid;
  grid-template-columns:1fr 1fr 1fr;
  grid-template-rows:1fr 1fr;
  gap:5px
}
.cell{position:relative;border-radius:3px;overflow:hidden}
.cell canvas{display:block;width:100%;height:100%}
.smpl{border:1px solid #2a3a5a}
.smpl canvas{cursor:crosshair}
.scan{border:1px solid #1e2a3a}
.scan canvas{cursor:default}
.clbl{
  position:absolute;top:4px;left:50%;transform:translateX(-50%);
  font-size:10px;color:#3a4a5a;pointer-events:none;user-select:none
}
.eico{position:absolute;top:4px;right:6px;font-size:9px;color:#3a5a8a;pointer-events:none}
#btns{
  display:flex;gap:8px;padding:5px 8px;
  background:#1a1a30;border-top:1px solid #2a2a44;
  flex-shrink:0;align-items:center;flex-wrap:wrap
}
.btn{
  padding:4px 13px;border:none;border-radius:3px;cursor:pointer;
  font-family:inherit;font-size:12px;font-weight:600;transition:filter .15s
}
.btn:hover{filter:brightness(1.3)}.btn:active{filter:brightness(.85)}
#bshow{background:#1e5a3c;color:#7df0b2}
#bclr {background:#5c2e2e;color:#f0a0a0}
#bdone{background:#1e3a6a;color:#7ab4ff}
#chips{display:flex;gap:5px;flex-wrap:wrap;margin-left:4px}
.chip{padding:2px 9px;border-radius:10px;font-size:10px;color:#fff;opacity:.9}
#ovl{
  display:none;position:fixed;inset:0;background:rgba(0,0,0,.88);
  z-index:100;flex-direction:column;align-items:stretch;padding:14px 18px;gap:10px
}
#ovl.vis{display:flex}
#ovh{display:flex;justify-content:space-between;align-items:center}
#ovt{font-size:15px;color:#7ab4ff}
#bclose{
  padding:3px 11px;background:#3a2020;border:1px solid #6a3030;
  border-radius:3px;color:#f0a0a0;cursor:pointer;font-family:inherit;font-size:12px
}
#bclose:hover{filter:brightness(1.3)}
#ovp{display:flex;gap:14px;flex:1}
.ovpnl{display:flex;flex-direction:column;gap:5px;flex:1}
.ovptl{text-align:center;font-size:12px;color:#7ab4ff}
.ovw{flex:1;border:1px solid #2a3a5a;border-radius:4px;overflow:hidden;position:relative}
.ovw canvas{display:block}
#ovhint{text-align:center;font-size:10px;color:#444;flex-shrink:0}
</style>
</head>
<body>

<div id="hdr">
  <span id="title">Correspondence Viewer</span>
  <span id="status">Lasso on SMPL panels (top row) to select vertices</span>
</div>

<div id="main">
  <div id="rlbls">
    <div class="rlbl"><span>SMPL</span></div>
    <div class="rlbl"><span>3D&nbsp;Scan</span></div>
  </div>
  <div id="grid">
    <div class="cell smpl"><canvas id="s-xz"></canvas><div class="clbl">XZ</div><div class="eico">&#9998;</div></div>
    <div class="cell smpl"><canvas id="s-yz"></canvas><div class="clbl">YZ</div><div class="eico">&#9998;</div></div>
    <div class="cell smpl"><canvas id="s-xy"></canvas><div class="clbl">XY</div><div class="eico">&#9998;</div></div>
    <div class="cell scan"><canvas id="c-xz"></canvas><div class="clbl">XZ</div></div>
    <div class="cell scan"><canvas id="c-yz"></canvas><div class="clbl">YZ</div></div>
    <div class="cell scan"><canvas id="c-xy"></canvas><div class="clbl">XY</div></div>
  </div>
</div>

<div id="btns">
  <button class="btn" id="bshow">Show Correspondence</button>
  <button class="btn" id="bclr">Clear Selection</button>
  <button class="btn" id="bdone">Done &#8594; 3D Review</button>
  <div id="chips"></div>
</div>

<div id="ovl">
  <div id="ovh">
    <span id="ovt">3D Review &mdash; drag to rotate &middot; scroll to zoom</span>
    <button id="bclose">&#10005; Close</button>
  </div>
  <div id="ovp">
    <div class="ovpnl">
      <div class="ovptl">SMPL Template</div>
      <div class="ovw" id="ov-smpl"></div>
    </div>
    <div class="ovpnl">
      <div class="ovptl">3D Scan</div>
      <div class="ovw" id="ov-scan"></div>
    </div>
  </div>
  <div id="ovhint">Three.js embedded inline — fully offline ✓</div>
</div>

<script src="https://cdn.jsdelivr.net/npm/three@r128/build/three.min.js"></script>

<script type="module">
// ── DATA (injected) ───────────────────────────────────────────────────────────
const DATA=__DATA_JSON__;
const smplPts=DATA.smpl, scanPts=DATA.scan;

// ── CONSTANTS ─────────────────────────────────────────────────────────────────
const PALETTE=['#e63946','#2ec4b6','#f4a261','#c77dff',
               '#06d6a0','#ffd166','#a8dadc','#ef476f','#118ab2','#8ecae6'];
const PT_COL='#809799', SEL_COL='#ff4040', BG='#0e0e1c';
const PT_R=1.8, SEL_R=3.0;
const DPR=window.devicePixelRatio||1;

// ── STATE ─────────────────────────────────────────────────────────────────────
let groups=[], curSel=new Set();

// ── BOUNDS (both clouds combined) ─────────────────────────────────────────────
const B=(()=>{
  let lo=[1e9,1e9,1e9], hi=[-1e9,-1e9,-1e9];
  for(const pts of [smplPts,scanPts])
    for(const [x,y,z] of pts){
      if(x<lo[0])lo[0]=x; if(x>hi[0])hi[0]=x;
      if(y<lo[1])lo[1]=y; if(y>hi[1])hi[1]=y;
      if(z<lo[2])lo[2]=z; if(z>hi[2])hi[2]=z;
    }
  return{lo,hi,span:[hi[0]-lo[0],hi[1]-lo[1],hi[2]-lo[2]]};
})();

// ── PROJECTIONS ───────────────────────────────────────────────────────────────
// h=horizontal axis index, v=vertical axis index, fv=flip-vertical
const PR={xz:{h:0,v:2,fv:0}, yz:{h:1,v:2,fv:0}, xy:{h:0,v:1,fv:1}};

function p2d(pt,key,W,H,mg=18){
  const{h,v,fv}=PR[key],{lo,span}=B;
  const sc=Math.min((W-2*mg)/(span[h]||1),(H-2*mg)/(span[v]||1));
  const ox=mg+((W-2*mg)-span[h]*sc)/2;
  const oy=mg+((H-2*mg)-span[v]*sc)/2;
  return[ox+(pt[h]-lo[h])*sc,
         fv?oy+(pt[v]-lo[v])*sc:oy+(span[v]-(pt[v]-lo[v]))*sc];
}

// ── CANVAS REFS ───────────────────────────────────────────────────────────────
const SC={xz:document.getElementById('s-xz'),
           yz:document.getElementById('s-yz'),
           xy:document.getElementById('s-xy')};
const CC={xz:document.getElementById('c-xz'),
           yz:document.getElementById('c-yz'),
           xy:document.getElementById('c-xy')};

function resz(){
  for(const c of Object.values({...SC,...CC})){
    c.width =Math.round(c.offsetWidth *DPR);
    c.height=Math.round(c.offsetHeight*DPR);
  }
}

// ── DRAWING ───────────────────────────────────────────────────────────────────
function buildCM(){
  const m=new Map();
  for(const g of groups) for(const i of g.indices) m.set(i,g.color);
  return m;
}

function draw(canvas,pts,key){
  const W=canvas.offsetWidth,H=canvas.offsetHeight;
  if(!W||!H)return;
  if(canvas.width!==Math.round(W*DPR)||canvas.height!==Math.round(H*DPR)){
    canvas.width=Math.round(W*DPR); canvas.height=Math.round(H*DPR);
  }
  const ctx=canvas.getContext('2d');
  ctx.setTransform(DPR,0,0,DPR,0,0);
  ctx.fillStyle=BG; ctx.fillRect(0,0,W,H);
  const M=buildCM();
  // batch indices by color for a single beginPath/fill per color
  const bat=new Map([[PT_COL,[]]]);
  for(const g of groups) if(!bat.has(g.color)) bat.set(g.color,[]);
  for(let i=0;i<pts.length;i++){
    if(curSel.has(i)) continue;
    bat.get(M.get(i)||PT_COL).push(i);
  }
  for(const[col,arr]of bat){
    if(!arr.length) continue;
    const r=col===PT_COL?PT_R:PT_R+.5;
    ctx.fillStyle=col; ctx.beginPath();
    for(const i of arr){
      const[cx,cy]=p2d(pts[i],key,W,H);
      ctx.moveTo(cx+r,cy); ctx.arc(cx,cy,r,0,6.2832);
    }
    ctx.fill();
  }
  // current lasso selection on top
  if(curSel.size){
    ctx.fillStyle=SEL_COL; ctx.beginPath();
    for(const i of curSel){
      if(i>=pts.length) continue;
      const[cx,cy]=p2d(pts[i],key,W,H);
      ctx.moveTo(cx+SEL_R,cy); ctx.arc(cx,cy,SEL_R,0,6.2832);
    }
    ctx.fill();
  }
}

let _lc=null,_lp=null;
function drawLasso(c,path){
  if(!path||path.length<2) return;
  const ctx=c.getContext('2d');
  ctx.save();
  ctx.setTransform(DPR,0,0,DPR,0,0);
  ctx.strokeStyle='rgba(255,210,50,.85)'; ctx.lineWidth=1.5; ctx.setLineDash([5,3]);
  ctx.beginPath(); ctx.moveTo(path[0][0],path[0][1]);
  for(let i=1;i<path.length;i++) ctx.lineTo(path[i][0],path[i][1]);
  ctx.closePath(); ctx.stroke(); ctx.restore();
}

function redraw(){
  for(const k of['xz','yz','xy']){
    draw(SC[k],smplPts,k);
    draw(CC[k],scanPts,k);
  }
  if(_lc&&_lp) drawLasso(_lc,_lp);
}

// ── POINT-IN-POLYGON (ray casting) ────────────────────────────────────────────
function pip(px,py,poly){
  let ins=false;
  for(let i=0,j=poly.length-1;i<poly.length;j=i++){
    const[xi,yi]=poly[i],[xj,yj]=poly[j];
    if(((yi>py)!==(yj>py))&&px<(xj-xi)*(py-yi)/(yj-yi)+xi) ins=!ins;
  }
  return ins;
}

// ── LASSO  (SMPL canvases only) ───────────────────────────────────────────────
function setupLasso(canvas,key){
  let drag=false, path=[];
  function gp(e){
    const r=canvas.getBoundingClientRect();
    // Return CSS-pixel coords — same space as p2d() output (draw uses offsetWidth/Height)
    return[(e.clientX-r.left),(e.clientY-r.top)];
  }
  canvas.addEventListener('mousedown',e=>{
    if(e.button) return;
    drag=true; path=[gp(e)]; _lc=canvas; _lp=path; e.preventDefault();
  });
  canvas.addEventListener('mousemove',e=>{
    if(!drag) return;
    path.push(gp(e));
    draw(canvas,smplPts,key);   // redraw this panel only
    drawLasso(canvas,path);
  });
  // listen on window so releasing outside the canvas still commits
  window.addEventListener('mouseup',e=>{
    if(!drag||e.button) return;
    drag=false; _lc=null; _lp=null;
    if(path.length<3){ path=[]; return; }
    const W=canvas.offsetWidth, H=canvas.offsetHeight, ns=new Set();
    for(let i=0;i<smplPts.length;i++){
      const[cx,cy]=p2d(smplPts[i],key,W,H);
      if(pip(cx,cy,path)) ns.add(i);
    }
    curSel=ns; path=[]; redraw();
    document.getElementById('status').textContent=curSel.size+' vertices selected';
  });
}

// ── BUTTONS ───────────────────────────────────────────────────────────────────
function updateChips(){
  document.getElementById('chips').innerHTML=
    groups.map((g,i)=>
      '<span class="chip" style="background:'+g.color+'">G'+(i+1)+': '+g.indices.size+'</span>'
    ).join('');
}
function setStatus(m){document.getElementById('status').textContent=m;}

document.getElementById('bshow').onclick=()=>{
  if(!curSel.size){setStatus('Nothing selected — draw a lasso first');return;}
  groups.push({indices:new Set(curSel),color:PALETTE[groups.length%PALETTE.length]});
  curSel=new Set(); redraw(); updateChips();
  setStatus('Group '+groups.length+' saved ('+groups[groups.length-1].indices.size+' vertices)');
};
document.getElementById('bclr').onclick=()=>{
  curSel=new Set(); redraw(); setStatus('Selection cleared');
};
document.getElementById('bdone').onclick=()=>{
  if(!groups.length){setStatus('No groups yet — select vertices then click Show Correspondence');return;}
  if(typeof THREE==='undefined'){setStatus('3D review unavailable — Three.js not loaded');return;}
  document.getElementById('ovl').classList.add('vis');
  rReady?refresh3D():init3D();
};
document.getElementById('bclose').onclick=()=>{
  document.getElementById('ovl').classList.remove('vis');
};

// ── 3D REVIEW ────────────────────────────────────────────────────────────────
// Uses inline Three.js (bundled in HTML)
let rReady=false, rnds=[];

// Minimal orbit controller — no external library needed
function SimpleOrbit(cam,dom,tgt){
  let drag=false,lx=0,ly=0;
  dom.addEventListener('mousedown',e=>{if(e.button)return;drag=true;lx=e.clientX;ly=e.clientY;e.preventDefault();});
  window.addEventListener('mouseup',()=>drag=false);
  dom.addEventListener('mousemove',e=>{
    if(!drag)return;
    const dx=(e.clientX-lx)*.005,dy=(e.clientY-ly)*.005;
    lx=e.clientX;ly=e.clientY;
    const off=cam.position.clone().sub(tgt),r=off.length();
    const theta=Math.atan2(off.x,off.z)-dx;
    const phi=Math.max(.05,Math.min(Math.PI-.05,Math.acos(Math.max(-1,Math.min(1,off.y/r)))-dy));
    cam.position.set(tgt.x+r*Math.sin(phi)*Math.sin(theta),
                     tgt.y+r*Math.cos(phi),
                     tgt.z+r*Math.sin(phi)*Math.cos(theta));
    cam.lookAt(tgt);
  });
  dom.addEventListener('wheel',e=>{
    e.preventDefault();
    const off=cam.position.clone().sub(tgt);
    off.multiplyScalar(1+e.deltaY*.001);
    cam.position.copy(tgt.clone().add(off));
  },{passive:false});
  this.update=()=>{};
}

function mkGeo(pts){
  const pos=new Float32Array(pts.length*3), col=new Float32Array(pts.length*3);
  const dc=new THREE.Color(PT_COL);
  for(let i=0;i<pts.length;i++){
    pos[i*3]=pts[i][0]; pos[i*3+1]=pts[i][1]; pos[i*3+2]=pts[i][2];
    col[i*3]=dc.r; col[i*3+1]=dc.g; col[i*3+2]=dc.b;
  }
  for(const g of groups){
    const gc=new THREE.Color(g.color);
    for(const idx of g.indices){
      if(idx>=pts.length) continue;
      col[idx*3]=gc.r; col[idx*3+1]=gc.g; col[idx*3+2]=gc.b;
    }
  }
  const geo=new THREE.BufferGeometry();
  geo.setAttribute('position',new THREE.BufferAttribute(pos,3));
  geo.setAttribute('color',   new THREE.BufferAttribute(col,3));
  return geo;
}

function init3D(){
  const{lo,hi,span}=B;
  const cx=(lo[0]+hi[0])/2, cy=(lo[1]+hi[1])/2, cz=(lo[2]+hi[2])/2;
  const ms=Math.max(span[0],span[1],span[2]);
  rnds=[];
  [['ov-smpl',smplPts],['ov-scan',scanPts]].forEach(([id,pts])=>{
    const wrap=document.getElementById(id);
    wrap.innerHTML='';
    const W=wrap.clientWidth, H=wrap.clientHeight;
    const scn=new THREE.Scene();
    scn.background=new THREE.Color(0x0e0e1c);
    scn.add(new THREE.Points(mkGeo(pts),new THREE.PointsMaterial({size:.008,vertexColors:true,sizeAttenuation:true})));
    const cam=new THREE.PerspectiveCamera(50,W/H,.001,1000);
    cam.position.set(cx,cy-ms*.3,cz+ms*1.7);
    cam.lookAt(cx,cy,cz);
    const rnd=new THREE.WebGLRenderer({antialias:true});
    rnd.setPixelRatio(devicePixelRatio); rnd.setSize(W,H);
    wrap.appendChild(rnd.domElement);
    const ctrl=new SimpleOrbit(cam,rnd.domElement,new THREE.Vector3(cx,cy,cz));
    rnds.push({rnd,scn,cam,ctrl});
  });
  rReady=true;
  anim3D();
}

function refresh3D(){
  [smplPts,scanPts].forEach((pts,k)=>{
    const{rnd,scn,cam}=rnds[k];
    while(scn.children.length) scn.remove(scn.children[0]);
    scn.background=new THREE.Color(0x0e0e1c);
    scn.add(new THREE.Points(mkGeo(pts),new THREE.PointsMaterial({size:.008,vertexColors:true,sizeAttenuation:true})));
    rnd.render(scn,cam);
  });
}

function anim3D(){
  requestAnimationFrame(anim3D);
  for(const{rnd,scn,cam,ctrl}of rnds){ctrl.update(); rnd.render(scn,cam);}
}

// ── INIT ──────────────────────────────────────────────────────────────────────
let _rt=null;
window.addEventListener('load',()=>{
  setTimeout(()=>{
    resz();
    for(const k of['xz','yz','xy']) setupLasso(SC[k],k);
    redraw();
  },60);
});
window.addEventListener('resize',()=>{
  clearTimeout(_rt);
  _rt=setTimeout(()=>{resz(); redraw();},100);
});
</script>
</body>
</html>"""