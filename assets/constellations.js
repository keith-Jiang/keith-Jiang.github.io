(() => {
  const root = document.documentElement;
  const canvas = document.getElementById('constellation-sky');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  if (!ctx || !window.Path2D) return;

  const PI = Math.PI, tau = 2 * PI;
  const { sin, cos, min, max, sqrt, hypot, exp, atan2 } = Math;
  const clamp = x => max(0, min(1, x));
  const mix = (a,b,q) => a + (b-a)*q;
  const range = (n,f) => Array.from({length:n}, (_,i) => f(i));
  const rotate = (x, y, angle) => [x*cos(angle)-y*sin(angle), x*sin(angle)+y*cos(angle)];
  // One repeatable stipple pattern per shape. The outlines and stars share joint coordinates.
  let seed = 82297;
  const rnd = () => ((seed = Math.imul(seed,1664525)+1013904223 >>> 0)/4294967296);
  const field = range(256, () => [rnd(),rnd(),rnd(),rnd(),rnd()]);
  const mist = field.slice(0,52);
  const sampler=document.createElement('canvas').getContext('2d');
  function curve(cmd){
    let [x,y]=cmd[0];
    const out=[[x,y]];
    for(const [a,b,c,d,e,f] of cmd.slice(1)){
      if(c===undefined){x=a;y=b;out.push([x,y]);continue}
      for(let k=1;k<=12;k++){
        const t=k/12,s=1-t;
        out.push([s*s*s*x+3*t*s*s*a+3*t*t*s*c+t*t*t*e,s*s*s*y+3*t*s*s*b+3*t*t*s*d+t*t*t*f]);
      }
      x=e;y=f;
    }
    return out;
  }
  function shape(cmd,spacing=11){
    const edge=curve(cmd),spots=[],path=new Path2D();
    const xs=edge.map(p=>p[0]),ys=edge.map(p=>p[1]);
    const l=min(...xs),r=max(...xs),u=min(...ys),v=max(...ys);
    for(const [x,y] of edge)path.lineTo(x,y);
    path.closePath();
    for(let i=0;i<(r-l)*(v-u)/spacing;i++){
      const x=mix(l,r,rnd()),y=mix(u,v,rnd());
      if(sampler.isPointInPath(path,x,y))spots.push([x,y,rnd(),rnd()]);
    }
    return {edge,spots,u,v};
  }
  // The same control points describe the silhouettes, stippling and articulated star maps.
  const whaleParts=[
    shape([[315,40],[329,69,308,95,275,105],[292,82,289,68,277,51],[288,47,299,43,315,40]],29),
    shape([[55,-4],[24,-34,0,-52,-51,-50],[-43,-24,-16,-6,9,-2],[-17,6,-39,27,-51,50],[-9,43,28,23,54,5],[60,2,61,-1,55,-4]],28),
    shape([[48,-5],[93,-5,138,-25,167,-30],[180,-32,182,-40,182,-49],[193,-47,199,-39,210,-38],[267,-48,334,-57,383,-41],[414,-31,437,-16,438,-2],[437,13,404,39,366,52],[324,67,263,64,225,52],[163,35,102,14,48,5],[43,1,43,-2,48,-5]],29),
    shape([[274,7],[259,47,220,94,143,112],[177,92,187,62,212,34],[228,14,250,8,274,7]],26)
  ];
  const jaw=curve([[321,10],[350,14,414,10,436,-2]]);
  const pleats=range(5,i=>curve([[239+i*12,20+i*7],[320+i*4,42+i*6,393+i*4,27+i*4,431-i*4,5+i*5]]));
  const scHead=shape([[-23,1],[-27,-15,-19,-29,-7,-31],[0,-28],[7,-31],[19,-29,27,-15,23,1],[12,8,-12,8,-23,1]],7);
  const scArm=shape([[76,-46],[108,-51,114,-100,63,-115],[74,-106,85,-90,77,-80],[65,-84,59,-98,57,-104],[44,-84,50,-57,76,-46]],8);
  const scLegs=[
    [[15,-12],[47,-21],[79,-29],[112,-16]],[[18,-3],[54,-6],[86,-6],[116,16]],
    [[18,11],[51,12],[79,20],[91,38]],[[16,25],[36,34],[48,53],[49,70]]
  ];
  const scBands=range(6,i=>{
    const w=[24,24,22,20,17,13][i],h=-4+9*i;
    return shape([[-w,h],[-w*.6,h-5,w*.6,h-5,w,h],[w,h+6,w-3,h+12,w-5,h+12],[w*.45,h+9,-w*.45,h+9,-w+5,h+12],[-w+3,h+10,-w,h+6,-w,h]],6);
  });
  const tailBone=[[0,46],[5,66],[5,87],[-5,108],[-26,127],[-50,136],[-77,135],[-98,123],[-108,104],[-106,83]];
  const barb=shape([[-7,1],[-10,-13,3,-22,19,-15],[26,-12,25,-4,23,1],[22,-9,11,-11,7,-2],[4,6,-4,6,-7,1]],5);

  let now = 0;
  function createSky(g) {
    let C, t, unit, alpha, ink, local;
    const fade = new Map();
    function dot(x,y,r,c,a=1){
      if(a<.012||r<=0)return;
      g.globalAlpha=clamp(a);g.fillStyle=c;g.beginPath();g.arc(x,y,r,0,tau);g.fill();
    }
    function line(points,c,a,w=1){
      if(a<.008)return;
      g.globalAlpha=clamp(a);g.lineWidth=w;g.strokeStyle=c;g.beginPath();
      for(const p of points)g.lineTo(p[0],p[1]);
      g.stroke();
    }
    function halo(x,y,r,c,a){
      if(a<.002)return;
      const h=g.createRadialGradient(x,y,0,x,y,r);
      // Fade to the same hue at zero alpha to avoid a grey fringe in light mode.
      if (!fade.has(c)) {
        g.fillStyle = c;
        const hex = g.fillStyle;
        fade.set(c, /^#[0-9a-f]{6}$/i.test(hex) ? hex+'00' : 'transparent');
      }
      h.addColorStop(0,c);h.addColorStop(1,fade.get(c));
      g.globalAlpha=clamp(a);g.fillStyle=h;g.fillRect(x-r,y-r,2*r,2*r);
    }
    function star(x,y,r,c,a=1){
      g.globalAlpha=clamp(a);g.fillStyle=c;g.beginPath();g.moveTo(x,y-r);
      g.quadraticCurveTo(x+.11*r,y-.14*r,x+r*.88,y);
      g.quadraticCurveTo(x+.11*r,y+.14*r,x,y+r);
      g.quadraticCurveTo(x-.11*r,y+.14*r,x-r*.88,y);
      g.quadraticCurveTo(x-.11*r,y-.14*r,x,y-r);g.fill();
    }
    function pathOf(points){
      g.beginPath();for(const p of points)g.lineTo(p[0],p[1]);g.closePath();
    }
    function paint(part,c,depth=1,warp=null){
      if(alpha<.01)return;
      const edge=warp?part.edge.map(p=>warp(...p)):part.edge;
      pathOf(edge);g.globalAlpha=.76*alpha;g.fillStyle=C.sky;g.fill();
      const grad=g.createLinearGradient(0,part.u,0,part.v);
      grad.addColorStop(0,c);grad.addColorStop(.57,C.aqua);grad.addColorStop(1,C.violet);
      g.globalAlpha=alpha*.176*depth;g.fillStyle=grad;g.fill();
      g.lineWidth=.86*unit;g.strokeStyle=c;g.globalAlpha=.74*alpha;g.stroke();
      for(const [x,y,z,j] of part.spots){
        const [px,py]=warp?warp(x,y):[x,y];
        const tw=.44+.33*j+.18*sin(z*37+t*1.4);
        dot(px,py,(.39+.85*z*z)*sqrt(unit),j<.052?C.amber:z>.57?C.ink:c,alpha*tw);
      }
    }
    function limb(a,b,w,l,c,bend=0){
      const dx=b[0]-a[0],dy=b[1]-a[1],d=hypot(dx,dy);
      g.save();g.translate(...a);g.rotate(atan2(dy,dx));
      g.beginPath();g.moveTo(-w*.36,0);
      g.bezierCurveTo(-w*.2,-w,d*.43,-w+bend,d,-l*.64);
      g.quadraticCurveTo(d+l*.5,0,d,l*.64);
      g.bezierCurveTo(d*.55,l+bend+w*.4,0,w,-w*.36,0);g.closePath();
      g.fillStyle=C.sky;g.globalAlpha=alpha*.92;g.fill();
      g.fillStyle=c;g.globalAlpha=alpha*.19;g.fill();
      g.strokeStyle=c;g.globalAlpha=alpha*.78;g.lineWidth=.79*unit;g.stroke();
      for(let i=0;i<d*w*.108;i++){
        const [u,v,z]=field[(i*7)%field.length];
        const h=mix(w,l,u);
        dot(d*u,(v-.5)*h*1.24+bend*2.1*u*(1-u),(.33+z*.69)*sqrt(unit),z>.62?C.ink:c,alpha*(.24+z*.45));
      }
      g.restore();
    }
    function legs(data,side,c){
      for(let i=0;i<data.length;i++){
        const p=data[i].map(([x,y],k)=>[x,y+k*k*.78*sin(t*2.35+i*1.46+side*.92)]);
        limb(p[0],p[1],5.2,4.6,c,2);limb(p[1],p[2],4.5,3,c,-1.7);limb(p[2],p[3],3.7,.09,c,-2.5);
        dot(...p[1],2*unit,C.blue,.5*alpha);dot(...p[2],1.5*unit,C.ink,.51*alpha);
      }
    }

    // Hover changes brightness only. No node has an independent trajectory.
    function constellation(nodes, paths, heart = -1, accent = -1) {
      for (const path of paths) line(path.map(i => nodes[i]), C.ink, .6*ink, .93*unit);
      nodes.forEach(([x,y,r],i) => {
        const d = local ? hypot(x-local[0],y-local[1])*local[2] : Infinity;
        const near = exp(-d*d/1880);
        const warm = i === heart;
        const radius = r*unit*(1 + .32*near + (warm ? .055*sin(t*2.2) : 0));
        const color = near > .48 ? C.light : warm ? C.heart : i === accent ? C.amber : C.ink;
        if (near > .39) line([[x,y],local], C.amber, near*ink*.82, unit*.9);
        if (r >= 2.55 || near > .12) {
          halo(x,y,radius*(warm ? 6.3 : 4.8),color,ink*((warm ? .29 : .16) + .45*near));
        }
        dot(x,y,radius*1.45,C.sky,ink);
        dot(x,y,radius,color,ink);
        if (r >= 2.55 || near > .31) star(x,y,radius*(warm ? 2.4 : 2.12),color,ink);
        if (warm || near > .55) dot(x,y,radius*.45,warm ? C.light : C.sky,ink);
      });
    }

    function scorpius(pose) {
      const lead = pose.path.at(-1).angle-pose.heading;
      // Propagate the bend from the abdomen to the stinger without stretching the segments.
      const tail = [tailBone[0]];
      let lag = 0;
      for (let i=1; i<tailBone.length; i++) {
        const [x,y] = tailBone[i-1], [u,v] = tailBone[i];
        lag = follow(pose,pose.nose + pose.width*.04*i).angle - pose.heading;
        const angle = .17*sin(t*1.64 - i*.4) + .04*sin(t*.85) + lag;
        const [dx,dy] = rotate(u-x,v-y,angle);
        tail.push([tail[i-1][0]+dx,tail[i-1][1]+dy]);
      }
      const front = (x,y,r) => [...rotate(x,y,lead),r];
      const c = C.violet, nodes = [front(0,-6,4.2)];
      for (const side of [-1,1]) {
        const lift = .18*sin(t*1.8 + side*.87);
        const claw = (x,y,r) => {
          const [dx,dy] = rotate(x-77,y+51,lift);
          return front((dx+77)*side,dy-51,r);
        };
        nodes.push(front(side*45,-33,1.95),claw(79,-64,3),claw(67,-109,1.8));
        g.save();g.scale(side,1);
        legs(scLegs,side,c);
        g.rotate(side*lead);
        limb([12,-19],[45,-33],7,5,c,2);limb([45,-33],[77,-51],5.8,6.5,c,5);
        g.save();g.translate(77,-51);g.rotate(lift);g.translate(-77,51);
        paint(scArm,c,1.1);
        line(curve([[76,-48],[91,-60,99,-83,81,-99]]),C.blue,.46*alpha,.72*unit);
        line(curve([[54,-83],[57,-66,70,-58,78,-57]]),C.blue,.48*alpha,.71*unit);
        g.restore();
        limb([6,-26],[8,-40],4.6,.35,c,1.2);
        g.restore();
      }
      for (let i=1; i<tail.length; i++) limb(tail[i-1],tail[i],12.6-i*.45,9.4-i*.4,c,-2);
      const flick = .32*sin(t*1.64-3.6) + lag;
      g.save();g.translate(...tail[9]);g.rotate(flick);paint(barb,c,1.7);g.restore();
      for (let i=scBands.length-1; i>=0; i--) paint(scBands[i],c,1.22);
      g.save();g.rotate(lead);
      paint(scHead,c,1.25);
      for (const side of [-1,1]) dot(side*7,-21,1.7*unit,C.ink,.97*alpha);
      g.restore();
      const [dx,dy] = rotate(10,-13,flick);
      nodes.push([0,22,1.9], ...[0,2,4,6,8].map(i => [...tail[i],i===4 ? 2.8 : 2]),
        [tail[9][0]+dx,tail[9][1]+dy,3.1]);
      constellation(nodes,[[3,2,1,0,4,5,6],[0,7,8,9,10,11,12,13]],0,13);
    }

    function cetus(pose){
      const w=t*1.4;
      const scale=pose.width/494, c=cos(pose.heading), s=sin(pose.heading);
      const bend=(x,y,fin=false)=>{
        const k=1-clamp((x+50)/492),flex=k*k;
        const lift=fin?sin(w*.74)*max(0,y-21)*.257:0;
        // Place each cross-section on the route, including the fins, dots and stars.
        const along = x-194 + 13*flex*cos(w-4*k) - lift*.36;
        const across = y + flex*(-29+48*sin(w-4*k)) + lift;
        const spine = follow(pose,pose.nose-along*scale);
        const dx=(spine.x-pose.x)/scale, dy=(spine.y-pose.y)/scale;
        const angle = spine.angle-pose.heading;
        return [194+c*dx+s*dy-across*sin(angle), c*dy-s*dx+across*cos(angle)];
      };
      g.save();g.translate(-194,0);
      whaleParts.forEach((p,i)=>paint(p,C.blue,1.07,(x,y)=>bend(x,y,i===0||i===3)));
      for(const a of pleats)line(a.map(p=>bend(...p)),C.ink,.35*alpha,.7*unit);
      line(jaw.map(p=>bend(...p)),C.ink,.91*alpha,1.04*unit);
      const eye=bend(308,2);dot(...eye,4.6*unit,C.sky,alpha);dot(...eye,2.68*unit,C.ink,alpha);
      dot(eye[0]+unit*.8,eye[1]-.73*unit,.75*unit,C.sky,alpha);
      const [bx,by]=bend(6,0);
      for(const [u,v,k,z] of mist){
        const f=(u+t*.185)%1;
        dot(bx-f*136,by+(v-.5)*(35+76*f)+14*sin(k+w*.6+f*6),(.45+z*1.1)*unit,k>.91?C.amber:C.aqua,(1-f)*.72*ink);
      }
      g.restore();
      const nodes = [[420,-5,2],[366,-36,3],[289,-26,2],[212,-33,2.8],[155,11,1.95],[96,-7,2.8],[25,0,1.92],
        [-37,-43,2.6],[-37,42,1.95],[364,27,1.9],[278,29,1.91],[246,16,2.67],[208,62,1.9],[152,105,2.1]]
        .map(([x,y,r],i) => {
          const [a,b] = bend(x,y,i>=12);
          return [a-194,b,r];
        });
      constellation(nodes,[[0,1,2,3,4,5,6,7],[6,8],[0,9,10,2],[10,11,3],[4,11,12,13]]);
    }


    const figures = [
      { draw:scorpius, size:259, aspect:1.06 },
      { draw:cetus, size:494, aspect:.47 }
    ];
    function draw(i, pose, pointer, colors, level, detail) {
      const visibility = figureVisibility(pose);
      if (!visibility) return 0;
      const {x,y,width,angle} = pose;
      const figure = figures[i], scale = width/figure.size;
      const [px,py] = pointer ? rotate(pointer.x-x,pointer.y-y,-angle) : [Infinity,Infinity];
      local = pointer ? [px/scale,py/scale,scale] : null;
      const d = hypot(px/width,py/(width*figure.aspect));
      const hover = clamp((.81-d)*3.1);
      C = colors;
      t = pose.time;
      alpha = visibility*mix(level*detail,1,hover);
      ink = visibility*mix(level*(.49+detail*.37),1,hover);
      unit = max(.37,min(1.04,sqrt(width/figure.size)))/scale;
      g.save();
      g.translate(x,y);
      g.rotate(angle);
      g.scale(scale,scale);
      figure.draw(pose);
      g.restore();
      return hover;
    }
    return {draw, dot, star, line, halo};
  }

  const sky = createSky(ctx);
  const reduced = matchMedia('(prefers-reduced-motion: reduce)');
  const staticPage = matchMedia('print, (forced-colors: active)');
  const landscape = document.querySelector('.mountain-stage');
  const photo = document.querySelector('.portrait-frame > img');
  const themes = {
    light: {sky:'#ffffff', ink:'#163961', blue:'#255d98', violet:'#67549b', aqua:'#147c8e',
      amber:'#bb7109', light:'#f2ab1a', heart:'#db5127'},
    dark: {sky:'#101010', ink:'#e8f5ff', blue:'#88bafa', violet:'#b69bff', aqua:'#68dce6',
      amber:'#ffc057', light:'#fff1a7', heart:'#ff8258'}
  };
  let w, h, column, colors, mountainTop = Infinity, mountainFade = 1;
  let frame = 0, last = 0, paused = true, pointer = null;
  const trail = [], bursts = [];
  const trailLife = 330, burstLife = 1150;
  const controls = 'a,button,summary,[role="button"],input,textarea,select,label,dialog,[contenteditable="true"]';
  const textOrControl = controls+',p,blockquote,.publication-authors';

  function resize() {
    w = canvas.clientWidth;
    h = canvas.clientHeight;
    if (!w || !h) return;
    column = document.querySelector('main')?.getBoundingClientRect();
    const ratio = min(2, devicePixelRatio || 1, 3200/max(w,h));
    canvas.width = Math.round(w*ratio);
    canvas.height = Math.round(h*ratio);
    ctx.setTransform(ratio,0,0,ratio,0,0);
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    pointer = null;
    trail.length = bursts.length = 0;
    measurePage();
  }

  // Keep a clear gap around each line, even when a fin or claw swings inward
  // on a narrow screen. Upscaling the mask softens its outer edges.
  const mask = document.createElement('canvas');
  const shade = mask.getContext('2d');
  const lines = [];
  let pageHeight, avatar, layoutFrame = 0;
  function measurePage() {
    if (layoutFrame || !w || !h) return;
    layoutFrame = requestAnimationFrame(() => {
      layoutFrame = 0;
      pageHeight = max(h,document.documentElement.scrollHeight);
      mask.width = Math.ceil(w/8);
      mask.height = min(4096,Math.ceil(pageHeight/8));
      shade.setTransform(mask.width/w,0,0,mask.height/pageHeight,0,0);
      const scroll = scrollY;
      lines.length = 0;
      const protect = rect => {
        if (!rect.width || !rect.height) return;
        const top = rect.top+scroll;
        lines.push({left:rect.left,right:rect.right,top,bottom:top+rect.height});
        shade.fillRect(rect.left-18,top-12,rect.width+36,rect.height+24);
      };
      if (photo) {
        const box = photo.getBoundingClientRect();
        avatar = {x:box.left+box.width/2,y:box.top+scroll+box.height/2,r:box.width/2};
      }
      if (landscape) {
        const box = landscape.getBoundingClientRect();
        mountainTop = box.top + scroll;
        mountainFade = max(1,box.height*.42);
      }
      const walker = document.createTreeWalker(document.body,NodeFilter.SHOW_TEXT);
      const range = document.createRange();
      for (let node = walker.nextNode(); node; node = walker.nextNode()) {
        if (!node.data.trim() || node.parentElement.closest('script,style,svg,dialog,.glass-header,.katex,.site-preview')) continue;
        range.selectNodeContents(node);
        for (const rect of range.getClientRects()) protect(rect);
      }
      for (const item of document.querySelectorAll('.katex,.portrait-frame,.portrait-dock,.vision-planet')) {
        protect(item.getBoundingClientRect());
      }
      requestPaint();
    });
  }

  // Fade the whole figure near the photograph or a dense paragraph. Reuse
  // the cached bounds so animation never forces a page layout.
  function figureVisibility(p) {
    const y = p.y+scrollY, radius = p.width*(p.right ? .21 : .42);
    const fade = clamp((mountainTop-y)/(.55*p.width));
    if (!fade) return 0;
    let gap = radius;
    for (const line of lines) {
      if (line.top-y >= gap || y-line.bottom >= gap) continue;
      gap = min(gap,max(line.left-p.x,p.x-line.right,line.top-y,y-line.bottom));
      if (gap <= 0) return 0;
    }
    return fade*gap/radius;
  }

  // The small stars and pointer effects stay visible over a dark landscape.
  const dusk = range(33,step => {
    const palette = {};
    for (const name in themes.light) {
      const channel = (theme,k) => parseInt(theme[name].slice(k,k+2),16);
      palette[name] = '#' + [1,3,5].map(k =>
        Math.round(mix(channel(themes.light,k),channel(themes.dark,k),step/32)).toString(16).padStart(2,'0')
      ).join('');
    }
    return palette;
  });
  function paletteAt(y) {
    if (colors === themes.dark || !landscape) return colors;
    return dusk[Math.round(32*clamp((y+scrollY-mountainTop)/mountainFade))];
  }

  // Keep one traveller along each margin, as in the original two-whale layout.
  const random = (lo,hi) => mix(lo,hi,Math.random());
  const travellers = canvas.dataset.sky === 'stars-only' ? [] : [
    {right:false, u:.11, v:random(.61,.76), heading:-PI/2, pace:.86, size:.96, front:31/259, margin:.59},
    {right:true, u:.89, v:random(.32,.49), heading:PI/2, pace:1.1, size:1.37, front:244/494, margin:.28}
  ];
  for (const p of travellers) {
    // Offset both phase and tempo, including the claws, fins and tail.
    p.time = random(0,30);
    p.tempo = p.right ? random(.76,.91) : random(.96,1.14);
    p.bend = random(.34,.76);
    p.sweep = p.curvature = p.speed = 0;
  }

  // Sample by distance travelled, so changes in speed or frame rate don't
  // stretch the body. Angles stay continuous through the -PI/PI boundary.
  function follow(p, behind) {
    const path = p.path;
    let lo = 0, hi = path.length-1;
    const s = path[hi].s - behind;
    while (hi-lo > 1) {
      const mid = (lo+hi) >> 1;
      if (path[mid].s < s) lo = mid;
      else hi = mid;
    }
    const a = path[lo], b = path[hi], t = clamp((s-a.s)/(b.s-a.s));
    return {x:mix(a.x,b.x,t), y:mix(a.y,b.y,t), angle:mix(a.angle,b.angle,t)};
  }

  // Reserve room to turn in at least one direction. A full turn of radius R
  // keeps the same circle centre, even when approaching a corner head-on.
  function turnRoom(p, head, side, forward=false) {
    const ux = cos(head.angle), uy = sin(head.angle), inset = p.radius+p.pad;
    const cx = head.x-side*p.radius*uy, cy = head.y+side*p.radius*ux;
    const gap = min(cx-p.minX,p.maxX-cx,cy,h-cy)-inset;
    if (!forward || gap < -1e-6) return gap;
    // How far can the head continue straight and still fit the turn?
    const untilEdge = (v,d,span) => (d>0 ? span-inset-v : v-inset)/max(.001,Math.abs(d));
    return min(untilEdge(cx-p.minX,ux,p.maxX-p.minX),untilEdge(cy,uy,h));
  }

  function fitPath(p, length) {
    const pad = p.pad = length*p.margin+min(2,length*.05);
    // Reserve the body width and a gap outside the actual text column.
    // In a tight gutter, shift the turn toward the screen edge first.
    const gutter = column ? (p.right ? w-column.right : column.left) : 0;
    const sweep = (p.right ? .74 : .54)*length;
    const room = min(gutter-pad-24,.82*gutter);
    const inner = min(w/2-pad,max(room,sweep+(p.right ? .07 : .24)*length));
    const outer = min((p.right ? .25 : .45)*length,inner-sweep);
    p.minX = (p.right ? w-inner : outer)-pad;
    p.maxX = (p.right ? w-outer : inner)+pad;
    p.escape = null;
    p.radius = min(.8*length,(h*.49-pad)/2,.43*(inner-outer));
    if (!p.path) {
      // Start with a straight history so the whole figure is visible immediately.
      const angle = p.heading;
      p.path = [-1.15*length,0].map(s => ({
        x:p.u*w+(p.nose+s)*cos(angle), y:p.v*h+(p.nose+s)*sin(angle), angle,s
      }));
    } else {
      // Resize uniformly about the body, preserving both the bend and the heading.
      const scale = length/p.length;
      for (const q of p.path) {
        q.x = p.u*w + scale*(q.x-p.x);
        q.y = p.v*h + scale*(q.y-p.y);
        q.s *= scale;
      }
    }
    p.length = length;
    shiftPath(p,0,0);
    chooseTurn(p,sin(p.path.at(-1).angle) > 0 ? 1 : -1);
    p.nextPace = 0;
  }

  function turnSide(p, head) {
    return turnRoom(p,head,1) > turnRoom(p,head,-1) ? 1 : -1;
  }

  // A pressure wave can move the entire track, but leave room for a forward turn.
  function shiftPath(p, pushX, pushY) {
    const span = p.maxX-p.minX, r = p.radius, pad = p.pad;
    const head = p.path.at(-1);
    const side = turnSide(p,head);
    const inset = pad+r;
    const shift = (v,span,push) => max(inset,min(span-inset,v+push))-v;
    const dx = shift(head.x-p.minX-side*r*sin(head.angle),span,pushX);
    const dy = shift(head.y+side*r*cos(head.angle),h,pushY);
    for (const q of p.path) { q.x += dx; q.y += dy; }
  }

  // Each pass turns at its own depth, leaving enough room for a forward arc.
  function chooseTurn(p, direction) {
    const inset = p.pad+p.radius;
    const depth = random(0,p.right ? .44 : .24);
    const edge = inset + depth*(h-2*inset);
    p.direction = direction;
    p.turnY = direction > 0 ? h-edge : edge;
  }

  // Lateral drift and pace can change partway through a pass.
  function changePace(p) {
    const inset = p.pad+.23*p.radius;
    p.toX = random(p.minX+inset,p.maxX-inset);
    p.nextPace = p.time + (p.right ? random(7,13) : random(3,7));
    p.cruise = p.right ? random(.88,1.14) : random(.57,1.15);
  }

  // A tap on the whale's tail should count even when its spine is curved.
  function avoidClick(x, y) {
    let nearest, gap = min(76,max(40,w*.065));
    for (const p of travellers) {
      if (!p.path) continue;
      let d = hypot(x-p.x,y-p.y)-p.width*.55;
      if (p.right) {
        d = Infinity;
        for (let i=0;i<=6;i++) {
          const q = follow(p,p.width*i/6);
          d = min(d,hypot(x-q.x,y-q.y)-p.width*.21);
        }
      }
      if (d < gap) { nearest = p; gap = d; }
    }
    if (!nearest) return;
    const dx = nearest.x-x, dy = nearest.y-y;
    const dist = max(nearest.width*.08,hypot(dx,dy));
    const front = clamp(-(dx*cos(nearest.heading)+dy*sin(nearest.heading))/dist);
    const head = nearest.path.at(-1);
    const side = turnSide(nearest,head);
    // Give a click directly ahead a lateral component, so the animal banks past it.
    const bias = .54*front**3*side;
    nearest.escape = {x,y,start:now,front,side,
      ux:dx/dist-bias*sin(nearest.heading), uy:dy/dist+bias*cos(nearest.heading)};
  }

  function steer(p, dt) {
    const path = p.path, head = path.at(-1);
    const {x,y,angle} = head;
    // Pick the next depth when the head actually changes direction, including after a dodge.
    if (sin(angle)*p.direction < -.05) chooseTurn(p,-p.direction);
    if (p.time >= p.nextPace) changePace(p);
    const speed = .76*min(p.radius*.69,min(53,hypot(w,h)*.026)*p.pace*p.cruise);
    const pulse = p.right ? .08*sin(p.time*.43) : .2*sin(p.time*.86);
    p.speed = mix(p.speed || speed,speed*(1+pulse),1-exp(-dt*(p.right ? .65 : 1.2)));
    const drift = .34*sin(p.time*p.bend) + .13*sin(p.time*1.08);
    const aim = atan2(p.turnY-y+p.direction*p.radius,p.toX-x)+drift;
    let dx = cos(aim), dy = sin(aim);

    // Look ahead from the head and start banking while there's room for the body.
    const look = max(p.speed*2.2,p.radius*1.25);
    const pushY = pos => clamp((p.pad + look - pos)/look);
    dy += .7*(pushY(y)-pushY(h-y));
    // Ignore obstacles once the head has passed them.
    if (avatar) {
      const rx = x-avatar.x, ry = y+scrollY-avatar.y;
      const dist = max(1,hypot(rx,ry));
      const gap = max(Math.abs(rx),Math.abs(ry))-avatar.r;
      const ahead = clamp(-1.5*(rx*cos(angle)+ry*sin(angle))/dist);
      const near = clamp((p.width*.31+look-gap)/look) * ahead;
      dx += 1.6*near*rx/dist;
      dy += near*(1.6*ry/dist+.45);
    }

    // Integrate a forward arc. Rotation is limited by actual distance, so
    // slowing down can never turn a moving figure into a stationary pivot.
    const delta = atan2(dy,dx)-angle;
    const desired = max(-.75,min(.75,atan2(sin(delta),cos(delta))*.9));
    // After a broad turn, ease back toward a straight course instead of
    // circling a waypoint that's inside the turning radius.
    const release = clamp((Math.abs(p.sweep)-PI*.58)/(.38*PI));
    let course = mix(desired,-Math.sign(p.sweep)*.25,release);
    if ((p.turnY-y)*p.direction <= 0) course = turnSide(p,head);
    let speedNow = p.speed;
    if (p.escape) {
      // A short burst of speed, then a smooth return to the usual course.
      const {start,front,side} = p.escape;
      const age = now-start;
      const strength = clamp((3.3-age)/1.95);
      const away = atan2(y-p.escape.y,x-p.escape.x)-angle;
      const dodge = atan2(sin(away),cos(away));
      const veer = front*clamp((2.4-age)/.9);
      course = mix(course,mix(max(-1,min(1,dodge*1.8)),side,veer),strength);
      const recoil = front*clamp((1.38-age)/.58);
      speedNow *= 1-.72*recoil;
      speedNow += min(1.5*p.speed,.50*p.radius)*strength*(1-exp(-age*14))*(1-recoil)**3;
      if (!strength) p.escape = null;
    }
    const step = speedNow*dt;
    const left = turnRoom(p,head,-1,true), right = turnRoom(p,head,1,true);
    const risk = clamp(1-max(left,right)/(.48*p.radius));
    const bank = mix(course,right > left ? 1 : -1,risk);
    p.curvature = mix(p.curvature,bank,1-exp(-step/(.11*p.radius)));
    const advance = curvature => {
      const turn = curvature*step/p.radius;
      const chord = turn ? 2*step*sin(turn/2)/turn : step;
      return {x:x+chord*cos(angle+turn/2), y:y+chord*sin(angle+turn/2),
        angle:angle+turn, s:head.s+step};
    };
    let next = advance(p.curvature);
    // If the next step would leave no exit, follow the last safe arc.
    if (max(turnRoom(p,next,1),turnRoom(p,next,-1)) < -1e-6) {
      p.curvature = turnSide(p,head);
      next = advance(p.curvature);
    }

    p.sweep = p.sweep*exp(-step/(p.radius*9)) + next.angle-angle;

    // Keep about one body length, with at most 64 samples per length.
    if (head.s-path.at(-2).s < p.length/64) path.pop();
    path.push(next);
    if (p.escape) {
      const {start,front,ux,uy} = p.escape;
      const t = clamp((now-start)/.76);
      // A side tap still needs a small nudge when the lane is too tight to bank.
      const push = p.width*max(.32,.58*front)*sin(PI*t)*dt;
      if (t<1) shiftPath(p,ux*push,uy*push);
    }
    while (path[1].s < next.s-1.1*p.length) path.shift();
  }

  let lastW, lastH;
  function move(dt) {
    if (!travellers.length) return;
    const base = min(255,w*.235,h*.26);
    for (const p of travellers) {
      p.time += dt*p.tempo;
      p.width = base*p.size*(.96+.04*sin(p.time*.53));
      p.nose = p.width*p.front;
    }
    if (!lastW && avatar) {
      travellers[0].u = min(travellers[0].u,max(0,avatar.x-avatar.r)*.5/w);
    }
    if (lastW !== w || lastH !== h) {
      for (const p of travellers) fitPath(p,base*p.size);
      lastW = w; lastH = h;
    }
    if (dt) for (const p of travellers) steer(p,dt);
    for (const [i,p] of travellers.entries()) {
      const body = follow(p,p.nose);
      p.x = body.x; p.y = body.y; p.heading = body.angle;
      p.u = p.x/w; p.v = p.y/h;
      p.angle = p.heading + (i===0 ? PI/2 : 0);
    }
  }

  function drawComet(stamp) {
    while (trail.length && stamp-trail[0].time > trailLife) trail.shift();
    // Fade in both time and distance so fast sweeps still end in a fine point.
    let distance = 0;
    for (let i=trail.length-1; i>0 && distance<155; i--) {
      const a = trail[i], b = trail[i-1];
      if (!a.join) break;
      const len = hypot(b.x-a.x,b.y-a.y);
      const pieces = max(1,Math.ceil(len/7));
      for (let j=0; j<pieces && distance<155; j++) {
        const t = j/pieces, end = (j+1)/pieces;
        const life = clamp(1-(stamp-mix(a.time,b.time,t))/trailLife);
        const f = life*(1-distance/155);
        const segment = [[mix(a.x,b.x,t),mix(a.y,b.y,t)],[mix(a.x,b.x,end),mix(a.y,b.y,end)]];
        const c = paletteAt(segment[0][1]);
        sky.line(segment,c.amber,.14*f,9*f);
        sky.line(segment,c.light,.94*f,3.9*f);
        distance += len/pieces;
      }
    }
  }

  function drawBursts(stamp) {
    while (bursts.length && stamp-bursts[0].time > burstLife) bursts.shift();
    for (const {x,y,time} of bursts) {
      const t = clamp((stamp-time)/burstLife), fade = 1-t, c = paletteAt(y);
      sky.halo(x,y,24+26*t,c.light,.4*fade**3);
      sky.star(x,y,13*fade,c.light,fade**3);
      for (const r of [68,104]) {
        const radius = 1+r*t**.72;
        ctx.beginPath();
        ctx.ellipse(x,y,radius,radius*.74,-.28,0,tau);
        ctx.lineWidth = 1;
        ctx.strokeStyle = r===68 ? c.aqua : c.amber;
        ctx.globalAlpha = .58*fade**2;
        ctx.stroke();
      }
      for (let i=0; i<28; i++) {
        const angle = i*2.4+time*.001, d = (23+field[i][1]*78)*sqrt(t);
        const size = 1.1+(2.4+field[i][2]*2.2)*fade;
        sky.star(x+cos(angle)*d,y+sin(angle)*d*.76,size,i%2 ? c.light : c.blue,fade**1.4);
      }
    }
  }

  function drawTravellers() {
    const edge = mountainTop-scrollY;
    if (edge <= 0) return;
    // Clip just the figures behind the photo. Their paths continue offscreen.
    ctx.save();
    if (edge < h) {
      ctx.beginPath();
      ctx.rect(0,0,w,edge);
      ctx.clip();
    }
    const hover = pointer && pointer.y < edge ? pointer : null;
    travellers.forEach((p,i) => sky.draw(i,p,hover,colors,.87,i===0 ? .55 : .46));
    ctx.restore();
  }

  function draw(stamp,dt) {
    if (!w || !h) return;
    ctx.clearRect(0,0,w,h);
    move(dt);
    ctx.save();
    for (const [u,v,r,k] of field) {
      const x = u*w + 5*cos(now*.28+k*8);
      const y = v*h + 5*sin(now*.41+k*12);
      const opacity = (.1+.24*r)*(.83+.17*sin(now*.96+k*27));
      const mark = k > .95 ? sky.star : sky.dot;
      mark(x,y,k > .95 ? 1.8+r*1.6 : .3+r*.8,paletteAt(y).blue,opacity);
    }
    drawTravellers();
    if (pageHeight) {
      ctx.globalCompositeOperation = 'destination-out';
      ctx.globalAlpha = 1;
      ctx.drawImage(mask,0,-scrollY,w,pageHeight);
    }
    ctx.restore();

    drawComet(stamp);
    drawBursts(stamp);
  }

  function requestPaint() {
    if (!paused && !frame) frame = requestAnimationFrame(paint);
  }
  let lastScroll = 0;
  function paint(stamp) {
    frame = 0;
    if (!reduced.matches && last && stamp-last < 32 && lastScroll === scrollY) return requestPaint();
    lastScroll = scrollY;
    const dt = reduced.matches || !last ? 0 : min(.08,(stamp-last)*.001);
    now += dt;
    last = stamp;
    draw(stamp,dt);
    if (!reduced.matches) requestPaint();
  }
  function leave() {
    pointer = null;
    requestPaint();
  }
  function sync() {
    cancelAnimationFrame(frame);
    frame = last = 0;
    paused = document.hidden || staticPage.matches || !!document.querySelector('dialog[open]');
    if (document.querySelector('#pdfModal[open]')) ctx.clearRect(0,0,w,h);
    trail.length = bursts.length = 0;
    for (const p of travellers) p.escape = null;
    colors = themes[root.dataset.theme === 'dark' ? 'dark' : 'light'];
    leave();
  }

  // Listen passively so the canvas never takes focus or intercepts page controls.
  document.addEventListener('pointermove', e => {
    if (paused || e.pointerType !== 'mouse') return;
    const drawTrail = !reduced.matches && !e.buttons && !e.target.closest(textOrControl);
    pointer = {x:e.clientX,y:e.clientY,time:performance.now(),join:pointer?.drawTrail,drawTrail};
    if (drawTrail) {
      trail.push(pointer);
      if (trail.length > 96) trail.shift();
    }
    requestPaint();
  }, {passive:true});
  document.addEventListener('click', e => {
    if (paused || reduced.matches || e.button!==0 || !e.detail || e.target.closest(controls)) return;
    if (window.getSelection()?.isCollapsed === false) return;
    const x = e.clientX, y = e.clientY;
    if (bursts.length >= 4) bursts.shift();
    bursts.push({x,y,time:performance.now()});
    if (y+scrollY < mountainTop) avoidClick(x,y);
    requestPaint();
  }, {passive:true});
  root.addEventListener('pointerleave',leave);
  document.addEventListener('pointercancel',leave);
  window.addEventListener('blur',leave);
  window.addEventListener('scroll',leave,{passive:true});
  window.addEventListener('resize',resize);
  document.addEventListener('visibilitychange',sync);
  reduced.addEventListener('change',sync);
  staticPage.addEventListener('change',sync);
  const observer = new MutationObserver(sync);
  observer.observe(root,{attributes:true,attributeFilter:['data-theme']});
  for (const dialog of document.querySelectorAll('dialog')) {
    observer.observe(dialog,{attributes:true,attributeFilter:['open']});
  }
  new ResizeObserver(measurePage).observe(document.body);
  new MutationObserver(measurePage).observe(root,{attributes:true,attributeFilter:['lang']});
  document.querySelector('.biography p:last-child')?.addEventListener('animationend',measurePage,{once:true});
  document.fonts.ready.then(measurePage);
  resize();
  sync();
})();
