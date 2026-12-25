(() => {
  const root = document.documentElement;
  const toggle = document.querySelector('.theme-toggle');
  if (!toggle) return;
  const links = [...document.querySelectorAll('.glass-nav a')];
  const indicator = document.querySelector('.glass-nav-indicator');
  const progress = document.querySelector('.reading-progress');
  const backToTop = document.getElementById('backToTop');
  const page = links.find(link => link.getAttribute('aria-current') === 'page');
  const reduced = matchMedia('(prefers-reduced-motion: reduce)');
  for (const surface of document.querySelectorAll('.glass-nav,.theme-toggle,.tag-filter,#backToTop')) {
    surface.addEventListener('pointermove', event => {
      if (event.pointerType !== 'mouse' || reduced.matches) return;
      const rect = surface.getBoundingClientRect();
      surface.style.setProperty('--shine-x', (event.clientX - rect.left) + 'px');
      surface.style.setProperty('--shine-y', (event.clientY - rect.top) + 'px');
    });
  }
  const rimRows = '#publications tr[data-tags],#archive-posts > li';
  document.querySelector('#academic-content')?.addEventListener('pointermove', event => {
    if (reduced.matches || event.pointerType !== 'mouse') return;
    const row = event.target.closest(`${rimRows},.news-entry,.experience-item,#project-list li,.service-row`);
    if (!row) return;
    const rect = row.getBoundingClientRect();
    const rim = row.matches(rimRows);
    row.style.setProperty('--light', (event.clientX - rect.left + (rim ? 14 : 0)) + 'px');
    if (rim) row.style.setProperty('--light-y', (event.clientY - rect.top - 3) + 'px');
  });
  const key = document.querySelector('.paper-key');
  if (key && !reduced.matches && 'IntersectionObserver' in window) {
    const observer = new IntersectionObserver(entries => {
      if (!entries[0].isIntersecting) return;
      observer.disconnect();
      key.classList.add('show-symbols');
      setTimeout(() => key.classList.remove('show-symbols'), 950);
    }, { threshold: .75 });
    observer.observe(key);
  }
  function themeLabel() {
    const dark = root.dataset.theme === 'dark';
    toggle.setAttribute('aria-label', dark ? 'Switch to light theme' : 'Switch to dark theme');
    toggle.setAttribute('aria-pressed', String(dark));
  }
  themeLabel();
  // A restored page or a second tab can have a more recent theme.
  function syncTheme() {
    try { root.dataset.theme = localStorage.getItem('runze-theme') || 'light'; } catch (_) {}
    themeLabel();
  }
  addEventListener('pageshow', event => { if (event.persisted) syncTheme(); });
  addEventListener('storage', event => { if (event.key === 'runze-theme') syncTheme(); });
  toggle.addEventListener('click', () => {
    root.dataset.theme = root.dataset.theme === 'dark' ? 'light' : 'dark';
    try { localStorage.setItem('runze-theme',root.dataset.theme); } catch (_) {}
    themeLabel();
  });
  function select(link) {
    if (!page) links.forEach(item => item === link ? item.setAttribute('aria-current','location') : item.removeAttribute('aria-current'));
    indicator.style.width = link.offsetWidth + 'px';
    indicator.style.transform = `translateX(${link.offsetLeft}px)`;
  }
  let queued = false;
  function update() {
    queued = false;
    let active = page || links[0];
    if (!page) links.forEach(link => {
      const target = document.getElementById(link.hash.slice(1));
      if (target && target.getBoundingClientRect().top <= 180) active = link;
    });
    select(active);
    backToTop.classList.toggle('visible', scrollY > 300);
    const max = document.documentElement.scrollHeight - innerHeight;
    progress.style.transform = `scaleX(${max > 0 ? Math.min(1,scrollY / max) : 0})`;
  }
  function schedule() { if (!queued) { queued = true; requestAnimationFrame(update); } }
  addEventListener('scroll',schedule,{passive:true});
  addEventListener('resize',schedule);
  backToTop.addEventListener('click', () => scrollTo({top:0, behavior: reduced.matches ? 'instant' : 'smooth'}));
  if (!page) links.forEach(link => link.addEventListener('click', () => select(link)));
  new ResizeObserver(schedule).observe(document.body);
  document.fonts.ready.then(update);
  update();
})();

(() => {
  const dialog = document.querySelector('#figure-view');
  if (!dialog) return;
  const motion = matchMedia('(prefers-reduced-motion: reduce)');
  function reveal(node) {
    if (!motion.matches) node.animate([{opacity:.25,transform:'translateY(5px)'},{opacity:1,transform:'none'}],{duration:230,easing:'ease-out'});
  }

  // Each section owns its selection and expansion state.
  function setupList(id, itemSelector, limit = Infinity, noun = '') {
    const section = document.getElementById(id);
    if (!section) return;
    const items = [...section.querySelectorAll(itemSelector)];
    const tags = [...section.querySelectorAll('.tag-filter button')];
    const toggle = section.querySelector('.list-toggle');
    let matching = items;
    let expanded = false;

    function render(animate = false) {
      const visible = new Set(expanded ? matching : matching.slice(0,limit));
      for (const item of items) {
        const wasHidden = item.hidden;
        item.hidden = !visible.has(item);
        if (!item.hidden && (animate || wasHidden)) reveal(item);
      }
      if (toggle) {
        const remaining = matching.length - limit;
        toggle.hidden = remaining <= 0;
        toggle.setAttribute('aria-expanded', String(expanded));
        if (!toggle.hidden) {
          toggle.textContent = expanded
            ? 'Show fewer ' + noun + 's'
            : 'Show ' + remaining + ' more ' + noun + (remaining === 1 ? '' : 's');
        }
      }
      if (id === 'research-heading') document.dispatchEvent(new Event('papers-changed'));
    }

    for (const button of tags) {
      const tag = button.dataset.tag;
      const group = tag === 'all' ? items : items.filter(row => row.dataset.tags.split(',').includes(tag));
      const count = document.createElement('span');
      count.className = 'tag-count';
      count.textContent = group.length;
      button.append(count);
      button.setAttribute('aria-pressed',String(tag === 'all'));
      button.addEventListener('click', () => {
        for (const other of tags) {
          other.classList.toggle('active',other === button);
          other.setAttribute('aria-pressed',String(other === button));
        }
        matching = group;
        expanded = false;
        render(true);
      });
    }
    toggle?.addEventListener('click', () => {
      expanded = !expanded;
      render();
      if (!expanded) toggle.scrollIntoView({block:'nearest'});
    });
    render();
  }

  setupList('research-heading', '#publications tr[data-tags]', 3, 'publication');
  setupList('experience', '.experience-item', 2, 'experience');
  setupList('projects', '#project-list > li', 5, 'project');
  setupList('blogs', '#blog-list > .service-row', 3, 'blog post');
  const image = dialog.querySelector('img');
  document.querySelectorAll('.zoom-figure').forEach(button => {
    button.onclick = () => {
      image.src = button.querySelector('img').src;
      image.alt = button.closest('tr').querySelector('papertitle').textContent;
      dialog.showModal();
      reveal(dialog);
    };
  });
  dialog.querySelector('button').onclick = () => dialog.close();
  dialog.onclick = event => { if (event.target === dialog) dialog.close(); };
})();

// Tilt the globe's equator independently of the star's orbit.
(() => {
  const home = document.querySelector('.glass-monogram');
  // Both canvases use the same clock, surface geometry and orbital phase.
  const planets = Array.from(document.querySelectorAll('.glass-monogram canvas, .vision-planet'),
    canvas => ({canvas, ctx:canvas.getContext('2d'), visible:true}));
  const reduced = matchMedia('(prefers-reduced-motion: reduce)');
  const tau = 2 * Math.PI;
  const size = 54, radius = 14.3;
  const orbitX = 23, orbitY = 8;
  const orbitTilt = -.48, globeTilt = -Math.PI / 3;
  const sin = orbitY / orbitX, cos = Math.sqrt(1 - sin*sin);
  const lapSeconds = 10, spinSeconds = 30;
  const star = new Path2D('M0 -4.6 Q1 -1.1 4.3 0 Q1 1.1 0 4.6 Q-1 1.1 -4.3 0 Q-1 -1.1 0 -4.6Z');
  let time = 0, speed = 1, target = 1, frame = 0, last = 0;

  // Fix an asymmetric pattern to the surface so the spin reads at icon size.
  const dots = [];
  for (let row = -11; row <= 11; row++) {
    const lat = row * Math.PI / 24, r = Math.cos(lat);
    const count = Math.round(48 * r);
    for (let i = 0; i < count; i++) {
      const lon = tau * (i + (row % 2) * .5) / count;
      const clouds = Math.sin(8*lat + 1.6*Math.sin(2*lon)) + .8*Math.cos(4*lon - 3*lat);
      const weight = .74 + .26*Math.tanh(2.2*clouds);
      dots.push({x:r*Math.cos(lon), y:Math.sin(lat), z:r*Math.sin(lon), weight});
    }
  }

  function drawGlobe({ctx, ink, paper}) {
    ctx.beginPath();
    ctx.arc(0,0,radius,0,tau);
    ctx.fillStyle = paper;
    ctx.fill();
    ctx.fillStyle = ink;
    ctx.globalAlpha = .46;
    ctx.lineWidth = .75;
    ctx.strokeStyle = ink;
    ctx.stroke();
    const spin = time * tau / spinSeconds;
    const c = Math.cos(spin), s = Math.sin(spin);
    for (const p of dots) {
      const x = p.x*c - p.z*s, depth = p.x*s + p.z*c;
      const y = p.y*cos + depth*sin, z = depth*cos - p.y*sin;
      if (z <= 0) continue;
      const light = Math.max(0, -.38*x - .8*y + .46*z);
      ctx.globalAlpha = (1 - .40*light) * p.weight;
      ctx.beginPath();
      ctx.arc(radius*x,radius*y,(.96 - .28*light)*p.weight,0,tau);
      ctx.fill();
    }
    // Project the front half of each meridian onto the same tilted sphere.
    ctx.globalAlpha = .56;
    ctx.lineWidth = .72;
    ctx.beginPath();
    for (let i = 0; i < 6; i++) {
      const angle = spin + tau*i/6;
      const u = Math.cos(angle), v = Math.sin(angle);
      const horizon = Math.atan2(v*cos, sin);
      for (let step = 0; step <= 24; step++) {
        const lat = horizon - Math.PI*step/24;
        const r = radius*Math.cos(lat);
        const x = u*r, y = radius*Math.sin(lat)*cos + v*r*sin;
        if (step === 0) ctx.moveTo(x,y);
        else ctx.lineTo(x,y);
      }
    }
    ctx.stroke();
    ctx.globalAlpha = 1;
  }

  function ring(ctx, start, width, color, scale = 1) {
    ctx.beginPath();
    ctx.ellipse(0,0,orbitX*scale,orbitY*scale,0,start,start+Math.PI);
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.stroke();
  }

  function satellite({ctx, paper, yellow, gold}, angle) {
    const x = orbitX*Math.cos(angle), y = orbitY*Math.sin(angle);
    const arc = .64;
    const fade = ctx.createLinearGradient(x,y,orbitX*Math.cos(angle-arc),orbitY*Math.sin(angle-arc));
    fade.addColorStop(0, yellow);
    fade.addColorStop(.4, yellow);
    fade.addColorStop(1, yellow + '60');
    ctx.beginPath();
    for (const side of [1,-1]) {
      for (let i = 0; i <= 16; i++) {
        const t = side === 1 ? i/16 : 1-i/16;
        const a = angle - arc*t;
        const dx = -orbitX*Math.sin(a), dy = orbitY*Math.cos(a);
        const width = side * 2 * (1-t) / Math.hypot(dx,dy);
        ctx.lineTo(orbitX*Math.cos(a)-dy*width,orbitY*Math.sin(a)+dx*width);
      }
    }
    ctx.fillStyle = fade;
    ctx.fill();
    ctx.save();
    ctx.translate(x,y);
    ctx.rotate(-orbitTilt+.08*Math.sin(time*1.5));
    const pulse = .94+.06*Math.cos(time*3);
    ctx.scale(pulse,pulse);
    ctx.strokeStyle = paper;
    ctx.lineJoin = 'round';
    ctx.lineWidth = 1.5;
    ctx.stroke(star);
    ctx.fillStyle = gold;
    ctx.fill(star);
    ctx.restore();
  }

  function draw(planet) {
    const {canvas, ctx, ink, paper} = planet;
    const scale = canvas.width / size;
    ctx.setTransform(scale,0,0,scale,0,0);
    ctx.clearRect(0,0,size,size);
    ctx.translate(size/2,size/2);
    ctx.rotate(orbitTilt);
    const orbit = time * tau / lapSeconds + .62;
    const behind = Math.sin(orbit) < 0;
    ctx.globalAlpha = .56;
    ring(ctx, Math.PI, 1.1, ink);
    ring(ctx, Math.PI, .55, ink, .88);
    ctx.globalAlpha = 1;
    if (behind) satellite(planet, orbit);
    ctx.save();
    ctx.rotate(globeTilt - orbitTilt);
    drawGlobe(planet);
    ctx.restore();
    // A thin gap separates the foreground ring from the globe.
    ring(ctx, 0, 4.6, paper);
    ring(ctx, 0, 1.35, ink);
    ctx.globalAlpha = .66;
    ring(ctx, 0, .65, ink, .88);
    ctx.globalAlpha = 1;
    if (!behind) satellite(planet, orbit);
  }
  function tick(now) {
    frame = 0;
    if (!last || now - last >= 32) {
      speed += (target - speed) * .14;
      time += Math.min(65, last ? now - last : 0) * .001 * speed;
      last = now;
      for (const planet of planets) if (planet.visible) draw(planet);
    }
    frame = requestAnimationFrame(tick);
  }
  function refresh() {
    cancelAnimationFrame(frame);
    last = 0;
    if (document.hidden) return;
    if (reduced.matches) time = 0;
    for (const planet of planets) {
      const {canvas} = planet;
      const style = getComputedStyle(canvas);
      planet.ink = style.getPropertyValue('--ink').trim();
      planet.paper = style.getPropertyValue('--page').trim();
      const dark = style.colorScheme === 'dark';
      planet.yellow = dark ? '#ffe04b' : '#ffce16';
      planet.gold = dark ? '#ffdb64' : '#e9a409';
      canvas.width = canvas.height = Math.max(size,canvas.clientWidth) * Math.max(2,Math.ceil(devicePixelRatio));
      draw(planet);
    }
    if (!reduced.matches) frame = requestAnimationFrame(tick);
  }
  home.addEventListener('pointerenter', () => target = 1.5);
  home.addEventListener('pointerleave', () => target = 1);
  reduced.addEventListener('change',refresh);
  document.addEventListener('visibilitychange',refresh);
  const resize = new ResizeObserver(refresh);
  for (const planet of planets) {
    resize.observe(planet.canvas);
    if ('IntersectionObserver' in window) {
      new IntersectionObserver(([entry]) => { planet.visible = entry.isIntersecting; }).observe(planet.canvas);
    }
  }
  new MutationObserver(refresh).observe(document.documentElement,{attributes:true,attributeFilter:['data-theme']});
  refresh();
})();

// Load third-party pages only while an Experience title is hovered.
(() => {
  let popup, timer;
  function closePreview() {
    clearTimeout(timer);
    popup?.remove();
    popup = null;
  }
  function preview(link) {
    const rect = link.getBoundingClientRect();
    const panel = document.createElement('aside');
    panel.className = 'site-preview';
    panel.setAttribute('aria-hidden', 'true');
    const header = document.createElement('header');
    header.textContent = link.hostname.replace(/^www[.]/, '');
    const viewport = document.createElement('div');
    panel.append(header, viewport);
    document.body.append(panel);
    popup = panel;
    const scale = panel.clientWidth / 1280;
    const below = innerHeight - rect.bottom;
    const above = rect.top;
    const up = below < 800 * scale + 60 && above > below;
    viewport.style.height = Math.min(800 * scale, Math.max(0, (up ? above : below) - 60)) + 'px';
    panel.style.left = Math.max(12, Math.min(rect.left, innerWidth - panel.offsetWidth - 12)) + 'px';
    panel.style.top = (up ? rect.top - panel.offsetHeight - 10 : rect.bottom + 10) + 'px';
    const frame = document.createElement('iframe');
    frame.title = link.textContent.trim();
    frame.tabIndex = -1;
    frame.referrerPolicy = 'no-referrer';
    frame.sandbox = 'allow-scripts allow-same-origin';
    frame.style.transform = 'scale(' + scale + ')';
    frame.onload = () => panel.classList.add('ready');
    frame.src = link.href;
    viewport.append(frame);
  }
  document.querySelectorAll('#experience [data-site-preview]').forEach(link => {
    link.addEventListener('pointerenter', event => {
      if (event.pointerType === 'touch') return;
      closePreview();
      timer = setTimeout(() => preview(link), 160);
    });
    for (const name of ['pointerleave','pointercancel','click']) link.addEventListener(name, closePreview);
  });
  for (const name of ['blur','resize','scroll','pagehide']) window.addEventListener(name, closePreview);
  document.addEventListener('keydown', event => { if (event.key === 'Escape') closePreview(); });
})();
