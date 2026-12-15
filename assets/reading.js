(() => {
  const root = document.documentElement;
  const language = document.getElementById('language');
  const archive = document.querySelector('[data-archive]');
  function updateLabels() {
    const zh = root.lang === 'zh';
    language.setAttribute('aria-label',zh ? 'Switch to English' : '切换到中文');
    for (const node of document.querySelectorAll('[data-en][data-zh]')) {
      const text = zh ? node.dataset.zh : node.dataset.en;
      if (node.matches('option')) node.textContent = text;
      else node.setAttribute('aria-label',text);
      if (node.matches('input')) node.placeholder = text;
    }
  }
  language.addEventListener('click', () => {
    root.lang = root.lang === 'zh' ? 'en' : 'zh';
    try { localStorage.setItem('locale-storage',root.lang); } catch (_) {}
    updateLabels();
  });
  addEventListener('pageshow', () => {
    // Archives start in English. Only the CV and articles restore a saved language.
    if (archive) return;
    try { root.lang = localStorage.getItem('locale-storage') || root.lang; } catch (_) {}
    updateLabels();
  });
  updateLabels();
  document.getElementById('print-cv')?.addEventListener('click', () => window.print());

  if (!archive) return;
  const search = archive.querySelector('input[type=search]');
  const filters = [...archive.querySelectorAll('[data-filter]')];
  const tags = [...archive.querySelectorAll('.tag-btn')];
  const entries = [...archive.querySelectorAll('[data-tags]')].map(row => {
    const topics = row.dataset.tags.split(',');
    const names = tags.filter(t => topics.includes(t.dataset.tag)).map(t => t.textContent);
    const text = [row.textContent, ...Object.values(row.dataset), ...names].join(' ')
      .replace(/[_\s]+/g,' ').toLowerCase();
    return {row,topics,text};
  });
  function render() {
    const query = search.value.trim().toLowerCase().replace(/[_\s]+/g,' ');
    const selected = tags.find(t => t.classList.contains('active')).dataset.tag;
    const filtered = entries.filter(({row,text}) => text.includes(query) && filters.every(filter =>
      filter.value === 'all' || row.dataset[filter.dataset.filter].split(',').includes(filter.value)
    ));
    const matches = (entry,tag) => tag === 'all' || entry.topics.includes(tag);
    for (const button of tags) {
      const tag = button.dataset.tag;
      button.setAttribute('aria-pressed',String(tag === selected));
      button.querySelector('.tag-count').textContent = filtered.filter(e => matches(e,tag)).length;
    }
    for (const entry of entries) entry.row.hidden = !filtered.includes(entry) || !matches(entry,selected);
    document.getElementById('no-posts').hidden = entries.some(e => !e.row.hidden);
  }
  for (const button of tags) {
    const count = document.createElement('span');
    count.className = 'tag-count';
    button.append(count);
    button.addEventListener('click', () => {
      tags.forEach(t => t.classList.toggle('active',t === button));
      render();
    });
  }
  search.addEventListener('input',render);
  filters.forEach(filter => filter.addEventListener('change',render));
  document.getElementById('clear-filters').addEventListener('click', () => {
    search.value = '';
    filters.forEach(filter => filter.value = 'all');
    tags[0].click();
    search.focus();
  });
  addEventListener('pageshow',render);
  render();

  for (const button of archive.querySelectorAll('.copy-citation')) {
    const code = button.parentElement.querySelector('code');
    const labels = [...button.children];
    const original = labels.map(label => label.textContent);
    let timer;
    button.addEventListener('click', async () => {
      let feedback;
      try {
        await navigator.clipboard.writeText(code.textContent);
        feedback = ['Copied', '已复制'];
      } catch {
        const range = document.createRange();
        range.selectNodeContents(code);
        const selection = window.getSelection();
        selection.removeAllRanges();
        selection.addRange(range);
        feedback = ['Selected, copy manually', '已选中，请手动复制'];
      }
      clearTimeout(timer);
      labels.forEach((label,i) => label.textContent = feedback[i]);
      timer = setTimeout(() => labels.forEach((label,i) => label.textContent = original[i]),2000);
    });
  }
})();
