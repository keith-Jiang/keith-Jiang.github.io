import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { existsSync, readFileSync } from 'node:fs';
import { test } from 'node:test';

const site = new URL('../', import.meta.url);
const read = path => readFileSync(new URL(path, site), 'utf8');
const build = mode => spawnSync(process.execPath, ['scripts/build-blogs.mjs', ...(mode ? [mode] : [])], {
  cwd: site,
  encoding: 'utf8',
});

test('静态构建从 Markdown 生成文章和归档，重复构建不改动产物', () => {
  assert.ok(existsSync(new URL('scripts/build-blogs.mjs', site)), '缺少 Markdown 博客构建入口');
  const result = build();
  assert.equal(result.status, 0, result.stderr);
  const check = build('--check');
  assert.equal(check.status, 0, check.stderr);

  const posts = JSON.parse(read('blogs/posts.json'));
  assert.ok(posts.filter(post => post.tag === 'rl').length >= 14);
  const archive = read('blogs/index.html');
  assert.match(archive, /data-tag="rl"/);
  for (const post of posts) {
    assert.match(read(`blogs/${post.slug}/index.html`), /class="post-body" lang="zh"/);
    assert.ok(archive.includes(`href="${post.slug}/"`), `归档缺少 ${post.slug}`);
  }
  assert.doesNotMatch(archive, /申博整理|3\.3\.0_RL_Basics/);
});

test('博客归档不显示页首导语', () => {
  const archive = read('blogs/index.html');
  const header = archive.match(/<header class="doc-head">([\s\S]*?)<\/header>/)?.[1];
  assert.ok(header);
  assert.doesNotMatch(header, /class="doc-summary"/);
});

test('博客分类在首页和归档使用 RAG 与 RL 短标签', () => {
  const home = read('index.html');
  const archive = read('blogs/index.html');
  for (const [tag, label] of [['rag', 'RAG'], ['rl', 'RL']]) {
    assert.ok(home.includes(`data-tag="${tag}">${label}</button>`), tag);
    assert.ok(archive.includes(`data-tag="${tag}" aria-pressed="false"><span class="en">${label}</span>`), tag);
  }
});

test('博客归档从标题开始，在摘要下显示阅读时间和已有的发表日期', () => {
  const posts = JSON.parse(read('blogs/posts.json'));
  const rows = [...read('blogs/index.html').matchAll(/<li data-tags="[^"]+"[^>]*>([\s\S]*?)<\/li>/g)];
  assert.equal(rows.length, posts.length);
  for (const [index, post] of posts.entries()) {
    const row = rows[index][1];
    assert.match(row, /^\s*<div>\s*<h2><a /, post.slug);
    assert.ok(row.includes(`href="${post.slug}/"`), post.slug);
    const meta = row.match(/<p class="entry-meta">([^\n]+)<\/p>/)?.[1];
    assert.ok(meta, post.slug);
    if (post.summary) assert.ok(row.indexOf('</p>') < row.indexOf('class="entry-meta"'), post.slug);
    assert.match(meta, /<span class="en">[1-9]\d* min<\/span><span class="zh">[1-9]\d* 分钟<\/span>/, post.slug);
    if (post.date) assert.ok(meta.includes(`<time datetime="${post.date}">`), post.slug);
    else assert.doesNotMatch(meta, /<time\b|aria-hidden="true"/, post.slug);
  }
});

test('博客归档在标题后显示 RAG 或 RL 徽标', () => {
  const posts = JSON.parse(read('blogs/posts.json'));
  const rows = [...read('blogs/index.html').matchAll(/<li data-tags="([^"]+)"[^>]*>([\s\S]*?)<\/li>/g)];
  assert.equal(rows.length, posts.length);
  for (const [, tag, row] of rows) {
    assert.ok(row.includes(`</a> <span class="entry-tag">${tag.toUpperCase()}</span></h2>`), tag);
  }
});

test('博客归档与论文列表共用玻璃描边，未悬停时仍显示边框', () => {
  const glass = read('assets/academic-glass.css');
  const rimRules = [...glass.matchAll(/:is\(#publications tr\[data-tags\],\s*#archive-posts > li\)::after\s*\{([^}]+)\}/g)];
  assert.ok(rimRules.some(([, rule]) => /opacity:var\(--row-rim-opacity,\s*0\)/.test(rule)), '博客归档没有复用论文列表的玻璃边框');
  const reading = read('assets/reading.css');
  assert.match(reading, /#archive-posts\s*\{[^}]*--row-rim-opacity:\s*(?:0?\.[1-9]\d*|1)\s*[;}]/);
});

test('首页用 BM25 的筛选标签和列表行显示全部文章', () => {
  const posts = JSON.parse(read('blogs/posts.json'));
  const section = read('index.html').match(/<section id="blogs"[\s\S]*?<\/section>/)?.[0];
  assert.ok(section);
  const rows = [...section.matchAll(/<div class="service-row" data-tags="([^"]+)">([\s\S]*?)<\/div>/g)];
  assert.equal(rows.length, posts.length);
  for (const [index, post] of posts.entries()) {
    const [, tag, row] = rows[index];
    assert.equal(tag, post.tag);
    assert.ok(section.includes(`data-tag="${post.tag}"`));
    assert.match(row, /<dt>\s*<svg aria-hidden="true"/);
    assert.ok(row.includes(`<dd>\n            <a href="blogs/${post.slug}/">`));
    if (post.date) assert.ok(row.includes(`<time datetime="${post.date}">`));
    else assert.doesNotMatch(row, /<time\b/);
  }
  assert.match(rows[0][2], /<time datetime="2026-11-21">Nov\. 2026<\/time>/);
});

test('首页博客具有与其他栏目相同的折叠按钮', () => {
  const section = read('index.html').match(/<section id="blogs"[\s\S]*?<\/section>/)?.[0];
  assert.ok(section);
  assert.match(section, /<\/dl>\s*<button type="button" id="more-blogs" class="list-toggle" aria-expanded="false" aria-controls="blog-list" hidden>/);
});

test('博客和论文页使用与 CV 相同的纯星点背景，首页保留完整背景', () => {
  const posts = JSON.parse(read('blogs/posts.json'));
  const cv = read('cv/index.html');
  const script = html => html.match(/assets\/constellations\.js\?v=[^"]+/)?.[0];
  const starsOnly = /<canvas id="constellation-sky" data-sky="stars-only" aria-hidden="true"><\/canvas>/;
  assert.match(cv, starsOnly);
  assert.ok(script(cv));
  for (const path of ['blogs/index.html', 'publications/index.html', ...posts.map(post => `blogs/${post.slug}/index.html`)]) {
    const page = read(path);
    assert.ok(starsOnly.test(page), `${path} 没有使用纯星点背景`);
    assert.equal(script(page), script(cv), path);
  }
  assert.doesNotMatch(read('index.html'), starsOnly);
});

test('博客文章页先显示标题，阅读时间和已有日期位于标题下方', () => {
  for (const post of JSON.parse(read('blogs/posts.json'))) {
    const page = read(`blogs/${post.slug}/index.html`);
    const header = page.match(/<article>\s*<header class="doc-head">([\s\S]*?)<\/header>/)?.[1];
    assert.ok(header, post.slug);
    assert.match(header, /^\s*<div class="doc-bar">\s*<h1>/, post.slug);
    assert.doesNotMatch(header, /class="back-link"/, post.slug);
    const byline = header.match(/<div class="byline">([\s\S]*?)<\/div>/)?.[1];
    assert.ok(byline, post.slug);
    assert.match(byline, /<span class="en">[1-9]\d* min<\/span>/, post.slug);
    if (post.date) assert.ok(byline.includes(`<time datetime="${post.date}">`), post.slug);
    else assert.doesNotMatch(byline, /<time\b/, post.slug);
    assert.match(page, /<footer class="post-end">\s*<a class="back-link"/, post.slug);
  }
});

test('RL 文章像 BM25 一样显示双语摘要、阅读时间和一级章节目录', () => {
  const posts = JSON.parse(read('blogs/posts.json'));
  for (const post of posts.filter(post => post.tag === 'rl')) {
    const page = read(`blogs/${post.slug}/index.html`);
    assert.match(page, /<p class="doc-summary"><span class="en">[^<]+<\/span><span class="zh">[^<]+<\/span><\/p>\s*<div class="byline">/, post.slug);
    const byline = page.match(/<div class="byline">([\s\S]*?)<\/div>/)[1];
    assert.match(byline, /<span class="en">[1-9]\d* min<\/span><span class="zh">[1-9]\d* 分钟<\/span>/, post.slug);
    if (!post.date) assert.doesNotMatch(byline, /<time\b/);
    const outline = page.match(/<nav class="article-outline"[^>]*>([\s\S]*?)<\/nav>/)?.[1];
    assert.ok(outline, post.slug);
    const links = [...outline.matchAll(/href="#([^"]+)"/g)].map(match => match[1]);
    const body = page.match(/<div class="post-body"[^>]*>([\s\S]*?)<footer class="post-end">/)[1];
    const headings = [...body.matchAll(/<h2 id="([^"]+)">/g)].map(match => match[1]);
    assert.ok(headings.length > 0, post.slug);
    assert.deepEqual(links, headings, post.slug);
  }
  const basics = read('blogs/llm-rl/basics/index.html');
  assert.match(basics, /<h2 id="11-状态state">/);
});

test('BM25 可编辑源码保留原有公式、代码和目录链接', () => {
  assert.ok(existsSync(new URL('blogs/bm25-sparse-retrieval/post.md', site)), '缺少可编辑的 BM25 源码');
  const source = read('blogs/bm25-sparse-retrieval/post.md');
  assert.match(source, /```python/);
  assert.match(source, /\$\$\s*\\operatorname\{score\}/);
  assert.doesNotMatch(source, /<span class="katex/);
  const page = read('blogs/bm25-sparse-retrieval/index.html');
  assert.match(page, /class="article-outline"/);
  assert.match(page, /class="katex-display"/);
  assert.match(page, /class="language-python"/);
  assert.match(page, /id="1-公式解析"/);
});

test('RL 文章的数学公式不会以原始分隔符出现在正文里', () => {
  for (const post of JSON.parse(read('blogs/posts.json')).filter(post => post.tag === 'rl')) {
    const page = read(`blogs/${post.slug}/index.html`);
    const prose = page.replace(/<(annotation|code)\b[^>]*>[\s\S]*?<\/\1>/g, '').replace(/<[^>]+>/g, '');
    const unrendered = prose.match(/\$\$|\$\s*[\\|]|[\\|]\$/);
    assert.equal(unrendered?.[0], undefined, `原始公式分隔符出现在 ${post.slug}`);
  }
});
