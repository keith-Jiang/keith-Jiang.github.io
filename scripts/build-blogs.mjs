import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { dirname, relative, resolve, sep } from 'node:path';
import { fileURLToPath } from 'node:url';
import { katex } from '@mdit/plugin-katex';
import MarkdownIt from 'markdown-it';
import Prism from 'prismjs';
import 'prismjs/components/prism-python.js';

const site = resolve(fileURLToPath(new URL('../', import.meta.url)));
const blogs = resolve(site, 'blogs');
const require = createRequire(import.meta.url);
const katexDist = dirname(require.resolve('katex'));
const read = path => readFileSync(path, 'utf8');
const posts = JSON.parse(read(resolve(blogs, 'posts.json')));
const template = read(resolve(site, 'scripts/post-template.html'));
const archivePath = resolve(blogs, 'index.html');
const topics = {
  rag: ['RAG systems', 'RAG systems'],
  rl: ['Reinforcement learning', '强化学习'],
};
const md = new MarkdownIt({ html: true, linkify: true }).use(katex, {
  delimiters: 'all', mathFence: true, strict: 'ignore', throwOnError: true,
});
const escape = md.utils.escapeHtml;
const bilingual = ([en, zh]) => `<span class="en">${escape(en)}</span><span class="zh">${escape(zh)}</span>`;
const outputs = new Map();
const articlesBySource = new Map();
const slugs = new Set();
for (const post of posts) {
  if (!/^[a-z0-9]+(?:-[a-z0-9]+)*(?:\/[a-z0-9]+(?:-[a-z0-9]+)*)*$/.test(post.slug) || slugs.has(post.slug)) {
    throw new Error(`博客 slug 无效或重复：${post.slug}`);
  }
  slugs.add(post.slug);
  const source = resolve(blogs, post.source);
  if (!source.startsWith(`${blogs}${sep}`) || !source.endsWith('.md') || articlesBySource.has(source)) {
    throw new Error(`博客源码路径无效或重复：${post.source}`);
  }
  articlesBySource.set(source, resolve(blogs, post.slug));
}

function localLink(url, env) {
  if (!url || url.startsWith('#') || url.startsWith('?')) return url;
  if (/^(?:[a-z][a-z\d+.-]*:|\/\/)/i.test(url)) return md.validateLink(url) ? url : '';
  const [, pathname, suffix] = url.match(/^([^?#]*)(.*)$/);
  const decoded = decodeURIComponent(pathname);
  const target = decoded.startsWith('/') ? resolve(site, `.${decoded}`) : resolve(dirname(env.source), decoded);
  if (!target.startsWith(`${site}${sep}`) && target !== site) {
    throw new Error(`链接指向站点之外：${url}`);
  }
  const article = articlesBySource.get(target);
  if (!article && !existsSync(target)) throw new Error(`找不到本地链接或图片：${url}`);
  const path = relative(env.output, article ?? target).split(sep).map(encodeURIComponent).join('/') || '.';
  return `${path}${article || pathname.endsWith('/') ? '/' : ''}${suffix}`;
}

for (const [rule, attr] of [['image', 'src'], ['link_open', 'href']]) {
  const render = md.renderer.rules[rule] ?? ((tokens, index, options, _env, self) => self.renderToken(tokens, index, options));
  md.renderer.rules[rule] = (tokens, index, options, env, self) => {
    const token = tokens[index];
    if (token.attrGet(attr)) token.attrSet(attr, localLink(token.attrGet(attr), env));
    if (rule === 'image') token.attrSet('loading', 'lazy');
    return render(tokens, index, options, env, self);
  };
}

// 兼容旧笔记中常见的 Typora 图片和换行，不把任意原始 HTML 发布到站点。
function renderLegacyHtml(tokens, index, _options, env) {
  const html = tokens[index].content;
  const tag = html.trim();
  if (/^<br\s*\/?>$/i.test(tag)) return html.replace(tag, '<br>');
  if (!/^<img\s[^<>]*\/?>$/i.test(tag)) return escape(html);
  const attrs = new Map([...tag.matchAll(/\b(src|alt|style)\s*=\s*(["'])(.*?)\2/gi)]
    .map(([, name, , value]) => [name.toLowerCase(), md.utils.unescapeAll(value)]));
  if (!attrs.get('src')) return escape(html);
  const zoom = attrs.get('style')?.match(/^\s*zoom:\s*(\d{1,3})%;?\s*$/)?.[1];
  return html.replace(tag, () => `<img src="${escape(localLink(attrs.get('src'), env))}" alt="${escape(attrs.get('alt') ?? '')}" loading="lazy"${zoom ? ` style="zoom:${zoom}%"` : ''}>`);
}
md.renderer.rules.html_block = renderLegacyHtml;
md.renderer.rules.html_inline = renderLegacyHtml;
md.renderer.rules.table_open = () => '<div class="table-scroll"><table>\n';
md.renderer.rules.table_close = () => '</table></div>\n';
md.renderer.rules.fence = (tokens, index) => {
  const { content, info } = tokens[index];
  const language = info.trim().split(/\s+/)[0] || 'text';
  const grammar = Object.hasOwn(Prism.languages, language) ? Prism.languages[language] : null;
  const code = grammar && typeof grammar === 'object' ? Prism.highlight(content, grammar, language) : escape(content);
  return `<pre class="language-${escape(language)}"><code>${code}</code></pre>\n`;
};

const words = new Intl.Segmenter('zh', { granularity: 'word' });

function renderBody(markdown, env) {
  // 页面模板提供标题，正文按原有父子关系排成二级章节和下属小节。
  const tokens = md.parse(markdown.replace(/^\s*# [^\n]*\n/, ''), env);
  const sourceLevels = [];
  const ids = new Set();
  const outline = [];
  let wordCount = 0;
  for (const [index, token] of tokens.entries()) {
    if (token.type === 'inline') {
      for (const child of token.children) {
        if (child.type !== 'text' && child.type !== 'code_inline') continue;
        for (const { isWordLike } of words.segment(child.content)) {
          if (isWordLike) wordCount++;
        }
      }
    }
    if (token.type !== 'heading_open') continue;
    const level = Number(token.tag[1]);
    while (sourceLevels.length && sourceLevels.at(-1) >= level) sourceLevels.pop();
    sourceLevels.push(level);
    token.tag = tokens[index + 2].tag = `h${Math.min(sourceLevels.length + 1, 6)}`;
    const inline = tokens[index + 1];
    const text = inline.children.map(child => child.content).join('').trim();
    const base = text.toLowerCase().replace(/[^\p{L}\p{N}\s_-]/gu, '').trim().replace(/\s+/g, '-') || 'section';
    let id = base;
    for (let n = 2; ids.has(id); n++) id = `${base}-${n}`;
    ids.add(id);
    token.attrSet('id', id);
    if (token.tag === 'h2') outline.push(`<a href="#${id}">${escape(text)}</a>`);
  }
  return {
    estimatedMinutes: Math.max(1, Math.ceil(wordCount / 220)),
    body: md.renderer.render(tokens, md.options, env),
    outline: outline.length ? `<nav class="article-outline" aria-label="文章目录" lang="zh">\n        ${outline.join('\n        ')}\n      </nav>` : '',
  };
}

const shortMonth = new Intl.DateTimeFormat('en-US', { month: 'short', timeZone: 'UTC' });

function dateLabel(date, monthOnly = false) {
  if (!date) return '';
  const day = new Date(`${date}T00:00:00Z`);
  const year = day.getUTCFullYear();
  const month = shortMonth.format(day);
  const monthLabel = month === 'May' ? month : `${month}.`;
  const en = `${monthLabel} ${day.getUTCDate()}, ${year}`;
  const zh = `${year} 年 ${day.getUTCMonth() + 1} 月 ${day.getUTCDate()} 日`;
  return `<time datetime="${escape(date)}">${monthOnly ? `${monthLabel} ${year}` : bilingual([en, zh])}</time>`;
}

const duration = (minutes, className = '') => minutes ? `<span${className ? ` class="${className}"` : ''}>${bilingual([`${minutes} min`, `${minutes} 分钟`])}</span>` : '';
const summary = (text, className = '') => text ? `<p${className ? ` class="${className}"` : ''}>${bilingual(text)}</p>` : '';
const readingTimes = new Map();
for (const post of posts) {
  const source = resolve(blogs, post.source);
  const output = articlesBySource.get(source);
  try {
    if (!Object.hasOwn(topics, post.tag)) throw new Error(`未知专题：${post.tag}`);
    const { body, outline, estimatedMinutes } = renderBody(read(source), { source, output });
    const minutes = post.minutes ?? estimatedMinutes;
    readingTimes.set(post.slug, minutes);
    const values = {
      body,
      outline,
      source: escape(`blogs/${post.source}`),
      root: `${relative(output, site)}/`,
      archive: `${relative(output, blogs)}/`,
      slug: post.slug,
      title: escape(post.title[0]),
      description: escape(post.summary?.[0] ?? post.title[0]),
      heading: bilingual(post.title),
      topic: bilingual(topics[post.tag]),
      dateLine: post.date ? `          ${dateLabel(post.date)}\n` : '',
      duration: duration(minutes),
      summary: summary(post.summary, 'doc-summary'),
    };
    outputs.set(resolve(output, 'index.html'), template.replace(/{{(\w+)}}/g, (_, key) => values[key] ?? ''));
  } catch (error) {
    throw new Error(`${post.source}：${error.message}`, { cause: error });
  }
}

function replaceSection(html, name, content) {
  const section = new RegExp(`^( +)(<!-- BLOG_${name}_START -->)[\\s\\S]*?^ +<!-- BLOG_${name}_END -->`, 'm');
  if (!section.test(html)) throw new Error(`页面缺少 BLOG_${name} 标记`);
  return html.replace(section, (_, indent, start) => `${indent}${start}\n${content.map(line => `${indent}${line}`).join('\n')}\n${indent}<!-- BLOG_${name}_END -->`);
}

const tags = [...new Set(posts.map(post => post.tag))];
let archive = read(archivePath);
archive = replaceSection(archive, 'TAGS', tags.map(tag =>
  `<button class="tag-btn" type="button" data-tag="${tag}" aria-pressed="false">${bilingual(topics[tag])}</button>`));
archive = replaceSection(archive, 'YEARS', [...new Set(posts.filter(post => post.date).map(post => post.date.slice(0, 4)))].sort().reverse()
  .map(year => `<option value="${year}">${year}</option>`));
archive = replaceSection(archive, 'POSTS', posts.flatMap(post => [
  `<li data-tags="${post.tag}" data-year="${post.date?.slice(0, 4) ?? ''}" data-author="Runze Jiang 姜润泽">`,
  `  <div class="entry-date">${dateLabel(post.date) || bilingual(topics[post.tag])}${duration(readingTimes.get(post.slug), 'duration')}</div>`,
  '  <div>',
  `    <h2><a href="${post.slug}/">${bilingual(post.title)}</a></h2>`,
  ...(post.summary ? [`    ${summary(post.summary)}`] : []),
  '  </div>',
  '  <span class="post-arrow" aria-hidden="true">↗</span>',
  '</li>',
]));
outputs.set(archivePath, archive);

const homePath = resolve(site, 'index.html');
const bookIcon = '<svg aria-hidden="true" viewBox="0 0 24 24"><path d="M12 6C9 4 6 3.5 2 4v15c4-.5 7 0 10 2 3-2 6-2.5 10-2V4c-4-.5-7 0-10 2Zm0 0v15M5 8l4 1m-4 3 4 1"/></svg>';
let home = replaceSection(read(homePath), 'TAGS', tags.map(tag =>
  `<button type="button" class="tag-btn" data-tag="${tag}">${escape(topics[tag][0])}</button>`));
home = replaceSection(home, 'POSTS', posts.flatMap(post => [
  `<div class="service-row" data-tags="${post.tag}">`,
  '  <dt>',
  `    ${bookIcon}`,
  `    ${escape(topics[post.tag][0])}`,
  '  </dt>',
  '  <dd>',
  `    <a href="blogs/${post.slug}/">${escape(post.title[0])}</a>`,
  ...(post.date ? [`    ${dateLabel(post.date, true)}`] : []),
  '  </dd>',
  '</div>',
]));
outputs.set(homePath, home);

// 使用与构建端 KaTeX 版本一致的本地样式和字体，浏览器无需连接 CDN。
const css = read(resolve(katexDist, 'katex.min.css'));
outputs.set(resolve(site, 'assets/katex/katex.min.css'), css);
outputs.set(resolve(site, 'assets/katex/LICENSE'), read(resolve(katexDist, '../LICENSE')));
for (const [, path] of css.matchAll(/url\((fonts\/[^)]+)\)/g)) {
  outputs.set(resolve(site, 'assets/katex', path), readFileSync(resolve(katexDist, path)));
}

const check = process.argv.includes('--check');
const changed = [...outputs].filter(([path, data]) => !existsSync(path) || !readFileSync(path).equals(Buffer.from(data)));
for (const [path, data] of changed) {
  if (check) console.error(`需要重新生成：${relative(site, path)}`);
  else {
    mkdirSync(dirname(path), { recursive: true });
    writeFileSync(path, data);
  }
}
if (check && changed.length) process.exitCode = 1;
else console.log(`博客：${posts.length} 篇文章，${check ? '生成结果已同步' : `更新 ${changed.length} 个文件`}。`);
