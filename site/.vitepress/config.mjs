import { existsSync, statSync } from 'node:fs'
import { posix } from 'node:path'
import { renderMermaidSVG } from 'beautiful-mermaid'
import { slug } from 'github-slugger'
import { defineConfig } from 'vitepress'
import { checkLinks } from '../check.mjs'

const repository = 'https://github.com/iamwavecut/ninfer-all'
const base = '/ninfer-all/'

// Let VitePress handle page links, including its normal dead-link check.
// Source files outside the book must exist in the checkout before we link to GitHub.
function repositoryLinks(md) {
  const render = md.renderer.rules.link_open
  md.renderer.rules.link_open = (tokens, index, options, env, self) => {
    const link = tokens[index]
    const href = link.attrGet('href')
    if (href && !/^(?:#|[a-z][\w+.-]*:|\/\/)/i.test(href)) {
      const url = new URL(href, `https://docs.local/${env.relativePath}`)
      const path = decodeURIComponent(url.pathname.slice(1))
      const suffix = url.search + url.hash
      const page = path.replace(/\bREADME\.md$/, 'index.md')
      if (path === 'docs/config-calculator.html') {
        // This is a standalone application. Bypass the Vue router.
        link.attrSet('href', base + path + suffix)
        link.attrSet('target', '_blank')
      } else if (path === 'CHANGELOG') {
        link.attrSet('href', '/changelog.md' + suffix)
      } else if (page.endsWith('.md') && existsSync(posix.join('.content', page))) {
        link.attrSet('href', '/' + page + suffix)
      } else if (existsSync(posix.join('.content', path, 'index.md'))) {
        link.attrSet('href', '/' + posix.join(path, 'index.md') + suffix)
      } else {
        const file = statSync(posix.join('..', path), { throwIfNoEntry: false })
        if (!file) throw new Error(`${env.relativePath}: missing repository link ${href}`)
        const kind = file.isDirectory() ? 'tree' : 'blob'
        link.attrSet('href', `${repository}/${kind}/master${url.pathname}${suffix}`)
      }
    }
    return render(tokens, index, options, env, self)
  }
}

// Render the maintainer guides' Mermaid diagrams once at build time.
function diagrams(md) {
  const fence = md.renderer.rules.fence
  md.renderer.rules.fence = (tokens, index, ...args) => {
    const { info, content } = tokens[index]
    if (info.trim() !== 'mermaid') return fence(tokens, index, ...args)
    const svg = renderMermaidSVG(content, { bg: '#ffffff', fg: '#102443', accent: '#2059d7' })
      .replace(/^\s*@import .*$/gm, '')
    const src = 'data:image/svg+xml;base64,' + Buffer.from(svg).toString('base64')
    return `<div class="diagram" tabindex="0"><img src="${src}" alt="${md.utils.escapeHtml(content.trim())}"></div>`
  }
}

export default defineConfig({
  title: 'NInfer-all',
  description: 'Run language models on NVIDIA GPUs with NInfer-all.',
  base,
  buildEnd: checkLinks,
  transformPageData(page) {
    if (page.relativePath === 'index.md') page.frontmatter.outline = 2
  },
  srcDir: '.content',
  head: [['link', { rel: 'icon', href: base + 'logo.svg' }]],
  markdown: {
    anchor: { slugify: slug },
    config(md) {
      repositoryLinks(md)
      diagrams(md)
    }
  },
  themeConfig: {
    logo: '/logo.svg',
    search: { provider: 'local' },
    outline: [2, 3],
    nav: [
      { text: 'Guides', link: '/docs/' },
      { text: 'Changelog', link: '/changelog' },
      { text: 'Sponsor', link: 'https://github.com/sponsors/iamwavecut' }
    ],
    socialLinks: [{ icon: 'github', link: repository }],
    sidebar: [
      { text: 'Get started', items: [
        { text: 'Overview', link: '/' },
        { text: 'Supported GPUs', link: '/docs/gpus' },
        { text: 'Launch recipes', link: '/docs/recipes' },
        { text: 'Linux', link: '/docs/build-linux' },
        { text: 'Windows', link: '/docs/build-windows' }
      ] },
      { text: 'Run models', items: [
        { text: 'Command line', link: '/docs/cli' },
        { text: 'HTTP server', link: '/docs/serving' },
        { text: 'Expert storage', link: '/docs/expert-disk-reads' },
        { text: 'Weight conversion', link: '/docs/weight-conversion' },
        { text: 'Model guides', link: '/docs/#user-guides' }
      ] },
      { text: 'Measurements', items: [
        { text: 'Performance', link: '/docs/performance' },
        { text: 'Benchmarks', link: '/bench/' },
        { text: 'Perplexity', link: '/docs/perplexity' }
      ] },
      { text: 'Development', items: [
        { text: 'All guides', link: '/docs/' },
        { text: 'Maintainer references', link: '/docs/#maintainer-references' },
        { text: 'Contributing', link: '/CONTRIBUTING' }
      ] }
    ]
  }
})
