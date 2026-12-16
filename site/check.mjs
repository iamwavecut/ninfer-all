import { readFileSync, readdirSync } from 'node:fs'
import { join, sep } from 'node:path'
import { parse } from 'parse5'

// VitePress checks page links. Check the rendered URLs too, including fragments,
// the standalone calculator and references in the theme under the Pages base path.
export function checkLinks({ outDir, site: { base } }) {
  const root = new URL(base, 'https://docs.local')
  const files = new Set(readdirSync(outDir, { recursive: true }).map(path => path.split(sep).join('/')))
  const pages = new Map()
  const links = []

  for (const file of files) {
    if (!file.endsWith('.html')) continue
    const ids = new Set()
    pages.set(file, ids)
    function visit(node) {
      for (const { name, value } of node.attrs || []) {
        if (name === 'id') ids.add(value)
        if (name === 'href' || name === 'src') {
          const url = new URL(value, new URL(file, root))
          if (url.origin === root.origin) links.push({ file, value, url })
        }
      }
      node.childNodes?.forEach(visit)
    }
    visit(parse(readFileSync(join(outDir, file), 'utf8')))
  }

  const errors = new Set()
  for (const { file, value, url } of links) {
    let path = decodeURIComponent(url.pathname.slice(root.pathname.length))
    if (url.pathname.endsWith('/')) path += 'index.html'
    const id = decodeURIComponent(url.hash.slice(1))
    if (!url.pathname.startsWith(root.pathname) || !files.has(path) ||
        (id && pages.has(path) && !pages.get(path).has(id))) {
      errors.add(`${file} -> ${value}`)
    }
  }
  if (errors.size) throw new Error(`Broken site links:\n${[...errors].join('\n')}`)
  console.log(`Checked ${links.length} internal links and assets on ${pages.size} HTML pages.`)
}
