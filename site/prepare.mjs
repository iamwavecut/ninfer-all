import { execFileSync } from 'node:child_process'
import { copyFileSync, mkdirSync, rmSync, statSync } from 'node:fs'
import { dirname } from 'node:path'

// Keep the repository layout so relative links also work in GitHub's Markdown viewer.
function copy(source, destination) {
  const target = `.content/${destination}`
  mkdirSync(dirname(target), { recursive: true })
  copyFileSync(`../${source}`, target)
}

rmSync('.content', { recursive: true, force: true })
const files = execFileSync('git', [
  'ls-files', '-z', '--cached', '--others', '--exclude-standard', '--',
  'README.md', 'CONTRIBUTING.md', 'CONTRIBUTORS.md',
  ...['bench', 'docs', 'eval', 'examples', 'kernel', 'scripts', 'tests', 'tools']
    .map(dir => `${dir}/*.md`),
  'docs/assets/*.svg'
], { cwd: '..', encoding: 'utf8' })

for (const file of files.split('\0')) {
  if (!file || !statSync(`../${file}`, { throwIfNoEntry: false })?.isFile()) continue
  copy(file, file.replace(/\bREADME\.md$/, 'index.md'))
}
copy('CHANGELOG', 'changelog.md')
copy('docs/config-calculator.html', 'public/docs/config-calculator.html')
copy('site/logo.svg', 'public/logo.svg')
