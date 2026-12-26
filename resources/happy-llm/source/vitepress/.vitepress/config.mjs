import { createRequire } from 'node:module'
const require = createRequire(import.meta.url)
import { defineConfig } from 'vitepress'
import { readdirSync } from 'node:fs'
import { fileURLToPath } from 'node:url'

const docs = fileURLToPath(new URL('../../docs/', import.meta.url))
const chapters = Array.from({ length: 7 }, (_, i) => {
  const dir = 'chapter' + (i + 1)
  const files = readdirSync(docs + dir, { withFileTypes: true })
    .filter(f => f.isFile() && f.name.endsWith('.md'))
    .map(f => f.name)
  const main = files.find(f => f.startsWith(['第一章', '第二章', '第三章', '第四章', '第五章', '第六章', '第七章'][i]))
  const ordered = [main, ...files.filter(f => f !== main)].filter(Boolean)
  const nested = i === 4 ? readdirSync(docs + dir + '/notes').filter(f => f.endsWith('.md')).map(f => ({
    text: f.replace(/\.md$/, ''), link: '/' + dir + '/notes/' + f.replace(/\.md$/, '')
  })) : []
  return {
    text: '第' + ['一','二','三','四','五','六','七'][i] + '章',
    collapsed: true,
    items: [...ordered.map(f => ({ text: f.replace(/\.md$/, ''), link: '/' + dir + '/' + f.replace(/\.md$/, '') })), ...nested]
  }
})

export default defineConfig({
  title: 'Happy-LLM',
  description: '从零开始构建大模型',
  lang: 'zh-CN',
  srcDir: '../docs',
  rewrites: { 'README.md': 'index.md' },
  vite: { resolve: { alias: [ { find: 'vue/server-renderer', replacement: require.resolve('vue/server-renderer') }, { find: 'vue', replacement: require.resolve('vue/dist/vue.runtime.esm-bundler.js') } ] } },
  cleanUrls: true,
  ignoreDeadLinks: [/^\.\/code(?:\/|$)/, /^\.\/chapter6\/code(?:\/|$)/, /^\.\/RAG\/.+\.py$/],
  themeConfig: {
    nav: [{ text: '首页', link: '/' }],
    search: { provider: 'local' },
    sidebar: [
      { text: '开始学习', items: [
        { text: '首页', link: '/' },
        { text: '学习与环境准备', link: '/学习与环境准备' },
        { text: '前言', link: '/前言' }
      ] },
      ...chapters
    ]
  }
})
