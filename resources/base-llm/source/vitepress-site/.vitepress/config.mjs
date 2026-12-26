import footnote from 'markdown-it-footnote'
import { defineConfig } from 'vitepress'
import { readFileSync } from 'node:fs'
const sidebar = JSON.parse(readFileSync(new URL('./sidebar.json', import.meta.url), 'utf8'))
export default defineConfig({
  title: 'LLM 前世今生',
  description: '从 NLP 基础到大语言模型的学习教程',
  lang: 'zh-CN',
  srcDir: 'docs',
  ignoreDeadLinks: true,
  markdown: { math: true, config(md) { md.use(footnote) } },
  themeConfig: {
    nav: [{ text: '首页', link: '/' }, { text: '教程简介', link: '/README' }],
    sidebar,
    search: { provider: 'local' },
    outline: { label: '本页目录' },
    docFooter: { prev: '上一篇', next: '下一篇' },
    returnToTopLabel: '回到顶部',
    sidebarMenuLabel: '目录',
    darkModeSwitchLabel: '外观'
  }
})
