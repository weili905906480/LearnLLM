import { defineConfig } from 'vitepress'
// https://vitepress.dev/reference/site-config

// 1. 获取环境变量并判断
// 如果环境变量 EDGEONE 等于 '1'，说明在 EdgeOne 环境，使用根路径 '/'
// 否则默认是 GitHub Pages 环境，使用仓库子路径 '/easy-vecdb/'
const isEdgeOne = process.env.EDGEONE === '1'
const baseConfig = isEdgeOne ? '/' : '/repo-template/'

export default defineConfig({
  lang: 'zh-CN',
  title: "Datawhale开源教程",
  description: "AI前沿知识开源教程",
  base: baseConfig,
  markdown: {
    math: true
  },
  themeConfig: {
    // https://vitepress.dev/reference/default-theme-config
    logo: '/datawhale-logo.png',
    nav: [
      { text: 'PDF版本下载', link: 'https://github.com/datawhalechina/repo-template/releases' },
    ],
    search: {
      provider: 'local',
      options: {
        translations: {
          button: {
            buttonText: '搜索文档',
            buttonAriaLabel: '搜索文档'
          },
          modal: {
            noResultsText: '无法找到相关结果',
            resetButtonTitle: '清除查询条件',
            footer: {
              selectText: '选择',
              navigateText: '切换'
            }
          }
        }
      }
    },
    sidebar: [
      {
        text: 'GGUF 量化内幕',
        items: [
          { text: '教程总览', link: '/' },
          { text: '第1章 为什么需要 GGUF 量化', link: '/chapter01/' },
          { text: '第2章 数值基础与量化误差', link: '/chapter02/' },
          { text: '第3章 GGUF 容器与张量类型', link: '/chapter03/' },
          { text: '第4章 Q4_0：块量化的起点', link: '/chapter04/' },
          { text: '第5章 Q8_0 与简单块家族', link: '/chapter05/' },
          { text: '第6章 K-quants 总览：超级块与两级尺度', link: '/chapter06/' },
          { text: '第7章 Q4_K：最常用的 K-quant', link: '/chapter07/' },
          { text: '第8章 Q5_K：4-bit 主体加高位平面', link: '/chapter08/' },
          { text: '第9章 Q6_K：6-bit 子块与输出层', link: '/chapter09/' },
          { text: '第10章 Q2_K 与 Q3_K：极端压缩的边界', link: '/chapter10/' },
          { text: '第11章 IQ 系列：重要性矩阵与码本量化', link: '/chapter11/' },
          { text: '第12章 UD_IQ：Unsloth Dynamic 的模型级混合', link: '/chapter12/' },
          { text: '第13章 三值量化：STQ1_0 与 PTQ1_0', link: '/chapter13/' },
          { text: '第14章 _S/_M/_L 与逐张量混合精度', link: '/chapter14/' },
          { text: '第15章 量化工具链与工作流', link: '/chapter15/' },
          { text: '第16章 llama.cpp 量化代码架构', link: '/chapter16/' },
          { text: '第17章 反量化与矩阵乘性能', link: '/chapter17/' },
          { text: '第18章 正确性验证与质量评估', link: '/chapter18/' },
          { text: '第19章 跨引擎与格式互操作', link: '/chapter19/' },
          { text: '第20章 未来与标准化', link: '/chapter20/' },
          {
            text: '附录',
            collapsed: true,
            items: [
              { text: '附录 A 公式速查', link: '/appendix-a/' },
              { text: '附录 B 字节布局图集', link: '/appendix-b/' },
              { text: '附录 C 最小 Python 参考实现', link: '/appendix-c/' },
              { text: '附录 D gguf-py API 速查', link: '/appendix-d/' },
              { text: '附录 E llama.cpp 关键函数索引', link: '/appendix-e/' },
              { text: '附录 F 实验脚本与命令', link: '/appendix-f/' },
              { text: '附录 G 术语表', link: '/appendix-g/' },
              { text: '附录 H 参考文献与版本说明', link: '/appendix-h/' }
            ]
          }
        ]
      }
    ],

    socialLinks: [
      { icon: 'github', link: 'https://github.com/datawhalechina/repo-template' }
    ],

    editLink: {
      pattern: 'https://github.com/datawhalechina/repo-template/blob/main/docs/:path'
    },

    footer: {
      message: '<a href="https://beian.miit.gov.cn/" target="_blank">京ICP备2026002630号-1</a> | <a href="https://beian.mps.gov.cn/#/query/webSearch?code=11010602202215" rel="noreferrer" target="_blank">京公网安备11010602202215号</a>',
      copyright: '本作品采用 <a href="http://creativecommons.org/licenses/by-nc-sa/4.0/" target="_blank">知识共享署名-非商业性使用-相同方式共享 4.0 国际许可协议（CC BY-NC-SA 4.0）</a> 进行许可'
    }
  }
})

