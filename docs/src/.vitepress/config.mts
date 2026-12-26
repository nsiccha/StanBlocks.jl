import { defineConfig, type HeadConfig } from 'vitepress'
import { tabsMarkdownPlugin } from 'vitepress-plugin-tabs'
import { mathjaxPlugin } from './mathjax-plugin.ts'
import { juliaReplTransformer } from './julia-repl-transformer.ts'
import { stanLanguage } from './stan-language.ts'
import vegaHead from './vega-head.mts' // written by docs/make.jl
const mathjax = mathjaxPlugin()
await mathjax.init

const baseTemp = { base: 'REPLACE_ME_DOCUMENTER_VITEPRESS' }
const versionsJs = 'REPLACE_ME_DOCUMENTER_VITEPRESS_VERSIONS_JS'
const versionsHead: HeadConfig[] = versionsJs ? [['script', { src: versionsJs }]] : []
const navTemp = { nav: 'REPLACE_ME_DOCUMENTER_VITEPRESS' }

export default defineConfig({
  base: 'REPLACE_ME_DOCUMENTER_VITEPRESS',
  title: 'REPLACE_ME_DOCUMENTER_VITEPRESS',
  description: 'Probabilistic model composition in Julia, compiled to Stan.',
  outDir: 'REPLACE_ME_DOCUMENTER_VITEPRESS',
  cleanUrls: true,
  lastUpdated: true,
  head: [
    ...versionsHead,
    ['script', { src: `${baseTemp.base}siteinfo.js` }],
    ...vegaHead(baseTemp.base),
    // REPLACE_ME_DOCUMENTER_VITEPRESS_NOINDEX
  ],
  markdown: {
    anchor: { slugify: (anchor) => anchor },
    codeTransformers: [juliaReplTransformer()],
    config(md) {
      md.use(tabsMarkdownPlugin)
      mathjax.markdownConfig(md)
    },
    theme: { light: 'github-light', dark: 'github-dark' },
    languages: [stanLanguage],
  },
  vite: {
    plugins: [mathjax.vitePlugin],
    define: {
      __DEPLOY_ABSPATH__: JSON.stringify('REPLACE_ME_DOCUMENTER_VITEPRESS_DEPLOY_ABSPATH'),
    },
    optimizeDeps: {
      exclude: ['@nolebase/vitepress-plugin-enhanced-readabilities/client', 'vitepress', '@nolebase/ui'],
    },
    ssr: { noExternal: ['@nolebase/vitepress-plugin-enhanced-readabilities', '@nolebase/ui'] },
  },
  themeConfig: {
    outline: [2, 3],
    nav: [...navTemp.nav, { component: 'VersionPicker' }],
    sidebar: 'REPLACE_ME_DOCUMENTER_VITEPRESS',
    editLink: 'REPLACE_ME_DOCUMENTER_VITEPRESS',
    search: { provider: 'local' },
    socialLinks: [{ icon: 'github', link: 'REPLACE_ME_DOCUMENTER_VITEPRESS' }],
  },
})
