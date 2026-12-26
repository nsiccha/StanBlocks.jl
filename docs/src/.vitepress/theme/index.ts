import { h } from 'vue'
import DefaultTheme from 'vitepress/theme'
import type { Theme } from 'vitepress'
import {
  NolebaseEnhancedReadabilitiesMenu,
  NolebaseEnhancedReadabilitiesScreenMenu,
} from '@nolebase/vitepress-plugin-enhanced-readabilities/client'
import { enhanceAppWithTabs } from 'vitepress-plugin-tabs/client'
import '@nolebase/vitepress-plugin-enhanced-readabilities/client/style.css'
import 'virtual:mathjax-styles.css'
import VersionPicker from '../../components/VersionPicker.vue'
import { setupVegaFigures } from './docsfits-figure' // copied by docs/make.jl
import './style.css'
import './docstrings.css'

export default {
  extends: DefaultTheme,
  Layout() {
    return h(DefaultTheme.Layout, null, {
      'nav-bar-content-after': () => h(NolebaseEnhancedReadabilitiesMenu),
      'nav-screen-content-after': () => h(NolebaseEnhancedReadabilitiesScreenMenu),
    })
  },
  enhanceApp({ app, router }) {
    enhanceAppWithTabs(app)
    setupVegaFigures(router)
    app.component('VersionPicker', VersionPicker)
  },
} satisfies Theme
