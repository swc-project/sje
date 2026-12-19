import { resolve } from 'node:path';
import { defineConfig } from '@rspress/core';

const siteOrigin = 'https://sje.swc.rs';
const repository = 'https://github.com/swc-project/sje';

export default defineConfig({
  root: 'docs',
  title: 'SJE',
  description: 'A JavaScript engine with ahead-of-time compilation, built on SWC Next.',
  siteOrigin,
  head: [
    ({ routePath }) => [
      'link',
      { rel: 'canonical', href: new URL(routePath, siteOrigin).href },
    ],
  ],
  icon: '/logo.svg',
  logo: '/logo.svg',
  logoText: 'SJE',
  globalStyles: resolve('styles.css'),
  themeConfig: {
    nav: [
      { text: 'Guide', link: '/guide/getting-started' },
      { text: 'CLI reference', link: '/cli' },
      { text: 'SWC', link: 'https://swc.rs/' },
    ],
    sidebar: {
      '/': [
        {
          text: 'Guide',
          items: [
            { text: 'Getting started', link: '/guide/getting-started' },
            { text: 'Modules', link: '/guide/modules' },
            { text: 'Compilation', link: '/guide/compilation' },
            { text: 'Compatibility', link: '/guide/compatibility' },
          ],
        },
        { text: 'Reference', items: [{ text: 'CLI reference', link: '/cli' }] },
      ],
    },
    socialLinks: [
      { icon: 'github', mode: 'link', content: repository },
      { icon: 'discord', mode: 'link', content: 'https://discord.com/invite/GnHbXTdZz6' },
    ],
    editLink: { docRepoBaseUrl: `${repository}/edit/main/apps/docs/docs` },
    footer: {
      message: `Part of the <a href="https://swc.rs/">SWC project</a> · <a href="${repository}/blob/main/LICENSE">Apache-2.0 license</a>`,
    },
  },
});
