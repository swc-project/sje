# SJE documentation

[Rspress](https://rspress.rs/) builds the static site for [sje.swc.rs](https://sje.swc.rs/).

Use Node.js 24 and npm. Run these commands from `apps/docs`.

```sh
npm ci
npm run dev
```

Run `npm run build` to generate `doc_build/`. Run `npm run preview` to serve that build locally.

## Cloudflare Pages

Connect `swc-project/sje` to Cloudflare Pages with the following [build settings](https://developers.cloudflare.com/pages/configuration/build-configuration/).

| Setting | Value |
| --- | --- |
| Production branch | `main` |
| Framework preset | None |
| Root directory | `apps/docs` |
| Build command | `npm run build` |
| Build output directory | `doc_build` |

Add `sje.swc.rs` under **Custom domains** in the Pages project. Follow the [Cloudflare DNS instructions](https://developers.cloudflare.com/pages/configuration/custom-domains/) to activate the subdomain.
