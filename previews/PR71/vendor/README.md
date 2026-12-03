# Vendored Vega / Vega-Lite / Vega-Embed builds

Exact-pinned browser builds served by `vega_head(; source=:vendor|:inline)`
and `to_html(...; source=:inline)` so AoV plots render with no CDN access.
`:cdn` (the default) serves these same builds from jsDelivr with
subresource-integrity hashes; the three modes render identical output.

| File              | Package    | Version | sha256                                                           |
|-------------------|------------|---------|------------------------------------------------------------------|
| vega.min.js       | vega       | 6.4.0   | 8f6a3587cf8d4f42c7e08120e3eb05d067e746d554e39d2dcf52acc0bd5ba28f |
| vega-lite.min.js  | vega-lite  | 6.5.0   | 4611fc8f25a0331b39a581f6b9ff6ed9c9c99fd742f3ad1e502e5c10ede321c9 |
| vega-embed.min.js | vega-embed | 7.4.0   | ce2af3455101e8c854181c62547064904b4c1f2ad5350c1dee9d7aff8119c4de |

Vega and Vega-Embed provenance: `https://cdn.jsdelivr.net/npm/<pkg>@<version>/build/<file>`,
byte-identical to their bare npm URLs at these versions (verified 2026-12-02).

Vega-Lite is built from the maintained continuous-legend repair in
`nsiccha/vega-lite`, source commit `0878c99f5afba15e10b1a34ae1109273a5acfa0a`
(upstream main `2e892a15c227f72022c2d7c04135e375a1bdae04`, version 6.5.0).
The distribution commit is `432ea246b36a77161ee5bc351c129014abe6ea79`;
its `build/vega-lite.min.js` is served by the commit-pinned jsDelivr GitHub URL
in `src/js_runtime.jl`. Reproduce with Node 24.21.0 / npm 11.19.0:
`npm ci --no-audit --no-fund`, then `npm run build`. The source repair retains
continuous fill/stroke legends, keeps a disabled channel from hiding another
channel's guide, and merges identical explicit continuous paint scales.
The source branch is `nn/continuous-paint-legends`; the distribution branch is
`aov/continuous-paint-legends`.

Bytes are stored pristine, including trailing `sourceMappingURL` comments
(a missing `.map` fails silently in devtools; no runtime effect).

Update recipe (bump the trio):

1. Download the three `build/*.min.js` files at the new versions and confirm
   each is byte-identical to its bare-URL form.
2. Replace the files here; update the table above.
3. Update `VEGA_VERSION` / `VEGALITE_VERSION` / `VEGA_EMBED_VERSION`, the
   Vega-Lite source/distribution pins and CDN URL, and the
   `*_SRI` (sha384) constants in `src/js_runtime.jl`.
4. Update the sha256 lock in `test/items.jl` ("vendored vega trio" testitem).
5. Re-check the closing tags `source=:inline` rewrites ("inline script bodies
   never spell a closing tag" testitem): every `</script`, `</style`,
   `</head`, `</body` and `</html` in the new builds must sit in a string,
   template literal, regex or comment (never `String.raw`), where `<\/` reads
   the same. 7.4.0's vega-embed has three, in its source-view page template.

## Static export compiler

`vsave` selects Vega-Lite 6.5.0 in the maintained
[vl-convert release `aov-legend-4cb4469b5768`](https://github.com/nsiccha/vl-convert/releases/tag/aov-legend-4cb4469b5768).
Its source commit is `4cb4469b5768bca3daee993e724fc7946d14f79e`, based on
upstream `aceea6d5d46b9aeacf3ee824ae2d53a6fd9f9e56` (2.0.0-rc7).
The embedded compiler is built from the same Vega-Lite source commit
`0878c99f5afba15e10b1a34ae1109273a5acfa0a` as the browser bundle above.
The fork's `vl-convert-vendor/LEGEND-PATCH.md` records the build procedure.

The [native build run](https://github.com/nsiccha/vl-convert/actions/runs/46995967466)
tested each platform before publishing these archives. Each archive contains
`bin/aov-build.json` with source/compiler commits, platform, Rust version and
the executable's SHA-256. Downloaded archives, metadata and executable hashes
were verified on 2026-12-03 against the release's `SHA256SUMS`:

| Archive | SHA-256 |
| --- | --- |
| `vl-convert_linux-64.zip` | `d5170b27ae2c6b888d16ab840dfed23abe94a03f673d6a38af0b3b9522053365` |
| `vl-convert_osx-arm64.zip` | `83ddd508134bc30971e29e5bbb2239625ff15c9223cd5bb5f07627a223253f7e` |
| `vl-convert_win-64.zip` | `ef1ee92ce40b6316f26de1ef9f1ead9938886028951bf4f9d510ba018152c765` |

`.github/workflows/test.yml` pins these URLs and checksums for AoV's test matrix.
When replacing this release, verify its compiler matches the browser repair,
check rendered static exports, and update the CI pins and this provenance together.

## Number and time locales

`locales/d3-format/{de-DE,en-US}.json` and
`locales/d3-time-format/{de-DE,en-US}.json` are the unmodified locale files from
[d3-format v3.1.3](https://github.com/d3/d3-format/tree/v3.1.3/locale) and
[d3-time-format v4.1.1](https://github.com/d3/d3-time-format/tree/v4.1.1/locale).
Each directory includes that release's ISC license. `locale_config` reads
these bundled files; it does not fetch data at runtime. The byte hashes in
`test/locales.jl` pin their provenance. To update, fetch the locale files and
licenses from the new tags, then update the hashes and check rendered formats.

## Inline elements and closing tags

Inlined bytes are written through `_inline_text` (`src/AlgebraOfVega.jl`):
`</` before `script`, `style`, `head`, `body` or `html` becomes `<\/`. The
first two would end the element early; the document-level three are what
text-substituting proxies key on (nginx `sub_filter '</head>' …` with
`sub_filter_once off`, injected analytics/livereload snippets), and such a
filter rewrites every occurrence, including one inside a script. The vendored
builds stay pristine; only their inline copy differs, at those sites.

## AoV's own runtime and stylesheet

`aov-runtime.js` (the `window.AoV.*` browser runtime) and `aov.css` (the head
stylesheet) are AoV's own sources, not vendored third-party builds: edit them
here directly. They are the single source of both forms `vega_head` emits —
inlined by default (`vega_runtime()` returns the runtime inline), and loaded
by URL under `vega_head(source=:vendor, runtime=:linked)`, so a page carries a
few hundred bytes of tags instead of ~96 KB the browser can cache.

Every `source=:vendor` URL — the trio and, when linked, these two — is
`<base>/<file>?v=<first 16 hex of the file's sha256>`, so the bytes behind one
URL never change and an app may serve this directory with
`Cache-Control: public, max-age=31536000, immutable`. Both files are inlined
by default, byte for byte, so neither may spell a closing `script` / `style` /
`head` / `body` / `html` tag — write `<\/` in string literals (asserted in
`test/items.jl`, "vega script source modes"); they are not hash-locked.
