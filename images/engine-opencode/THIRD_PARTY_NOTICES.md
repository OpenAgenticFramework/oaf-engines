# Third-party notices — `oaf-engines-opencode`

This image carries one third-party program, **opencode**, and that program statically links
components under the **LGPL-2** and **LGPL-2.1**. All are recorded here, with the upstream URLs each statement was
checked against. The image ships this file at `/opt/oaf/THIRD_PARTY_NOTICES.md`, and the image's
`org.opencontainers.image.licenses` label names the licences in it.

Everything below was checked against upstream on **12 December 2026**. Nothing here is inferred
from a package name: each line names where it was read.

## opencode

| | |
|---|---|
| Version in this image | `1.19.6` |
| Package | <https://www.npmjs.com/package/opencode-ai> (`opencode-ai@1.19.6`), platform build `opencode-linux-x64-baseline@1.19.6` |
| Licence | **MIT** |
| Licence text | <https://raw.githubusercontent.com/anomalyco/opencode/v1.19.6/LICENSE> — "MIT License / Copyright (c) 2025 opencode" |
| Source | <https://github.com/anomalyco/opencode> (tag `v1.19.6`). `https://github.com/sst/opencode` is the repository's former name and redirects there. |
| Upstream notice file | none: the repository has no `NOTICE` (checked at `v1.19.6` and on `dev`) |

The MIT licence permits redistribution with its notice, which is why this image is **public** and
can be pulled with no credential, unlike `oaf-engines-engine-a` (decision D4).

The binary in this image is the **unmodified** artifact upstream publishes to npm for
linux/amd64. The baseline build is the one chosen deliberately: it does not require AVX2, so the
image runs on any x86-64 host, and a release pins it by digest.

## JavaScriptCore and WebKit, inside opencode's binary (LGPL-2)

opencode's CLI is compiled into a single executable with **Bun** (upstream's build script calls
`Bun.build({ compile: … })`: <https://github.com/anomalyco/opencode/blob/v1.19.6/packages/cli/script/build.ts>).
The binary in this image reports `bun-v1.4.4` and contains JavaScriptCore and WebKit symbols, so
that component is **statically linked into it**.

Bun's own licence states the obligation (<https://github.com/oven-sh/bun/blob/main/LICENSE.md>):

> Bun itself is MIT-licensed. […] Bun statically links JavaScriptCore (and WebKit) which is LGPL-2
> licensed. […] WebCore files from WebKit are also licensed under LGPL2.

**Where the source of that component is.** Bun's licence points at the patched WebKit it links:

- <https://github.com/oven-sh/WebKit> — the JavaScriptCore/WebKit source Bun builds
- <https://github.com/oven-sh/bun> — Bun itself, including `WEBKIT_VERSION`, the revision of the
  above that a given Bun release was built from (`scripts/build/deps/webkit.ts`)

**How a recipient can replace it.** The LGPL-2 requires that whoever receives this binary can
modify the library and relink. They can, and no part of this image stands in the way:

1. opencode's source is public (above) and its build is `bun build --compile`.
2. Bun's source is public, and its licence gives the steps for building it against another
   JavaScriptCore: clone `oven-sh/WebKit` into `vendor/WebKit`, check out the revision in
   `WEBKIT_VERSION`, and rebuild Bun.
3. Rebuilding opencode with that Bun produces a binary with the modified library in place of this
   one. An image that uses it is this one with a `COPY` over `/usr/local/bin/opencode`.

## TinyCC, inside opencode's binary (LGPL-2.1)

The same Bun page lists **TinyCC** among the libraries Bun statically links, under the **LGPL v2.1**.
Its source is <https://github.com/TinyCC/tinycc>, the copy Bun builds is <https://github.com/oven-sh/tinycc>,
and it is replaced the same way: rebuild Bun with the modified library, then opencode with that Bun.

Bun's page also lists the permissively licensed libraries it links (MIT, BSD, Apache-2.0, zlib and
others) with the licence of each.

## Licence texts

The full texts are in the image beside this file, in `/opt/oaf/licenses/`:

| file | licence | for |
|---|---|---|
| `opencode-MIT.txt` | MIT, copied from opencode `v1.19.6` | opencode |
| `LGPL-2.0.txt` | GNU Library General Public License 2 | JavaScriptCore and WebKit |
| `LGPL-2.1.txt` | GNU Lesser General Public License 2.1 | TinyCC |

Nothing in this image is linked against the LGPL component itself: the platform's own code is
Python (Apache-2.0) and talks to opencode as a **separate program**, over its command line, its
stdout and a local tool-server socket.

## The platform's own code

`oaf-engines` and the rest of OpenAgenticFramework are Apache-2.0 (`LICENSE`, `NOTICE`). The Python
dependencies installed into this image are checked against the organisation's licence allowlist on
every push (`.github/workflows/licences.yml`, `scripts/licences/allowlist.txt`); that check covers
the Python runtime set and not this file's two entries, which is why they are recorded here by hand.
