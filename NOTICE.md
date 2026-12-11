# Notice

Lenore — a Vulkan rendering engine in Zig.
Copyright (c) 2026 The Lenore Engine Authors, listed in `AUTHORS`.
Licensed under BSD-3-Clause; see `LICENSE`.

Named after Bürger's ballad *Lenore* (1773) by way of Poe's raven.

## Provenance

Lenore is written with controlled AI assistance. Coding assistants (Claude,
Codex) draft code; they do not decide it.

What the maintainer does, and the assistants do not:

- the architecture, the module boundaries and the rules each module is held to;
- every design decision. An open question is left in the code as a `DECIDE:`
  marker at the line it concerns, and only the maintainer closes it;
- review of every change as a diff before it is committed, rewriting what the
  maintainer disagrees with;
- every commit. No assistant has commit or push access to any repository of
  the project.

Assistants also work on the things around the code: specifications, review,
documentation and build tooling.

This is stated because it bears on the licence. Material produced without human
authorship is not protected by copyright in the United States: *Thaler v.
Perlmutter* (D.C. Cir. 2025) held human authorship to be a statutory
requirement, and the Copyright Office's report *Copyright and Artificial
Intelligence, Part 2* (January 2025) protects the human selection, arrangement
and modification of generated material but not the generated material as such.
How far that reaches in a given file depends on the human contribution to it,
and other jurisdictions answer differently. The project claims copyright in what
the law gives it and no more; `LICENSE` grants what that copyright covers, and
whatever lies outside it is free to use anyway.

## Trademark

"Lenore" as the name of this project is not licensed by `LICENSE`, which covers
copyright only. BSD-3-Clause clause 3 already forbids using the copyright
holder's name to endorse or promote derived products; forks are welcome and are
asked to carry their own name.

## Intended relicensing

The project is expected to move to Apache-2.0 after v2/v3, for its explicit
patent grant and its well-defined `NOTICE` mechanism. Contributions are accepted
on terms that keep this possible — see `CONTRIBUTING.md`. Releases made before
that point remain available under BSD-3-Clause; nothing is withdrawn.

## Third-party dependencies

Dependencies keep their own licences. Their terms are not affected by this file.

| Dependency | Licence | Used for |
|---|---|---|
| vulkan-zig | MIT, © Robin Voetter | Vulkan bindings generated from `vk.xml` |
| zmath (zig-gamedev) | MIT, © 2021 Michal Ziulek, © 2024 zig-gamedev contributors | SIMD math |
| zignal | MIT, © 2024–2026 B Factory Inc, © Zignal Contributors | PNG and JPEG decoding of source images |
| FreeType 2.14.3 | FreeType Licence, chosen over GPLv2 | glyph rasterisation, in `lenore-text` |
| HarfBuzz 14.3.0 | "Old MIT", as its `COPYING` calls it | text shaping, in `lenore-text` |
| bc7enc, Richard Geldreich, Jr. | MIT or public domain | BC7 encoding, vendored in `lenore-ktx` |
| meshoptimizer 1.3 | MIT, © 2016–2026 Arseny Kapoulkine | mesh simplification for levels of detail, in `lenore-gltf` |
| AMD FidelityFX SDK v1.1.4 | MIT, © Advanced Micro Devices, Inc. | FSR 3.1 upscaling, in `lenore-fsr`, built only with `-Dfsr` |

vulkan-zig and zmath are fetched from forks under `lenore-engine`, each one
commit over the upstream revision it pins, which builds it on Zig 0.17.0;
licence and copyright are upstream's. The rest are fetched as released, except bc7enc,
which `lenore-ktx` vendors unmodified. `lenore-text/NOTICE.md` and
`lenore-ktx/NOTICE.md` carry the detail for the code those modules compile.

The MIT-style licences ask that the copyright and permission notices travel with
copies and substantial portions; each fetched package carries its `LICENSE` and
this table names them. None of them imposes a term BSD-3-Clause does not already
accept, and none constrains the intended move to Apache-2.0.

The FreeType Licence asks a program that uses FreeType to say so in its
documentation, and a build of this engine compiles it:

> Portions of this software are copyright © 2026 The FreeType Project
> (https://freetype.org). All rights reserved.

The Vulkan registry (`lenore-gpu/vk/vk.xml`) is published by The Khronos Group
under Apache-2.0 OR MIT, as its own header states.

Bend Studio screen-space shadows: Copyright 2023 Sony Interactive Entertainment.
`assets/shaders/include/bend_sss.slang` and `assets/shaders/screen_shadow.slang`
are ports to Slang with Lenore resource bindings and bounded output writes.
Licensed under Apache-2.0; see `LICENSE-APACHE-2.0`. The host dispatch builder
in `lenore-scene` carries the same notice and licence in that module.

Sky and atmosphere: Copyright (c) 2020 Epic Games, Inc., UnrealEngineSkyAtmosphere,
MIT. `assets/shaders/include/atmosphere.slang` and the host side in `lenore-scene`
are ports of it, and each carries the licence text.
