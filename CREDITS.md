# Credits and Build Lineage

## Upstream foundation

This project is a branch from [larp-frontier](https://git.gtahub.st/cuddlyblanket/larp-frontier) from CuddlyBlanket on Forgejo (not on github, but it is GPL-3.0-or-later). It is specifically on the 0.6 branch and is trying to be compatible with the 0.6 launcher specifically from larp-frontier (`3355eda`). It includes the Xbox Series GDK loader, some host modules, a d3d12 translation layer and a shader compiler.

## Release chain from `larp-frontier` (`3355eda`) to `v0.6.3`

The larp-more-better repository is a set of larp-frontier changes recorded in a series of commits from the base 3355eda commit.

Every tagged release, the full engine source is committed at the root of the repository and the launcher source is at launcher/

The BUILD.txt file is a text file that is included in Windows archived files that details the engine commit and SHA256SUMS.txt is another text file that has checksums of binaries.

| Release | Engine / tag commit | Crates and paths | Recorded changes on top of `larp-frontier` (`3355eda`) |
|---|---|---|---|
| `v0.6.0` | `fe98c7b` | `crates/larp-gpu/`, `crates/larp-shader/`, `crates/larp-hle/`, `launcher/` | Parallel four-packfile `cache-v06` precompilation, 8 to 10 GB VRAM streaming cap with WDDM spill guard, planar and interior mirror constant-binding recovery (`#22`), free core placement on Intel hybrid CPUs (`f10205c`), DLAA mip-bias cap (`#46`, `ea948d4`), submerged-volume column-partition fix (`#90`, `moistman7`), native `5120x2160` ultrawide (`#124`, `33b5dfc`), and standalone Rust Desktop Launcher (`launcher/`) |
| `v0.6.1` | `5d9aea1` | `crates/larp-gpu/`, `crates/larp-ingame-ui/`, `packaging/frontier-launcher/` | Dedicated present-queue and 10-bit HDR10 Quick Side Panel and HUD rendering, wrapping menu navigation, `tree_tessellation_enabled` defaulting to `off` (`030a9dd`), and live presented FPS with active frame generator in the compact HUD (`04952d1`) |
| `v0.6.2` | `47542cc` (`a712fff`) | `crates/larp-shader/`, `crates/larp-ingame-ui/`, `packaging/frontier-launcher/` | Opt-in controller `Start+Select` chord (`a88b126`), live-lane gating and 32-bit tile-flag reads in the four tiled shadow classifiers (`490c1c5`), single-wave shared-memory merge barriers (`4d2ba45`), `LARP_TILED_SHADOWS=stripped` dispatch order (`cfdb762`), and `shader_replace = auto` (`406c3b8`) |
| `v0.6.3` | `5c6340c` (`e605cbd`) | `crates/larp-shader/src/emit/`, `crates/larp-gpu/src/perf_flags.rs`, `launcher/compat/v0.6/` | Zero bundled replacement shaders (`bin\shader-replace\` removed), native `CS_SortRayTiles` (`a1bf269d5b19f025`) and `b1317a69b11072be` radix-sort translation (`c4b86a9`, `64b80db`, verified with `zecadinha` and `skodar`), and conservative default-off `LARP_HEAP_PASS_CLAIM`, `LARP_DEEP_BARRIERS` and `LARP_COPY_BATCH_BARRIERS` across engine and launchers (`e605cbd`) |
| `v0.8.0` | `4f79012` / launcher `f2d40e6` | `crates/`, `apps/`, `launcher/` | Fat-LTO + PGO portable `x86-64-v3` and Zen 5 builds, 2 MB Large Pages (`MIMALLOC_ALLOW_LARGE_OS_PAGES=1` + Win32 LSA helper + UAC split-token detection), VBS/HVCI & Power Saver preflight warnings, NVIDIA Streamline FG (`skodar`), Beer RR raw reflections & varied weather (`Beer`), Vodka shader optimizations & `#4044`/`#4224`/`#4312` fixes (`Vodka`), DualSense USB/Bluetooth PS5 haptics (`dualsense-ps5-compatibility`, `DualSense PS5 Parity`, `SAxense`), NVIDIA foliage flicker (`alfredhermesthethird`), far-lamp `TextureCubeArray` (`#248`/`#129`), Vignette-OFF bilateral-grid fix, DLSS SR idle-release hitch fix, live DLSS mode switch (`#305`, `EmanuelErnesto`), 5K/ultrawide lighting tiles (`#284`, `plt-ops`), PS5 Pro preset (`Feroz`), water disturber order (`#217`, `@Phantom`), Intel XeSS 3.0.2 bundling, and unified `lmb.toml` settings/presets |
| `v0.8.1` | `ec5b73a` / launcher `dae869d` | `crates/`, `apps/`, `launcher/` | Beer RR ray capture after culling and restored water/glass guide layers (`Beer`), Beer RR on in the PS5 Pro and High End PC presets, `D16_S8` depth-bias scaling for headlight shadow ripples (`Beer`), `#4020` mip-streaming repair and complete-texture guard (`Vodka`), 12 GiB+ mip-pressure recovery, MVFG backend, RTX 40-series `3x`-`6x` MFG and RTX 20/30-series external MFG proxy rule, FG Camera Mode with non-16:9 Synced (GPU) fix, `Streamline (Skodar)` label (`skodar`), Sony-only DualSense haptics with Xbox rumble restored, personal `card_budget`, v0.6.3 frosted-glass HUD and 27 advanced F10 rows (RenoDX HDR sliders), and launcher self-contained Large Pages setup, bounded cache carry, DLC reconciliation, strict NVIDIA profile probe, one-click pagefile fix and PS5 Pro preset parity |

## Reproducing a release from source

Building from source is possible but it does require some specific things:
windows 10 or 11 64 bit
Visual studio 2022 build tools with c++ support
The windows sdk
rust 1.98.1. You can pin this version in rust-toolchain.toml file.

It seems that the bin/larp.exe binary is built for x86-64-v3 with the dist Cargo profile and the bin/larp-znver5.exe is built with znver5 and the release-znver5 profile.

This file is used to ensure parity between launcher/compat/v0.6/ and Desktop Launcher settings as well as pinning engine shas.

```powershell
# 1. Verify workspace tests
cargo test --workspace --locked

# 2. Build bin\larp.exe (x86-64-v3 Fat-LTO profile)
$env:RUSTFLAGS = "-C target-cpu=x86-64-v3"
cargo build --profile dist --locked --target x86_64-pc-windows-msvc -p larp

# 3. Build bin\larp-znver5.exe (AMD Zen 5 Fat-LTO profile)
$env:RUSTFLAGS = "-C target-cpu=znver5"
cargo build --profile release-znver5 --locked --target x86_64-pc-windows-msvc -p larp

# 4. Test and build larp-launcher.exe
Set-Location launcher
Remove-Item Env:RUSTFLAGS -ErrorAction SilentlyContinue
cargo test --locked --release
cargo build --locked --release --target x86_64-pc-windows-msvc -p larp-launcher
```

## Ultrawide and neural rendering additions

- Ultrawide camera, field of view, canvas and loading art: adapted from [outcome/VI-Ultrawide](https://github.com/outcome/VI-Ultrawide) (`b97f616`), with the 32:9 field of view fix by Selene0623 (`c1e5a4f`). MIT, notice below.
- openNR model ownership, caller and Direct3D 12 ABI: adapted from `larpcity/larp#3157` (`31cad6e`) by @Git-Uzair and @morphberry.
- Neural rendering at presentation: adapted from the Vodka 0.8.1 implementation.

No NVIDIA or openNR library is part of this source.

```text
MIT License

Copyright (c) 2026 PicaroDL

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Third-party notices

See [`LICENSE`](LICENSE) for the `GPL-3.0-or-later` license text and [`packaging/frontier-launcher/THIRD-PARTY.txt`](packaging/frontier-launcher/THIRD-PARTY.txt) for unmodified redistributable runtime libraries, statically linked open-source libraries (`libdeflate` 1.27 under `MIT`, `libopus` 1.5.2 under `BSD-3-Clause`) and `RenoDX` (`MIT`, Carlos Lopez / `clshortfuse` and contributors).
