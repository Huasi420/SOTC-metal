# SOTC Metal

[![Build setup](https://img.shields.io/badge/Build-Apple_Silicon-A98C54?style=for-the-badge&logo=apple&logoColor=white)](#developer-setup)
[![Gallery](https://img.shields.io/badge/Gallery-Forbidden_Land-697656?style=for-the-badge)](#gallery)
[![Status](https://img.shields.io/badge/Status-Playtest-3B5148?style=for-the-badge)](#playtest-status)
[![Issues](https://img.shields.io/badge/Report-an_issue-5D4E37?style=for-the-badge&logo=github)](https://github.com/Huasi420/SOTC-metal/issues)

![Wander in the Forbidden Land in a 1080p Metal playtest](docs/media/forbidden-land.jpg)

An experimental Apple Silicon compatibility project for **Shadow of the Colossus**. The x86-64 guest runtime runs under Rosetta and sends GPU work to an ARM64 Metal host.

## Playtest status

| Verified run | Result |
| --- | --- |
| Regular 1080p launcher, December 8 | Peak of **27.71 presented FPS** during gameplay. Zero Metal errors and zero swap growth were recorded. |
| Controlled outdoor turn, December 8 | **30 FPS for 20 consecutive seconds**. The sampled captures retained sky, grass, terrain, and shadows. |
| Shadow and material checks | No abrupt jumps in the sampled shadow sequence. The terrain rectangle was absent from six inspected captures with early fragment tests enabled. |

Performance and graphics still need verification across the full game. Use [Issues](https://github.com/Huasi420/SOTC-metal/issues) to share the scene, launcher preset, and a short log excerpt or screenshot.

## Gallery

![Outdoor turn showing grass, cliffs, and cloud cover](docs/media/outdoor-turn.jpg)

*Screenshots from development playtests. The game and its assets belong to their respective owners.*

## Source layout

- `metal-renderer/` from `8e38af5c1d7a2c4677fe05f2610b7b2fde6e004e` plus the local working changes.
- `sotc-runtime/` from `8d12f37e5a83efefe4430e49a4f5cc320e4d3eed` plus the local working changes.

- `Play SotC Metal.command` and `Test SotC Metal.command` use the shared builder at `tools/metal_playtest_build.py`. The safe frame-lock launcher is an additional local playtest preset.
- `diagnostics/` contains scene, replay, and profiling helpers. Run the route harness from the checkout root.

## Developer setup

Clone with `git clone --recurse-submodules https://github.com/Huasi420/SOTC-metal.git`. The source tree contains the renderer and runtime, but the launchers currently expect a configured local development installation. Use the scripts under `metal-renderer/scripts/macos/` and `sotc-runtime/tools/macos/` for the split host and runtime build steps. On the development Mac, the native build uses Ninja in `tools/native-build/gpu/` and the runtime build expects locally prepared fmt, Zydis, SDL headers and donor frameworks. The regular launcher's local configuration is read from `out/shrine-debug/shrine-verify-regmask-020445/configuration.json`. Point the local setup to separately supplied game content and boot inputs, then use `bash './Play SotC Metal.command' --check`.

The repository includes two playtest screenshots. Retail game files, boot binaries, saves, shader caches, and compiled outputs stay local. Some inherited asset and save based tests require local fixtures.

## Licensing and provenance

The renderer is based on [bloodborne_mac_port](https://github.com/Wooloomooloo2/bloodborne_mac_port) and the runtime on [ShadowOfTheColossus-PC](https://github.com/AjncSystem/ShadowOfTheColossus-PC). Their license files, source notices, and third-party notices govern the corresponding code. The repository root MIT notice does not relicense upstream components.
