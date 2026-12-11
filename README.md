# Lenore

On an integrated GPU the processor and the graphics core are one chip. They share one memory bus and one power budget, so a copy the CPU makes is bandwidth the GPU does not get, and a wakeup the CPU spends is heat the GPU cannot. Most engines are designed for a discrete card and scaled down to this case. Lenore starts from it. It is a Vulkan 1.3 engine in Zig 0.17, built for integrated GPUs first, with RADV on an RDNA3 iGPU as the reference target and energy as the first priority, ahead of peak frame rate.

Linux on Wayland is the supported platform. A Win32 backend is in progress: on Windows the engine already draws, under validation, and plays audio through WASAPI.

![A Schwarzschild black hole with its accretion disk, rendered by the blackhole example](docs/blackhole.webp)

*[`examples/blackhole`](examples/blackhole/main.zig): light bent around a Schwarzschild black hole, integrated per pixel in one fullscreen draw, 160 steps a ray, with the engine's bloom and tone mapping after it. 43 fps at 2561×1601 on the Radeon 780M, an integrated GPU.*

This repository is the engine and the umbrella over its modules. Each module is a repository of its own and builds and tests from its own directory. What that buys is covered [below](#modules-as-a-build-fact).

---

## One application

An application is a window, a level and a tuple of components. A component is a plain value that names the points in the frame it wants to be called at:

```zig
const Quit = struct {
    pub const hooks: lenore.Hooks(Quit) = .{ .event = event };

    fn event(_: *Quit, engine: *lenore.Engine, input: platform.Event, ui_consumed: bool) !void {
        if (ui_consumed) return;
        switch (input.payload) {
            .key => |key| if (key.action == .press and key.physical == .escape) engine.requestExit(),
            else => {},
        }
    }
};
```

There is no base type, no registration and no virtual dispatch. `Hooks(Quit)` is resolved at compile time: a misspelt hook, a wrong signature or a missing `hooks` declaration is a compile error at the component, and a hook a component does not name costs nothing at run time.

The rest of the application is setup and one call:

```zig
var engine: lenore.Engine = undefined;
try engine.init(gpa, .{
    .title = "minimal",
    .frame_capacity = capacity,
    .material_capacity = @intCast(@max(model.materials.len, 1)),
});
defer engine.deinit();

var level = try lenore.Level.init(gpa, engine.deps(), &model, .{ .capacity = capacity });
defer level.deinit(&engine.textures);
try engine.install(&level, &model);

var orbit: lenore.OrbitCamera = .{};
var report: lenore.FrameLog = .{};
var quit: Quit = .{};
try engine.run(&level, .{ &orbit, &report, &quit });
```

`run` draws frames until the window closes or a component calls `engine.requestExit()`. The engine's own camera and frame report are components like any other, so an application replaces them by leaving them out of the tuple. The whole program, with the model loaded and one light set, is [`examples/minimal/main.zig`](examples/minimal/main.zig), about a hundred lines. Every other example has its shape and adds what it demonstrates.

---

## Where a component enters the frame

At each point the components are called in tuple order.

| Hook | When |
| --- | --- |
| `ui_regions` | before the frame's events are routed; registers every interactive area, draws nothing |
| `event` | each input event, with whether the UI took it *this* frame, not the previous one |
| `resize` | after the swapchain and the render targets follow the surface |
| `update` | the frame's simulation; the look, the lights and the camera are read after it |
| `compute` | before any rendering opens |
| `record` | inside the main pass, after the scene |
| `depth` | after the main pass, with its depth readable by compute; dispatches only |
| `glaze` | frame-zero renderer only: drawn into the layer composed over the picture |
| `ui_draw` | builds the overlay drawn over the finished picture, in display colour |

Regions are registered before events are routed, so a click is routed against geometry that belongs to the frame it lands in. An immediate-mode UI that routes against last frame's layout answers one frame late, and it is exactly the frame the user notices.

---

## Lifetimes

Ownership follows creation order, and `defer` unwinds it:

- `run` returns with the device drained, whether it returned normally or with an error. Device resources an application owns may be destroyed as soon as it returns.
- Declare the engine, then the level, then the application's own device resources, so each is destroyed before what it was made from.
- A level is never replaced inside a hook. Call `engine.requestExit()`, then `engine.unload(&level)`, build and install the next one, and `run` again.
- Set `engine.look.lights` before `install`, which fits the sun's shadow to that block. The look is read once per frame, after `update`.

Capacities are declared up front. `frame_capacity` and `material_capacity` size what a level may hold, and the tables behind them are allocated once, at `init`.

---

## Modules as a build fact

| Module | Owns |
| --- | --- |
| [`lenore-gpu`](lenore-gpu) | everything that talks to Vulkan: device, swapchain, GPU resources, descriptor layouts, the renderer and its passes |
| [`lenore-scene`](lenore-scene) | CPU-side scene state and the per-frame math over it: camera, transforms, culling, picking, shadow fit, light descriptions, exposure |
| [`lenore-resources`](lenore-resources) | the neutral vocabulary two modules share without naming each other: interchange vertex, bounds, material description, sampler configuration, skeletons, clips, the 2D draw list |
| [`lenore-platform`](lenore-platform) | window, input, clock, audio output and system font lookup, on native Wayland, with Win32 in progress; no graphics API |
| [`lenore-imui`](lenore-imui) | immediate-mode UI: regions, event routing, drawing into the `lenore-resources` draw list |
| [`lenore-gltf`](lenore-gltf) | glTF 2.0 parsing into `lenore-resources` values; no device |
| [`lenore-text`](lenore-text) | text shaping and glyph rasterisation over FreeType and HarfBuzz |
| [`lenore-ktx`](lenore-ktx) | BC7 compression and the KTX2 container; bytes in, bytes out |
| [`lenore-audio`](lenore-audio) | DSP primitives and the clip mixer, with WAV reading; the engine wires it to the platform's audio output |
| [`lenore-fps`](lenore-fps) | first-person genre module: gait, the carried view and weapon handling, driven by the caller's delta and tested without a device |
| [`lenore-fsr`](lenore-fsr) | AMD FSR 3.1 temporal upscaling over `lenore-gpu`, built only with `-Dfsr` |

A module boundary that holds only by convention erodes the first time crossing it is convenient. Here every module is its own repository and builds and tests from its own directory, with no umbrella around it, so a dependency that is not declared in its `build.zig.zon` does not compile. `lenore-resources` is the vocabulary the others share. Beyond it, the only module that names a sibling is `lenore-gpu`, which makes the Vulkan surface from `lenore-platform`'s native handles. The genre module `lenore-fps` is not imported by the engine at all; it is re-exported to applications.

What goes into `lenore-gpu` is decided by one question: *would a second backend rewrite this line for line?* If it would, the line belongs there; if not, it belongs in `lenore-scene` or `lenore-resources`. No second backend is planned. The question is a boundary rule, and it keeps backend-independent work written once.

Code that needs a device cannot run in a module's test suite, and code that nothing calls is never compiled by Zig. A device module therefore keeps a `tests/reach.zig` that names its device-bound surface, so that `zig build test` compiles every public body even where it cannot run it.

The engine itself (`src/`) owns composition and policy: the frame loop, pacing, lifetimes, the world and levels, fonts and the overlay host, and time policy over the platform's clock.

---

## Quick start

Needs Zig 0.17.1 and `slangc` on `PATH`; the shaders in `assets/shaders/` are written in Slang and compiled by the build. A program links `libwayland-client` and `libxkbcommon`, and opens `libvulkan.so.1` and `libfontconfig.so.1` when it starts, and `libpipewire-0.3.so.0` when it opens audio output. It needs a Vulkan 1.3 driver; without fontconfig it runs with no system font and no interface text. On Windows it opens `vulkan-1.dll` and links only system libraries.

```sh
git clone --recursive <this repository>
zig build examples                       # every example
zig build run-minimal -- model.glb       # the program above
zig build test                           # the engine's suite and the editor's
zig build run-editor
cd lenore-gpu && zig build test          # a module, from its own directory
```

The shipping configuration is `--release=fast`. To build without network, lay the packages out in a directory and pass `--system <dir>`. On a host where Zig cannot find the C runtime start files (a musl distribution without GCC's `crtbegin*.o`), point `ZIG_LIBC` at a libc file.

---

## Examples

| Example | What it demonstrates |
| --- | --- |
| `minimal` | the program under [One application](#one-application): a model, one light, the orbit camera, escape to quit |
| `platform_window` | `lenore-platform` alone: a window and its events, no device |
| `gpu_core` | `lenore-gpu` alone: device memory and the staging pool under a load larger than the pool |
| `ui_panel` | the overlay on the device, with no scene |
| `ui_scene` | a widget panel over a model |
| `ui_code_editor` | a text-editing area with shaping, scrolling and shortcuts |
| `blackhole` | a fullscreen effect recorded inside the main pass, tuned from a settings panel |
| `audio_tone` | `lenore-platform` alone: a 440 Hz tone rendered straight into the audio output's callback |
| `audio_clips` | `lenore-audio`: one clip played as five panned voices through the mixer |
| `corpus_walker` | a viewer over a directory of glTF assets |
| `validation_app` | each rendering stage's host-side answer printed beside what the device was told, for a model |
| `atmosphere_check` | the device's sky against the host's reference, texel by texel; exits with an error past tolerance |

Run any of them with `zig build run-<name>`. Those that take a file say so when started without one.

---

## Options worth knowing

| Option | Effect |
| --- | --- |
| `frame_capacity`, `material_capacity` | what a level may hold; allocated once, at `init` |
| `interface_font = .{ .points = 14 }` | opens the host's sans-serif into `engine.interface_font`, null when the host has none |
| `render_scale` | rasterizes the scene below the window's size |
| `pixel_art` | whole-pixel enlargement of a low-resolution picture, by nearest texel |
| `scene_shading`, `background_shader`, `post_shader` | replace the engine's own shading |
| `gpu_timing`, `metering` | per-pass timings and the frame's light |

The cameras are components (`lenore.OrbitCamera`, `lenore.FlyCamera`) built on blocks a custom controller can use directly (`lenore.MouseLook`, `lenore.MoveKeys`).

Debug tools are under `lenore.debug`, driven from an application's own UI hooks: a console, an overlay with a frame graph, a page of coloured text over the scene, a settings panel whose rows one `fill` function writes for both UI passes, a report of the machine, and `FrameLog`. `examples/blackhole` uses the panel and the page.

---

## Licence

BSD-3-Clause; see [`LICENSE`](LICENSE). [`NOTICE.md`](NOTICE.md) lists third-party code and how the project uses AI assistance; [`CONTRIBUTING.md`](CONTRIBUTING.md) is the terms for contributions.
