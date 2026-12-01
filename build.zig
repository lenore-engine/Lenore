const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const platform = b.dependency("lenore_platform", .{ .target = target, .optimize = optimize });
    const platform_import: std.Build.Module.Import = .{ .name = "lenore-platform", .module = platform.module("lenore-platform") };
    // Forwarded rather than defaulted here: the option belongs to the module
    // that creates the pipelines, and an umbrella that swallowed it would leave
    // `-Dshader-stats` accepted and ignored.
    const shader_stats = b.option(
        bool,
        "shader-stats",
        "Create pipelines so their compiled statistics can be read back",
    ) orelse false;
    const gpu = b.dependency("lenore_gpu", .{
        .target = target,
        .optimize = optimize,
        .@"shader-stats" = shader_stats,
    });
    const gpu_import: std.Build.Module.Import = .{ .name = "lenore-gpu", .module = gpu.module("lenore-gpu") };
    // AMD FSR 3.1 as the temporal pass's alternative filler. Off unless asked
    // for: on the 780M at 2560x1600 it costs 3.5-5.5 ms against the resolve's
    // 1.2-1.9 and looks about the same, and it brings a C++ host, sixteen slangc compiles and a 430 MB package.
    // Lazy, so a build without it needs none of that, the package included.
    const fsr_enabled = b.option(bool, "fsr", "Build AMD FSR 3.1 as an alternative temporal upscaler") orelse false;
    const engine_options = b.addOptions();
    engine_options.addOption(bool, "fsr", fsr_enabled);
    // The converter is an application's tool and not the engine's: nothing in
    // `src/` imports it. What the engine gained for it is the ability to upload
    // a KTX2 image it is handed, which is format support rather than policy.
    const ktx = b.dependency("lenore_ktx", .{ .target = target, .optimize = optimize });
    const ktx_import: std.Build.Module.Import = .{ .name = "lenore-ktx", .module = ktx.module("lenore-ktx") };
    const audio = b.dependency("lenore_audio", .{ .target = target, .optimize = optimize });
    const audio_import: std.Build.Module.Import = .{ .name = "lenore-audio", .module = audio.module("lenore-audio") };
    // A genre module: first-person movement and weapon handling. Nothing in
    // `src/` imports it; it is here to be re-exported to the games and the
    // examples, like the converter above.
    const fps = b.dependency("lenore_fps", .{ .target = target, .optimize = optimize });
    const fps_import: std.Build.Module.Import = .{ .name = "lenore-fps", .module = fps.module("lenore-fps") };
    const gltf = b.dependency("lenore_gltf", .{ .target = target, .optimize = optimize });
    const gltf_import: std.Build.Module.Import = .{ .name = "lenore-gltf", .module = gltf.module("lenore-gltf") };
    const resources = b.dependency("lenore_resources", .{ .target = target, .optimize = optimize });
    const resources_import: std.Build.Module.Import = .{ .name = "lenore-resources", .module = resources.module("lenore-resources") };
    const imui = b.dependency("lenore_imui", .{ .target = target, .optimize = optimize });
    const imui_import: std.Build.Module.Import = .{ .name = "lenore-imui", .module = imui.module("lenore-imui") };
    const scene = b.dependency("lenore_scene", .{ .target = target, .optimize = optimize });
    const scene_import: std.Build.Module.Import = .{ .name = "lenore-scene", .module = scene.module("lenore-scene") };
    const text = b.dependency("lenore_text", .{ .target = target, .optimize = optimize });
    const text_import: std.Build.Module.Import = .{ .name = "lenore-text", .module = text.module("lenore-text") };
    const zignal_import: std.Build.Module.Import = .{
        .name = "zignal",
        .module = b.dependency("zignal", .{ .target = target, .optimize = optimize }).module("zignal"),
    };
    // The engine composes the modules and does its own maths over what they
    // return, so it names zmath directly rather than through one of them.
    const zmath_import: std.Build.Module.Import = .{
        .name = "zmath",
        .module = b.dependency("zmath", .{}).module("root"),
    };

    // The engine is a module and not only an executable root. Two things follow
    // from that and neither is available without it: an example can consume the
    // composition instead of reassembling it, and a test binary can be built
    // against the engine's own surface. Until there is a consumer the compiler
    // reaches, src/ is analysed only as far as one executable's `main` calls,
    // which is the weakest of the three thresholds a green build can mean.
    const engine = b.addModule("lenore", .{
        .root_source_file = b.path("src/root.zig"),
        .imports = &.{
            .{ .name = "build_options", .module = engine_options.createModule() },
            audio_import,
            gltf_import,
            gpu_import,
            platform_import,
            imui_import,
            resources_import,
            scene_import,
            text_import,
            zignal_import,
            zmath_import,
        },
        .target = target,
        .optimize = optimize,
    });
    // A game's own style: its files are found ahead of the engine's
    // `assets/shaders/style/` by the frame's shaders that include them by name,
    // so the game changes how the frame looks without a line of the engine.
    const style = b.option(std.Build.LazyPath, "style", "A directory of the game's style files, found ahead of the engine's");
    // Kept where `addGameShaders` finds it, so a game's own shaders search the
    // style its frame is drawn with without the game naming it twice.
    if (style) |directory| b.addNamedLazyPath("style", directory);
    // The game's application row ranges as Slang, `ApplicationRows(...).slang`,
    // written to `application_rows.slang` where the frame's shaders and the
    // game's own find it, so a shader names a range rather than an index.
    if (b.option([]const u8, "application-rows", "The game's ApplicationRows declaration as Slang")) |source| {
        const generated = b.addWriteFiles();
        _ = generated.add("application_rows.slang", source);
        b.addNamedLazyPath("application-rows", generated.getDirectory());
    }
    const include_path = shaderIncludePath(b, b.path("assets/shaders"), style, b.named_lazy_paths.get("application-rows"));
    addShaders(b, engine, "assets/shaders", include_path);
    // Given the same arguments as `lenore_gpu` above, so both resolve one
    // `lenore-gpu` and the upscaler's types are the engine's.
    if (fsr_enabled) {
        if (b.lazyDependency("lenore_fsr", .{
            .target = target,
            .optimize = optimize,
            .@"shader-stats" = shader_stats,
        })) |fsr| engine.addImport("lenore-fsr", fsr.module("lenore-fsr"));
    }

    // The engine's public API is written in the siblings' types, so anything
    // consuming `lenore` from outside this repository imports them too. They are
    // re-exported here rather than declared again by the consumer, because two
    // instances of one package compiled into a single binary is an error: the
    // compiler reports the same file existing in `lenore-gpu` and `lenore-gpu0`.
    //
    // `addModule` is exactly this put, so nothing here is a private mechanism;
    // what it adds is that the module already exists and must not be recreated.
    for ([_]std.Build.Module.Import{
        audio_import,
        fps_import,
        gltf_import,
        gpu_import,
        imui_import,
        ktx_import,
        platform_import,
        resources_import,
        scene_import,
        text_import,
        zignal_import,
        zmath_import,
    }) |shared| {
        b.modules.put(b.graph.arena, b.dupe(shared.name), shared.module) catch @panic("OOM");
    }

    const engine_import: std.Build.Module.Import = .{ .name = "lenore", .module = engine };

    // There is no default executable. The engine is a module, and every
    // application over it names its own entry point: the examples below, and
    // the editor after them. Nothing is installed by a bare `zig build`,
    // because what an umbrella builds by default should be the thing every
    // consumer needs and no consumer needs somebody else's application.

    // Every example lives here rather than in the module it exercises. A module
    // example would still have to be built from the umbrella to reach a window
    // or a sibling's types, and what compiles a module from its own directory
    // is its `tests/reach.zig`, not an example. An example imports what a game
    // outside the repository does.
    const game_imports = moduleImports(b);

    // One directory per example, `main.zig` at its root. A directory rather than
    // a bare file because an example may bring assets of its own, and the two
    // spellings would otherwise be one name meaning two things.
    const examples_step = b.step("examples", "Build every example");

    // Compiles and links everything below for the chosen target, installing
    // and running nothing: `zig build check -Dtarget=x86_64-windows` is the
    // cross build's check, where `test` would try to run a foreign binary.
    // Each artifact is added through `checkLinks`, which asks for the binary,
    // because a compile step nobody reads the output of is analysed only and
    // never reaches the linker.
    const check_step = b.step("check", "Compile and link every example, the editor and the tests for -Dtarget");

    // Examples that open an audio output, which the platform has on Linux only
    // (`lenore-platform/src/audio.zig`). Left out of `check` elsewhere; the
    // `examples` step still names them, and fails there.
    const audio_examples = [_][]const u8{ "audio_clips", "audio_tone" };
    const has_audio = target.result.os.tag == .linux;
    // The atmosphere diagnostic is a standalone source file by design.
    const atmosphere_check = b.addExecutable(.{ .name = "atmosphere_check", .root_module = b.createModule(.{
        .root_source_file = b.path("examples/atmosphere_check.zig"),
        .imports = game_imports,
        .target = target,
        .optimize = optimize,
    }) });
    examples_step.dependOn(&b.addInstallArtifact(atmosphere_check, .{}).step);
    checkLinks(check_step, atmosphere_check);
    const run_atmosphere = b.addRunArtifact(atmosphere_check);
    b.step("run-atmosphere_check", "Compare the GPU sky cube with CPU transport").dependOn(&run_atmosphere.step);
    const example_names = directoriesIn(b, "examples");
    for (example_names) |name| {
        const module = b.createModule(.{
            .root_source_file = b.path(b.fmt("examples/{s}/main.zig", .{name})),
            .imports = game_imports,
            .target = target,
            .optimize = optimize,
        });
        // Shading an example authored for itself, compiled into the example's
        // own module. Anonymous imports belong to one module, so a shader added
        // to the engine's is one this cannot embed; the engine's defaults stay
        // where they are and an example that draws with them declares no
        // directory at all. The include path is the engine's, as a game's is.
        addShaders(b, module, b.fmt("examples/{s}/shaders", .{name}), include_path);

        const example = b.addExecutable(.{ .name = name, .root_module = module });
        const install = b.addInstallArtifact(example, .{});
        examples_step.dependOn(&install.step);
        if (has_audio or !isAmong(&audio_examples, name)) checkLinks(check_step, example);
        // One example on its own, for when the change being looked at is in the
        // engine and building every other example is the cost of looking at it.
        b.step(name, b.fmt("Build the {s} example", .{name})).dependOn(&install.step);

        const run = b.addRunArtifact(example);
        run.addPassthruArgs();
        b.step(b.fmt("run-{s}", .{name}), b.fmt("Run the {s} example", .{name}))
            .dependOn(&run.step);
    }

    // The editor is an application over the engine and not a demonstration of
    // it, so it has a directory of its own rather than a place in `examples/`.
    // Godot draws the same line: `editor/` sits beside `core/`, `scene/` and
    // `servers/` in the engine's own repository rather than in a repository of
    // its own or among the modules under `modules/`.
    //
    // What Godot needs and this does not is a switch. Its editor and its games
    // are one binary, so `SConstruct` sets `env.editor_build` from
    // `target=editor` and `editor/SCsub` contributes no source without it. Here
    // the editor is an executable of its own, and a game linking the engine
    // module never sees it, so a build option would gate something that is
    // already separate.
    const editor_module = b.createModule(.{
        .root_source_file = b.path("editor/main.zig"),
        .imports = game_imports,
        .target = target,
        .optimize = optimize,
    });
    const editor = b.addExecutable(.{ .name = "editor", .root_module = editor_module });
    b.step("editor", "Build the editor")
        .dependOn(&b.addInstallArtifact(editor, .{}).step);
    checkLinks(check_step, editor);

    const editor_run = b.addRunArtifact(editor);
    editor_run.addPassthruArgs();
    b.step("run-editor", "Run the editor").dependOn(&editor_run.step);

    // The umbrella's suite covers what the umbrella owns. Every module carries
    // its own, run from its own directory with no umbrella, and this does not
    // depend on those.
    const unit_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = testRoot(b, "tests"),
            .imports = &.{
                engine_import,
                gltf_import,
                ktx_import,
                gpu_import,
                platform_import,
                imui_import,
                resources_import,
                scene_import,
                text_import,
                zignal_import,
                zmath_import,
            },
            .target = target,
            .optimize = optimize,
        }),
    });
    // The font the suite opens. Ahem's metrics are defined rather than
    // designed, which is what makes an expected advance or coverage exact, and
    // it is already `lenore-text`'s test asset. Named where it lies instead of
    // copied: two copies of a test oracle is how they come to differ.
    unit_tests.root_module.addAnonymousImport("test-font", .{
        .root_source_file = b.path("lenore-text/tests/fonts/Ahem.ttf"),
    });
    const test_step = b.step("test", "Run unit tests");
    test_step.dependOn(&b.addRunArtifact(unit_tests).step);
    checkLinks(check_step, unit_tests);

    // The editor is built by a step of its own, so a bare `zig build test`
    // would not compile a line of it. This is the module, which is what makes
    // the layout arithmetic beside it run and what keeps the editor from
    // drifting out of the surface it is written against.
    const editor_tests = b.addTest(.{ .root_module = editor_module });
    test_step.dependOn(&b.addRunArtifact(editor_tests).step);
    checkLinks(check_step, editor_tests);

    // And a second root on the file that carries the arithmetic, because
    // `addTest` collects test blocks from the root module of its compilation
    // only: the module above compiles `shell.zig` and runs no line written
    // beside it. A second editor file with tests takes a second entry here,
    // which is visible where a forgotten registration would not be.
    const editor_shell = b.createModule(.{
        .root_source_file = b.path("editor/shell.zig"),
        .imports = game_imports,
        .target = target,
        .optimize = optimize,
    });
    const shell_tests = b.addTest(.{ .root_module = editor_shell });
    test_step.dependOn(&b.addRunArtifact(shell_tests).step);
    checkLinks(check_step, shell_tests);

    // The same applies to any example file that carries its own arithmetic: an
    // example is an executable and no suite imports it, so a `test` written in
    // one is compiled by nothing and the step passes for want of anything to
    // run. Each such file is named here, and a file left out of this list is a
    // suite that passes for having nothing to run rather than for being right.
    // They take an example's own imports, so a file that reaches the engine's
    // ingest types can be tested like one that reaches only `std`.
    //
    // Named by example, because some examples are kept out of the repository
    // and a checkout without one has no file to test. Its entry is skipped
    // with it, which is the same set `examples` builds.
    for ([_]struct { []const u8, []const u8 }{
        .{ "mandelbox", "reference.zig" },
        .{ "fps_range", "range.zig" },
    }) |entry| {
        const example, const file = entry;
        if (!isAmong(example_names, example)) continue;
        const module = b.createModule(.{
            .root_source_file = b.path(b.fmt("examples/{s}/{s}", .{ example, file })),
            .imports = game_imports,
            .target = target,
            .optimize = optimize,
        });
        const example_tests = b.addTest(.{ .root_module = module });
        test_step.dependOn(&b.addRunArtifact(example_tests).step);
        checkLinks(check_step, example_tests);
    }
    // addTest collects test blocks from the root module of its compilation only.
    // The suite above imports the engine rather than being it, so a `test`
    // written beside the code in src/ would never run and would stay green
    // forever. This second binary is that module.
    const module_tests = b.addTest(.{ .root_module = engine });
    test_step.dependOn(&b.addRunArtifact(module_tests).step);
    checkLinks(check_step, module_tests);
}

fn checkLinks(check_step: *std.Build.Step, artifact: *std.Build.Step.Compile) void {
    _ = artifact.getEmittedBin();
    check_step.dependOn(&artifact.step);
}

// A game's application row ranges (`src/3d/rows.zig`), for a game's
// `build.zig` to turn into `-Dapplication-rows`. The same declaration the
// game's code reads through `lenore.ApplicationRows`: the dependency's build
// script and the engine module answer to one import name, so a file declaring
// the ranges compiles in both.
pub const ApplicationRows = @import("src/3d/rows.zig").ApplicationRows;

// What a game's module imports from `lenore`: the engine and every module
// `build` re-exports beside it, under the names they are exported as. Read
// from the dependency's own table, so a module re-exported here reaches every
// game without a list in each game to update.
//
// A game's `build.zig` reaches this as `@import("lenore").imports(dep)`, the
// dependency's build script being importable under its `build.zig.zon` key.
pub fn imports(lenore: *std.Build.Dependency) []const std.Build.Module.Import {
    return moduleImports(lenore.builder);
}

fn moduleImports(owner: *std.Build) []const std.Build.Module.Import {
    const list = owner.allocator.alloc(std.Build.Module.Import, owner.modules.count()) catch @panic("OOM");
    for (list, owner.modules.keys(), owner.modules.values()) |*import, name, module|
        import.* = .{ .name = name, .module = module };
    return list;
}

// A game's shaders, every `*.slang` in `dir_path` of the game's own tree,
// compiled as the engine's are and with the include path of the frame they
// are drawn in: the game's style, then the engine's, then the engine's
// `assets/shaders/` for `include/frame3d.slang` and its siblings. A file the
// game's shaders share goes in its own `include/`, which a shader reaches
// beside itself ahead of every `-I`.
pub fn addGameShaders(b: *std.Build, module: *std.Build.Module, lenore: *std.Build.Dependency, dir_path: []const u8) void {
    const named = lenore.builder.named_lazy_paths;
    addShaders(b, module, dir_path, shaderIncludePath(b, lenore.path("assets/shaders"), named.get("style"), named.get("application-rows")));
}

// The directories a shader's `#include` searches after its own, first match
// winning: `style` first, the game's, then the generated
// `application_rows.slang` when the game declared ranges, then the engine's
// `assets/shaders/style/`, then `assets/shaders/` for `include/` as seen from
// a style file. Measured on slangc 2026.20 (2026-11-09, two files of one
// name): a file beside the including shader wins over every `-I`, and among
// the `-I` directories the first wins. So no style file may sit beside the
// shaders that include it.
fn shaderIncludePath(b: *std.Build, shaders: std.Build.LazyPath, style: ?std.Build.LazyPath, application_rows: ?std.Build.LazyPath) []const std.Build.LazyPath {
    var list: std.ArrayList(std.Build.LazyPath) = .empty;
    if (style) |directory| list.append(b.allocator, directory) catch @panic("OOM");
    if (application_rows) |directory| list.append(b.allocator, directory) catch @panic("OOM");
    list.append(b.allocator, shaders.path(b, "style")) catch @panic("OOM");
    list.append(b.allocator, shaders) catch @panic("OOM");
    return list.items;
}

// Vulkan 1.3 consumes SPIR-V 1.6, which is what the profile names.
//
// `spvImageGatherExtended` is named because slangc 2026.20 reports any
// `Gather`, even a plain `Sampler2D` one with no offset, as implicitly
// upgrading the profile to it, and the build fails on that warning's output.
// The emitted words declare no `ImageGatherExtended` either way (measured
// 2026-10-18 with and without it), so the device needs no new feature.
const spirv_profile = "spirv_1_6+spvImageGatherExtended";

// Every `*.slang` in the named directory becomes one SPIR-V module carrying all
// of that file's entry points, imported into `module` under the file's stem.
// Whoever embeds them names no path.
//
// A directory that does not exist contributes nothing, which is what an example
// drawing with the engine's own shading is.
//
// The shading is the engine's and not `lenore-gpu`'s. What a surface reflects,
// what the background is, which tone operator the picture is presented through
// and how the bloom chain filters are all answers to "what should this look
// like", and a module that owns the device has no business holding an opinion
// on that. `lenore-gpu` states the shape of the set it needs and creates
// modules from words it is handed; the words are authored here.
//
// One module per file rather than per stage, because a Slang file marked up
// with `[shader(...)]` attributes emits every entry point into one binary and
// keeps their names, and the pipeline selects a stage by name.
//
// `-matrix-layout-row-major` is what makes a zmath `Mat` arrive as itself.
//
// The flag names the source language's convention, not the SPIR-V decoration:
// measured, it produces `ColMajor`, and the default produces `RowMajor`. Which
// one is right follows from the decoration together with the operation, and
// only from both.
//
// Slang compiles `mul(vector, matrix)` to `OpMatrixTimesVector` either way, so
// the result is the SPIR-V matrix times a column vector: component r is the sum
// over c of column c's r-th component times v[c]. SPIR-V specification, 3.20
// Decoration: `ColMajor` means components within a column are contiguous, so
// SPIR-V's column c is the c-th four floats in memory, which is zmath's row c.
// The sum is then over rows, which is what zmath's `mul(v, m)` computes.
//
// With the default the same sum runs over zmath's columns instead, and every
// matrix reaches the shader transposed.
//
// A shader includes a style file by name, and `include_path` decides whose it
// gets (`shaderIncludePath`).
fn addShaders(b: *std.Build, module: *std.Build.Module, dir_path: []const u8, include_path: []const std.Build.LazyPath) void {
    for (filesIn(b, dir_path, ".slang")) |name| {
        const stem = name[0 .. name.len - ".slang".len];
        const command = b.addSystemCommand(&.{
            "slangc",
            "-target",
            "spirv",
            "-profile",
            spirv_profile,
            "-matrix-layout-row-major",
            // A module with one entry point has it renamed to `main` without
            // this; several keep their names. Measured on 2026-08-08, and the
            // reflection JSON reports the source name either way, so nothing
            // reading that can see the rename. `tests/shader_reflection.zig`
            // scans the emitted words instead.
            "-fvk-use-entrypoint-name",
        });
        command.addFileArg(b.path(b.fmt("{s}/{s}", .{ dir_path, name })));
        for (include_path) |directory| command.addDirectoryArg2(directory, .{ .prefix = "-I" });
        // Files under `include/` and `style/` are pulled in by `#include` and
        // are not modules of their own (`filesIn` does not descend into them).
        // slangc names every file it read in a Makefile dependency list, which
        // the build takes as the module's inputs: editing one recompiles
        // whatever included it, a game's style files among them, rather than
        // leaving a stale binary in the cache.
        command.addArg("-depfile");
        _ = command.addDepFileOutputArg2(b.fmt("{s}.d", .{stem}), .{});
        command.addArg("-o");
        const spirv = command.addOutputFileArg(b.fmt("{s}.spv", .{stem}));

        // The compiler's own account of the layout it produced. It is imported
        // beside the words so a test can hold the hand-written mirror against
        // it, which is the only thing that keeps the two from drifting. Nothing
        // is generated from it: the Zig side stays authored.
        command.addArg("-reflection-json");
        const reflection = command.addOutputFileArg(b.fmt("{s}.json", .{stem}));

        module.addAnonymousImport(stem, .{ .root_source_file = spirv });
        module.addAnonymousImport(b.fmt("{s}_reflection", .{stem}), .{ .root_source_file = reflection });
    }
}

fn zigFilesIn(b: *std.Build, dir_path: []const u8) [][]const u8 {
    return filesIn(b, dir_path, ".zig");
}

fn isAmong(names: []const []const u8, name: []const u8) bool {
    for (names) |candidate| {
        if (std.mem.eql(u8, candidate, name)) return true;
    }
    return false;
}

fn directoriesIn(b: *std.Build, dir_path: []const u8) [][]const u8 {
    var names: std.ArrayList([]const u8) = .empty;
    // The listing is configuration, and the build system reuses a configuration
    // while the inputs it recorded are unchanged. Declaring the directory as one
    // makes a file added or removed a cache miss rather than a stale list. A
    // directory that does not exist is recorded through its parent, whose
    // entries are what say so (std.Build.dependOnDirectoryContents).
    const io = b.graph.io;
    var dir = b.root.openDir(io, dir_path, .{ .iterate = true }) catch |err| switch (err) {
        error.FileNotFound => {
            b.dependOnDirectoryContents(b.path(std.fs.path.dirname(dir_path) orelse "."));
            return names.items;
        },
        else => std.debug.panic("cannot open {s}/: {t}", .{ dir_path, err }),
    };
    defer dir.close(io);
    b.dependOnDirectoryContents(b.path(dir_path));

    var iterator = dir.iterate();
    while (iterator.next(io) catch @panic("cannot list the directory")) |entry| {
        if (entry.kind != .directory) continue;
        names.append(b.allocator, b.dupe(entry.name)) catch @panic("OOM");
    }

    std.mem.sort([]const u8, names.items, {}, lessThanName);
    return names.items;
}

fn filesIn(b: *std.Build, dir_path: []const u8, extension: []const u8) [][]const u8 {
    var names: std.ArrayList([]const u8) = .empty;
    // The listing is configuration, and the build system reuses a configuration
    // while the inputs it recorded are unchanged. Declaring the directory as one
    // makes a file added or removed a cache miss rather than a stale list. A
    // directory that does not exist is recorded through its parent, whose
    // entries are what say so (std.Build.dependOnDirectoryContents).
    const io = b.graph.io;
    var dir = b.root.openDir(io, dir_path, .{ .iterate = true }) catch |err| switch (err) {
        error.FileNotFound => {
            b.dependOnDirectoryContents(b.path(std.fs.path.dirname(dir_path) orelse "."));
            return names.items;
        },
        else => std.debug.panic("cannot open {s}/: {t}", .{ dir_path, err }),
    };
    defer dir.close(io);
    b.dependOnDirectoryContents(b.path(dir_path));

    var iterator = dir.iterate();
    while (iterator.next(io) catch @panic("cannot list the directory")) |entry| {
        if (entry.kind != .file or !std.mem.endsWith(u8, entry.name, extension)) continue;
        names.append(b.allocator, b.dupe(entry.name)) catch @panic("OOM");
    }

    std.mem.sort([]const u8, names.items, {}, lessThanName);
    return names.items;
}

fn lessThanName(_: void, a: []const u8, b: []const u8) bool {
    return std.mem.order(u8, a, b) == .lt;
}

// Generates the test root by listing the directory, so a new test file needs no
// registration.
//
// This cannot be done at comptime: `@import` takes a string literal and there is
// no filesystem at comptime. Zig analyses lazily, so a test file nobody imports
// is silently not run, and a forgotten registration is a suite that goes green
// without it.
fn testRoot(b: *std.Build, dir_path: []const u8) std.Build.LazyPath {
    var source: std.ArrayList(u8) = .empty;
    source.appendSlice(b.allocator, "// Generated by build.zig from the test directory. Do not edit.\ntest {\n") catch @panic("OOM");
    for (zigFilesIn(b, dir_path)) |name|
        source.print(b.allocator, "    _ = @import(\"{s}/{s}\");\n", .{ dir_path, name }) catch @panic("OOM");
    source.appendSlice(b.allocator, "}\n") catch @panic("OOM");

    // The generated root sits beside a copy of the directory, so its imports
    // resolve relative to itself.
    const generated = b.addWriteFiles();
    _ = generated.addCopyDirectory(b.path(dir_path), dir_path, .{});
    return generated.add("test_root.zig", source.items);
}
