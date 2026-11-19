const std = @import("std");
const gpu = @import("lenore-gpu");
const imui = @import("lenore-imui");
const platform = @import("lenore-platform");
const res = @import("lenore-resources");
const scene = @import("lenore-scene");
const gltf = @import("lenore-gltf");
const build_options = @import("build_options");
const zm = @import("zmath");

// Frame zero's fog rows as the light block carries them: the engine's fog
// shader's volumes, or an application's as it packs them.
const FogRows = @FieldType(gpu.Frame3D.Light, "fog_volumes");

const font_module = @import("font.zig");
const level_module = @import("level.zig");
// The shading every pass below is built from. Named here rather than taken as
// an option, because this is the engine's own composition and what it draws
// with is the engine's answer. An application wanting another one builds the
// passes itself.
const shaders = @import("shaders.zig");
const time_module = @import("time.zig");
const translate = @import("translate.zig");
const ui_module = @import("ui.zig");

const Allocator = std.mem.Allocator;
const log = std.log.scoped(.lenore);
const FrameClock = time_module.FrameClock;
const FrameMetrics = time_module.FrameMetrics;
const FrameTime = time_module.FrameTime;
const Level = level_module.Level;

const InitPhase = enum {
    device,
    renderer,
};

pub const FrameRenderer = enum { reference, frame_zero };

// Whole-pixel enlargement for a pixel-art picture. The surface is divided by
// the largest whole number that leaves at least `min_height` rows, and the
// scene is drawn at that size plus `pixel_margin` texels on every side. The
// output pass enlarges it by nearest texel.
//
// Under an orthographic camera the eye is snapped to the target's texel grid
// each frame and the scene drawn from the snapped camera, the remainder going
// to the output pass as a shift, so a pan moves by output pixels while a still
// edge stays on its texel. `camera` keeps the pose the application set.
pub const PixelArt = struct {
    min_height: u32 = 270,
};

// One texel covers the snap's remainder, which is at most half a texel.
pub const pixel_margin: u32 = 1;

pub const PixelGrid = struct {
    // Output pixels per texel.
    scale: u32,
    // The target, margin included.
    extent: platform.Extent2D,
};

// `art.min_height` is above zero: `Engine.init` refuses anything else.
pub fn pixelGrid(surface: platform.Extent2D, art: PixelArt) PixelGrid {
    const scale = @max(surface.height / art.min_height, 1);
    return .{ .scale = scale, .extent = .{
        .width = @divCeil(surface.width, scale) + 2 * pixel_margin,
        .height = @divCeil(surface.height, scale) + 2 * pixel_margin,
    } };
}

const RendererOptions = struct {
    frame_renderer: FrameRenderer,
    render_scale: f32,
    pixel_art: ?PixelArt,
    // Output pixels a texel of the grid is shown over, zero for the grid's
    // own whole scale (`setPixelZoom`).
    pixel_zoom: f32 = 0,
    frame_capacity: gpu.FrameCapacity,
    material_capacity: u32,
    shadow_map_size: u32,
    sun_coarse_map_size: u32,
    local_shadow_maps: gpu.Shadow.LocalMaps,
    ui_capacity: gpu.UiCapacity,
    ui_widgets: ui_module.Capacity,
    font_capacity: font_module.Capacity,
    interface_font: ?InterfaceFont,
    fps_window_ns: u64,
    gpu_timing: bool,
    metering: bool,
    atmosphere: bool,
    clouds: bool,
    temporal: bool,
    upscaler: Upscaler,
    fsr_fp16: bool,
    scene_shading: ?gpu.SceneShading,
    background_shader: ?gpu.SkyShader,
    post_shader: ?gpu.PostShader,
};

// The device, the window and the one frame loop.
//
// There is exactly one loop in this project and applications drive it rather
// than writing their own. That is the whole reason the engine exists as
// something separate from the harness: a second application meant a second copy
// of the same twenty decisions about staleness, acquisition and ordering, and
// the copies were where they drifted.
//
// What varies between applications reaches the loop two ways. `Look` is what
// the frame is drawn with, taken once below the last hook that can write it.
// Components are values whose hooks, declared through `Hooks`, are called at
// the one point in the frame where each is answerable.

// How many frames the host may be preparing while the device works on earlier
// ones. Two lets the host record the next frame while the device finishes the
// current one, without the latency a deeper queue adds.
const frames_in_flight = 2;

// What a component asks the loop to call. `run` takes a tuple of pointers to
// components, and a component's type declares
//
//     pub const hooks: lenore.Hooks(@This()) = .{ .update = update, ... };
//
// At each point below the loop calls every component that named the hook, in
// the order the tuple gives. A hook nobody names is not called. The table is a
// comptime value whose fields are functions rather than pointers, so every call
// is direct and an absent hook is a branch the compiler removes.
//
// The table is typed so that a mistake is reported at the component's own
// line: a misspelt hook is a field this struct does not have, and a wrong
// signature is a function that does not coerce to the field's type. The
// functions it names need not be `pub`. Finding hooks by declaration instead
// would miss any declared without `pub`, since `@hasDecl` answers only for
// public declarations, and such a hook would compile and never be called.
//
// Every hook returns `anyerror!void`, and `run` returns the first error a hook
// returns.
pub fn Hooks(comptime Component: type) type {
    return struct {
        // Every interactive area the frame has, in painter's order. Called
        // before the frame's events are routed, which is what lets them be
        // routed against geometry that is this frame's rather than last one's.
        // Nothing may be drawn here and nothing read: what a widget got out of
        // the frame is not knowable until every region exists.
        ui_regions: ?fn (*Component, *Engine, *Level, *imui.WidgetContext) anyerror!void = null,
        // Every input event, with what the UI did about it. The flag is this
        // frame's answer and not the previous frame's, so a component that
        // suppresses its own binding on it does so on the frame the click lands.
        event: ?fn (*Component, *Engine, platform.Event, bool) anyerror!void = null,
        // After the swapchain and the render targets have followed the surface.
        resize: ?fn (*Component, *Engine, platform.Extent2D) anyerror!void = null,
        // The frame's simulation, between the clock's one reading and the
        // camera the frame is built from. Everything a component advances with
        // the delta goes here, and everything it wants this frame drawn with:
        // the look, the lights and the camera are all read below it.
        update: ?fn (*Component, *Engine, *Level, FrameTime) anyerror!void = null,
        // Before any rendering opens. Compute work ends with its own dependency
        // from storage writes to the stage that consumes them.
        compute: ?fn (*Component, *Engine, *Level, gpu.vk.CommandBuffer) anyerror!void = null,
        // Inside the main pass, after the scene and before it closes. See the
        // call site for what may be recorded there and what may not.
        record: ?fn (*Component, *Engine, *Level, gpu.vk.CommandBuffer) anyerror!void = null,
        // After the main pass closes, with its depth stored and readable by
        // compute in `gpu.MainPass.sampled_layout`. Dispatches only, and they
        // may only read depth: the next frame's prepass writes it after them.
        // What they write ends with its own dependency to whatever reads it.
        depth: ?fn (*Component, *Engine, *Level, gpu.vk.CommandBuffer) anyerror!void = null,
        // Frame zero only: inside the glaze's rendering (`gpu.Frame3D.Glaze`),
        // after the main pass and the fog. What is drawn here goes to the
        // glaze, which the output's composition lays over the picture (the
        // engine's own over the fog), so a draw takes the fog in front of
        // itself from the glaze's set.
        glaze: ?fn (*Component, *Engine, *Level, gpu.vk.CommandBuffer) anyerror!void = null,
        // The overlay's geometry, built into the frame's own rings, and where a
        // widget reads what the routing decided. It carries no command buffer
        // and records nothing: what is appended here is drawn later, over the
        // finished picture, in display colour.
        ui_draw: ?fn (*Component, *Engine, *Level, *imui.WidgetContext) anyerror!void = null,
    };
}

// Nothing is called between the recording and the submission, because there is
// nothing a component could only answer there. The device has produced nothing
// at that point: the command buffer is still open, `Frame.submit` is what ends
// it, and what the recording cost the device is read a ring apart, where this
// slot's fence next signals. What the recording moves on the host is counters
// that outlive the frame, so a component reading one at the top of the next
// frame reads the same number.
//
// What a hook writes reaches the frame through two readings and no others. The
// camera is read below `update`, into the matrices the scene is culled and
// transformed by; the look is read below `ui_draw`, once, for every stage that
// draws. A write above its reading is in this frame and a write below it is in
// the next.
//
// Stated and not enforced, which is a decision. A write on the wrong side of a
// reading costs a frame of latency and never a broken frame, and nothing can
// tell the two cases apart: a component deliberately setting up the next frame
// writes exactly what a component that missed the deadline writes. The
// overlay's own phases are refused at runtime because a registration in the
// wrong pass corrupts the widget tree, which is a different kind of mistake and
// gets a different answer.
//
// The UI is two hooks rather than one because the loop does its own work
// between them. Registration, routing and drawing are three passes over the
// same widget tree in a fixed order, and the middle one is the engine's: it
// drains the platform's queue, translates it and routes it. A single hook
// would have to be handed the batch and trusted to route it, and a component
// that simply did not would draw a UI that never responds, with nothing to
// report.

// Refuses at compile time what `run` cannot call, naming the component.
fn checkComponents(comptime Components: type) void {
    inline for (@typeInfo(Components).@"struct".field_types) |Pointer| {
        if (@typeInfo(Pointer) != .pointer)
            @compileError("run takes pointers to components, and " ++ @typeName(Pointer) ++ " is not one");
        const Component = @typeInfo(Pointer).pointer.child;
        if (!@hasDecl(Component, "hooks"))
            @compileError(@typeName(Component) ++ " declares no `pub const hooks: lenore.Hooks(" ++
                @typeName(Component) ++ ")`");
        if (@TypeOf(Component.hooks) != Hooks(Component))
            @compileError("declare " ++ @typeName(Component) ++ ".hooks with the type `lenore.Hooks(" ++
                @typeName(Component) ++ ")`, so that a misspelt hook is an error at its line");
    }
}

// One point of the frame: every component that named the hook, in tuple order.
inline fn callHooks(components: anytype, comptime hook_name: []const u8, args: anytype) anyerror!void {
    inline for (components) |component| {
        const Component = @typeInfo(@TypeOf(component)).pointer.child;
        if (@field(Component.hooks, hook_name)) |hook| try @call(.auto, hook, .{component} ++ args);
    }
}

// What every frame is drawn with.
//
// The frame copies it below the last hook that can write it and reads nothing
// but the copy afterwards. That is what gives the struct one deadline instead
// of one per field: the lights and the shadow settings are wanted where the
// rings are filled, the background, the bloom and the post operator where the
// frame is planned, and the shadow decision later still.
// What `Engine.setClouds` takes: the three textures' bytes and their sides.
pub const CloudTextures = struct {
    map: []const [4]u8,
    map_side: u32,
    shape: []const [4]u8,
    shape_side: u32,
    detail: []const [4]u8,
    detail_side: u32,
    flow: []const [4]u8,
    flow_side: u32,
};

pub const StarMap = struct {
    width: u32,
    height: u32,
    texels: []const [4]f16,
};

pub const HighCloudTexture = struct {
    fibres: []const [4]u8,
    fibre_side: u32,
    fibre_levels: u32,
    texels: []const [4]u8,
    side: u32,
    levels: u32,
};

// Application-resolved day light and the analytic sky's independent controls.
pub const FrameZeroLook = struct {
    day: scene.DayLight = .{
        .source = .sun,
        .toward = .{ 0.6427876, 0.7660444, 0 },
        .direct = .{ 1, 0.6910, 0.44775 },
        .ambient_sky = .{ 0.180, 0.210, 0.280 },
        .ambient_ground = .{ 0.070, 0.085, 0.045 },
        .zenith = .{ 0.07340, 0.13370, 0.44775 },
        .horizon = .{ 0.31904, 0.35498, 0.44775 },
        .fog = .{ 0.280, 0.320, 0.400 },
        .fog_density = 0.0008,
    },
    sun_toward: res.Vec3 = .{ 0.6427876, 0.7660444, 0 },
    moon_toward: res.Vec3 = .{ -0.6427876, -0.7660444, 0 },
    // The celestial pole projected into the moon's facing plane: the map's
    // north on the disc.
    moon_north: res.Vec3 = .{ 0, 0, 1 },
    // What the unlit part shows, in the disc's own scale.
    moon_earthshine: f32 = 0.002,
    // The installed moon map's mean linear albedo, which the disc's texture is
    // normalised by. One for the white fallback.
    moon_albedo_mean: f32 = 1,
    sun_disc_radiance: res.Vec3 = .{ 8, 6, 4 },
    // The full disc's mean radiance as drawn, and the scale of its glow; the
    // phase is shaded from the sun's place.
    moon_disc_radiance: res.Vec3 = .{ 0.08, 0.076, 0.0704 },
    sun_angular_radius: f32 = std.math.degreesToRadians(0.266),
    moon_angular_radius: f32 = std.math.degreesToRadians(0.26),
    // Coverage, opacity, noise scale (m), wind speed (m/s).
    clouds: [4]f32 = .{ 0, 0.6, 1000, 2 },
    fog_reference_height: f32 = 0,
    fog_scale_height: f32 = 80,
    fog_max_distance: f32 = 2000,
    // In texels of the bake's fit, so the offsets follow the map's resolution
    // over the scene: one texel of depth toward the light, and up to one and a
    // half along the normal on surfaces the light grazes.
    shadow_depth_bias_texels: f32 = 1.0,
    shadow_normal_offset_texels: f32 = 1.5,
    exposure: f32 = 1,
    // World rays to the star cube's catalogue frame, from the clock.
    star_rotation: [3][3]f32 = .{ .{ 1, 0, 0 }, .{ 0, 1, 0 }, .{ 0, 0, 1 } },
    // The air's transmittance straight up, which the stars dim by along their
    // air mass. Zero, the default, draws none.
    star_zenith_transmittance: res.Vec3 = @splat(0),
    // What the stars are multiplied by, for an application whose fixed
    // exposure would leave them over a bright sky; zero draws none.
    star_gain: f32 = 1,
    // Rows for the application's own shaders, which the engine packs into the
    // light block as they are and never reads: the settings of a game's own
    // style files (`build.zig`'s `style`), or of the application's own passes.
    application: [gpu.Frame3D.application_rows][4]f32 = @splat(@splat(0)),
    // Rows for a game's own composition (`compose.slang`), which the engine
    // hands the output as they are and never reads.
    compose: [gpu.Frame3D.compose_rows][4]f32 = @splat(@splat(0)),
    // Whether the overhead map is baked, for an application whose passes read
    // the height of what stands over the ground (rain landing on roofs and
    // crowns). Off by default: the bake redraws every caster whenever one
    // moves, and nothing in the frame reads it.
    overhead: bool = false,
    // The fog volumes' medium (`Engine.setFogVolumes`): the share of light it
    // scatters rather than absorbs, by channel; how strongly it scatters
    // forward, the Henyey-Greenstein anisotropy in (-1, 1); the share of the
    // ambient it takes; and the steps along each ray through the volumes.
    fog_albedo: res.Vec3 = .{ 0.9, 0.92, 0.95 },
    fog_anisotropy: f32 = 0.4,
    fog_ambient: f32 = 1,
    fog_steps: u32 = 24,
    // The fog's shadow on itself, toward the sun and the sky: what its optical
    // depth is multiplied by, zero for none, and how far it is gathered from,
    // in metres.
    fog_self_shadow: f32 = 1,
    fog_shadow_reach: f32 = 1.5,

    pub fn pack(self: FrameZeroLook, shadow_matrix: gpu.Mat4, shadow_fit: ?scene.SunShadowFit, shadow_ready: bool) gpu.Frame3D.Light {
        // A texel's depth in the forward [0, 1] the map stores is its world
        // size over the fit's depth span.
        const texel = if (shadow_fit) |fit| fit.texel_world_size else 0;
        const depth_bias = if (shadow_fit) |fit| self.shadow_depth_bias_texels * texel / fit.depth_span else 0;
        var toward = lane(self.day.toward);
        toward[3] = if (self.day.source != .none and shadow_ready) 1 else 0;
        var fog = lane(self.day.fog);
        fog[3] = self.day.fog_density;
        var moon = lane(self.moon_toward);
        moon[3] = self.moon_earthshine;
        var sun_disc = lane(self.sun_disc_radiance);
        sun_disc[3] = @cos(self.sun_angular_radius);
        var moon_disc = lane(self.moon_disc_radiance);
        moon_disc[3] = @sin(self.moon_angular_radius);
        return .{
            .toward = toward,
            .direct = lane(self.day.direct),
            .ambient_sky = lane(self.day.ambient_sky),
            .ambient_ground = lane(self.day.ambient_ground),
            .zenith = lane(self.day.zenith),
            .horizon = lane(self.day.horizon),
            .fog = fog,
            .fog_shape = .{ self.fog_reference_height, self.fog_scale_height, self.fog_max_distance, 0 },
            .sun_toward = lane(self.sun_toward),
            .moon_toward = moon,
            .sun_disc = sun_disc,
            .moon_disc = moon_disc,
            .clouds = self.clouds,
            .shadow_view_projection = shadow_matrix,
            .shadow = .{ depth_bias, self.shadow_normal_offset_texels * texel, 0, 0 },
            .moon_north = .{ self.moon_north[0], self.moon_north[1], self.moon_north[2], self.moon_albedo_mean },
            .star_rotation = .{ lane(self.star_rotation[0]), lane(self.star_rotation[1]), lane(self.star_rotation[2]) },
            .star_air = .{
                self.star_zenith_transmittance[0],
                self.star_zenith_transmittance[1],
                self.star_zenith_transmittance[2],
                if (@reduce(.Max, self.star_zenith_transmittance) > 0) @max(self.star_gain, 0) else 0,
            },
            // The frame's, set where the camera is snapped.
            .pattern = @splat(0),
            // The engine's bake, not the look's: written over these as the
            // volumes are.
            .overhead_view_projection = gpu.mat4(zm.identity()),
            .overhead = @splat(0),
            .application = self.application,
            // The level's, not the look's: the engine writes its volumes over these.
            .fog_volumes = @splat(@splat(0)),
        };
    }
};

// Only a recorded bake is retained. A pending fit stays on the frame's stack
// until recordShadow has written its map before the main pass reads it.
//
// The map keeps the still casters apart from the moving ones (`RecordBatch.moves`),
// so a bake is whole, when the still ones or the view changed, or of the moving
// ones alone over the still ones as they were.
pub const FrameZeroShadow = struct {
    source: scene.DayLightSource = .none,
    fit: ?scene.SunShadowFit = null,
    // The still casters changed since the last whole bake.
    dirty: bool = true,
    // A moving caster moved since the last bake of either kind. Kept through
    // ambient-only twilight, so the map catches up when a source shines again
    // even if its direction is the one it left.
    moved: bool = false,

    // Whether a whole bake is due.
    pub fn needsBake(self: FrameZeroShadow, day: scene.DayLight) bool {
        if (day.source == .none) return false;
        const fit = self.fit orelse return true;
        return self.dirty or self.source != day.source or fit.stale(day.toward);
    }

    // Whether a bake of the moving casters is, when a whole one is not.
    pub fn needsMovingBake(self: FrameZeroShadow, day: scene.DayLight) bool {
        return self.moved and day.source != .none and self.fit != null;
    }
};

// The overhead map's bake: as the shadow's, with no light to follow, since it
// always looks straight down.
pub const FrameZeroOverhead = struct {
    fit: ?scene.SunShadowFit = null,
    dirty: bool = true,
    moved: bool = false,

    pub fn needsBake(self: FrameZeroOverhead, wanted: bool) bool {
        return wanted and (self.fit == null or self.dirty);
    }

    pub fn needsMovingBake(self: FrameZeroOverhead, wanted: bool) bool {
        return wanted and self.moved and self.fit != null;
    }
};

pub const Look = struct {
    frame_zero: FrameZeroLook = .{},
    // The block the shader reads. Whose lights these are is the application's
    // decision: an asset's own, or one diagnostic sun over every model.
    lights: []const gpu.LightUniform = &.{},
    // How far the shown indirect light has gone from the older key toward the
    // newer, in [0, 1].
    indirect_blend: f32 = 0,
    // The share of the preparation in progress that should be recorded by the
    // end of this frame, in [0, 1]. The application paces it by its own clock.
    indirect_progress: f32 = 0,
    sun_shadow: scene.SunShadowSettings = .{},
    // How the local lights' shadows are read. Off at the default strength of
    // zero; which lights cast, and through what, is `refitLocalShadows`.
    local_shadow: gpu.LocalShadowUniform = .{},
    // Light from everywhere, added to the environment's; none by default.
    ambient: gpu.AmbientUniform = .{},
    // The glow the background draws around each directional light; none by
    // default.
    halo: gpu.Halo = .{},
    // The low cloud layer the background draws over the sky and the surfaces
    // take shadow from, in the textures `setClouds` installed; none by
    // default (a zero period). The engine writes its `frame`.
    clouds: gpu.Clouds = .{},
    high_clouds: gpu.HighClouds = .{},
    stars: gpu.Stars = .{},
    moon: gpu.Moon = .{},
    // One term of the main pass alone, for looking at it; the shaded frame
    // by default.
    debug_view: gpu.DebugView = .shaded,
    // Temporary: `gpu.Debug.probe_test`.
    probe_test: u32 = 0,
    // How much of that ambient reaches each pixel, estimated from the depth.
    // Off by default.
    ambient_occlusion: scene.AmbientOcclusionSettings = .{},
    screen_shadows: scene.ScreenShadowSettings = .{},
    box_occlusion: gpu.BoxOcclusion = .{},
    background: gpu.Background = .clear,
    // Null runs no chain and composites none. Not a look with everything at
    // zero: that would still cost the chain.
    bloom: ?gpu.BloomSettings = null,
    post: gpu.PostSettings = .{},
    // How many frames the sub-pixel jitter cycles through (`scene.jitter`), or
    // zero for none. Off by default: without a temporal pass that gathers the
    // frames together, a jittered picture only shimmers.
    jitter_phases: u32 = 0,
    // Read only when `Options.upscaler` is `.fsr`.
    fsr: FsrLook = .{},
};

// The temporal pass's two fillers. `resolve` is the engine's own draw;
// `fsr` is AMD FSR 3.1 (`lenore-fsr`) writing the same picture from compute.
// FSR needs storage images without a declared format, the HDR format as one,
// and quad subgroup operations in compute; without them `initRenderer` fails.
pub const Upscaler = enum { resolve, fsr };

// Whether the engine was built with FSR (`zig build -Dfsr`). Without it
// `lenore-fsr` is not part of the build, and `.fsr` fails `initRenderer`
// rather than falling back to the resolve without saying so.
pub const fsr_available = build_options.fsr;
const fsr = if (fsr_available) @import("lenore-fsr") else struct {};

// FSR's tuning, and nothing to tune in a build without it.
pub const FsrTuning = if (fsr_available) fsr.Tuning else struct {};

const FsrState = if (fsr_available) struct {
    // Null when the resolve fills the picture. Rebuilt on a resize, at the
    // new extents.
    upscaler: ?*fsr.Upscaler = null,
    // The tuning the upscaler holds, so a change in the look is applied once.
    tuning: fsr.Tuning = .{},
    // The next dispatch discards the history: the first one, a resize, a cut.
    reset: bool = false,
} else struct {};

// FSR's settings that may change between frames.
pub const FsrLook = struct {
    // Contrast-adaptive sharpening after the upscale, 0 to 1, or none.
    sharpness: ?f32 = null,
    tuning: FsrTuning = .{},
    // The upscaler's internal state in place of the picture.
    debug_view: bool = false,
};

// A model whose triangles the indirect light is traced against, placed in the
// world by `matrix` (the same row-vector matrix a prop copy is placed by).
pub const IndirectSource = struct {
    model: *const gltf.importer.Model,
    matrix: zm.Mat,
};

pub const IndirectSettings = struct {
    // What the probes cover, in world space.
    bounds: res.Aabb,
    // Between neighbouring probes, in metres.
    spacing: f32 = 0.5,
    // Updates at build time. Each carries the light one bounce further, and
    // with hysteresis each also averages another set of ray directions in.
    iterations: u32 = 256,
    // Updates of a key warm-started from the one before. At a hysteresis of
    // 0.98, 64 updates keep 0.98^64, about 0.27, of the key they started from.
    warm_iterations: u32 = 64,
    // The most probe updates a frame records for a preparation. Provisional:
    // measured in Reclaim on a Radeon 780M (6438 probes), a frame's slices
    // cost about 0.85 us a probe on average and a capped frame up to 2 ms,
    // against 0.58 us a probe in a settle's back-to-back updates.
    max_probes_per_frame: u32 = 1024,
    // The most of a probe that survives an update: the first updates average
    // every ray so far, and past this share each keeps it (see
    // `Probes.settleHysteresis`).
    hysteresis: f32 = 0.98,
    // How far a ray looks before it counts as leaving the scene, in metres.
    max_distance: f32 = 60,
    // Maximum Rec. 709 luminance returned by one probe ray.
    max_ray_radiance: f32 = std.math.inf(f32),
};

// The directional light the sun's shadow cascades are fitted to, and the
// cascades.
//
// One value rather than two, because the index carried to the device and the
// direction the fits were built from have to name the same entry. Two fields
// set separately agree by order, which is a thing that stops being true.
pub const Sun = struct {
    index: u32,
    cascades: scene.SunCascades,
};

// What the frame knows when it decides whether to re-record the shadow map.
//
// Split from the engine because it is the whole of the policy and every input
// is a bool, so the rule can be stated against a table instead of against a
// device.
pub const ShadowBakeRequest = struct {
    // Shadows are switched on and a light was fitted. Either being false makes
    // the map unread this frame.
    shadows_on: bool,
    // What the previous frame decided, which is what makes the off-to-on edge
    // visible.
    were_on: bool,
    // The fit changed, or nothing has been baked since a level was installed.
    map_stale: bool,
    casters_move: bool,

    // Off is `reuse` and not a third state, because the renderer has none: it
    // bakes once on its own account so a lookup never reads an image nothing
    // wrote, and `reuse` never opens the pass again after that. The shader
    // returns before it samples when the strength is zero, so an unread map
    // costs a frame nothing, and the leftover is one bake at load.
    //
    // Switching shadows back on always re-bakes. While they were off nothing
    // kept the map current: casters moved and the sun may have, so it holds
    // whichever moment last wrote it.
    pub fn decide(self: ShadowBakeRequest) gpu.ShadowBake {
        if (!self.shadows_on) return .reuse;
        if (!self.were_on) return .rebake;
        if (self.map_stale) return .rebake;
        return if (self.casters_move) .rebake else .reuse;
    }
};

// The face interface text is drawn with, asked of the host by role.
pub const InterfaceFont = struct {
    // Logical points, turned into pixels once at the scale the window reports
    // when the renderer is built. A face is a face at one size, so the text
    // keeps it if the window later moves to an output of another scale.
    points: f32,
    request: platform.SystemFontRequest = .{},
};

pub const Options = struct {
    frame_renderer: FrameRenderer = .reference,
    title: [:0]const u8 = "Lenore",
    // Which application the window belongs to; `platform.WindowOptions.app_id`
    // says what a compositor does with it. An application that ships a desktop
    // file names itself here with that file's basename.
    app_id: [:0]const u8 = "lenore",
    extent: platform.Extent2D = .{ .width = 1280, .height = 720 },
    present: gpu.PresentModePreference = .fifo,

    // The fraction of each side of the surface the scene is rasterized at. One
    // is the surface itself. Below it the HDR and depth targets are smaller
    // than the window and the pass that presents stretches its sample of the
    // target over the whole image, so everything recorded before that pass
    // costs the square of this number while the overlay, the pointer and the
    // presented image stay at the surface's own extent.
    //
    // Bounded above at one. Past it the presenting pass would be reducing
    // rather than enlarging, and a bilinear tap is the wrong filter for that:
    // it reads four texels of however many the reduction covers and aliases
    // the rest.
    render_scale: f32 = 1.0,

    // Draws the scene on a whole-pixel grid instead of at `render_scale`; see
    // `PixelArt`. Frame zero only, with `render_scale` left at one.
    pixel_art: ?PixelArt = null,

    // The three capacities below take zero for "this application draws none of
    // these", which is what an application with no asset means. The engine
    // raises each to one rather than refusing it: the per-frame rings and the
    // material storage both decline a zero capacity on their own account, and
    // an application should say what it draws instead of the smallest figure
    // that gets past them. One element per frame slot is what it costs.

    // What one frame's rings hold. The joint bound is what a level's joint plan
    // packs into, so the two are the same number and not two copies of it.
    frame_capacity: gpu.FrameCapacity = .{ .instances = 64, .joints = 256 },
    // What the morph prepass holds. The Khronos morph samples reach two
    // registrations of eight targets, and a face rig is the shape that would
    // move these.
    morph_capacity: gpu.MorphCapacity = .{ .meshes = 16, .weights = 256 },
    // The largest material count a level may carry. A capacity and not a count:
    // the descriptor table is allocated once here, so one device serves models
    // of different sizes without rebuilding a pipeline.
    material_capacity: u32 = 64,

    // The sun shadow map, square, and the number a fit is computed against.
    //
    // Provisional, and matched to the reference's own choice rather than
    // measured: what would move it is a scene whose shadow edges are too coarse
    // at this resolution beside the cost of baking it, and neither has been
    // recorded.
    shadow_map_size: u32 = 2048,

    // The sun's coarser cascades share one map of this size, two layers each.
    // A scene smaller than the near cascade uses only the map above.
    sun_coarse_map_size: u32 = 2048,
    // The world widths of the three cascades' squares, nearest first; see
    // `SunCascadeSettings` in lenore-scene.
    sun_cascade_widths: [scene.max_sun_cascades - 1]f32 = .{ 24, 128, 1024 },
    // The most cascades kept; see `SunCascadeSettings.count`.
    sun_cascade_count: u32 = scene.max_sun_cascades,

    // The local lights' shadow layers: their extent, square, and how many. A
    // spot takes one layer and a point light six. Zero layers is no local
    // shadows and the default, since every layer is memory whether or not a
    // scene lights anything through it: at 1024 and four bytes of depth, four
    // megabytes each.
    //
    // DECIDE: the size is provisional, half the sun's, because a lamp lights a
    // room and the sun a scene. Closed by Reclaim's base under its own lamps.
    local_shadow_map_size: u32 = 1024,
    local_shadow_layers: u32 = 0,

    // What one frame's overlay may hold. The defaults are the pass's own, and
    // an application that draws more than a few panels sets its own.
    ui_capacity: gpu.UiCapacity = .{},
    // What one frame's widget tree may hold. Separate from `ui_capacity`
    // because these are the UI module's arrays: a renderer has no word for a
    // region, and a capacity it cannot use does not belong in its struct.
    ui_widgets: ui_module.Capacity = .{},
    // The faces and the coverage atlas. Built whether or not an application
    // loads a font, for the reason the morph prepass is: the alternative is a
    // second path through the frame loop. What it costs an application that
    // draws no text is the atlas twice over, once on the host and once on the
    // device, plus one staging copy of it per frame slot.
    font_capacity: font_module.Capacity = .{},
    // Opened by `initRenderer` into `Engine.interface_font`. Null opens none,
    // so an application that draws no text reads no font file.
    interface_font: ?InterfaceFont = null,

    fps_window_ns: u64 = std.time.ns_per_s,

    // Whether the frame writes timestamps around its passes. Off by default:
    // the numbers have one reader, and a frame that has none should record no
    // commands for it.
    gpu_timing: bool = false,

    // Whether each frame is measured for the light it carries, which is what an
    // application setting its own exposure from the picture needs.
    //
    // Off by default and for the same reason `gpu_timing` is: it is a dispatch,
    // a pipeline and a buffer per frame in flight, and a run whose exposure is a
    // constant should record none of it. What is measured is handed back through
    // `meterCells` and nothing here acts on it: how a camera weights the frame,
    // how fast it follows and what it may reach are the application's answers.
    metering: bool = false,
    // Upload CPU transport tables and render a physical environment cube.
    atmosphere: bool = false,
    // The low cloud layer's pass: a march and a resolve before the main
    // pass, two images at a sixteenth of the render target's pixels and three
    // at its size. Off, `Look.clouds` still shades the surfaces with the
    // layer's shadow but the background draws no cloud.
    clouds: bool = false,

    // The temporal resolve: the main pass at `render_scale` gathered over frames
    // into a picture at the window's resolution. Off by default; it is a pass,
    // three images at the output's size and a history that a camera cut has to
    // reset (`resetTemporalHistory`). It wants `Look.jitter_phases` on, without
    // which it only smooths.
    temporal: bool = false,

    // What fills the temporal pass's picture when `temporal` is on.
    upscaler: Upscaler = .resolve,
    // FSR's 16-bit variants where the device enables 16-bit arithmetic.
    fsr_fp16: bool = true,

    // Optional game-authored surface shading. The renderer retains its vertex
    // transforms, MASK depth prepass and descriptor layouts; only the two
    // shaded fragment entry points are exchanged. Null is the engine's glTF PBR
    // implementation.
    scene_shading: ?gpu.SceneShading = null,

    // The shader that fills every pixel no opaque surface covered. Null is the
    // engine's own, which samples the environment cube along the view ray.
    background_shader: ?gpu.SkyShader = null,

    // The shader that presents: what turns the HDR target into the image the
    // swapchain hands over. Null is the engine's own, which exposes the target,
    // composites the bloom chain and applies the Khronos PBR Neutral operator.
    //
    // A supplied one is created against the pass's own descriptor set and push
    // range, so it reads the target, the chain and the main pass's depth where
    // they are and declares the same block. The block ends in bytes the engine
    // passes without reading, `look.post.application`, which is where the
    // shader's own parameters go. What it does with all of it is the
    // application's: an upscaler, a different operator, fog, or a look that
    // belongs to one game rather than to every application built on this
    // engine.
    post_shader: ?gpu.PostShader = null,
};

pub const Engine = struct {
    allocator: Allocator,
    // Construction is ordered, so one phase names every field `deinit` may
    // touch. A successful device phase is caller-visible: an application may
    // hold it while it builds the layout and resources its renderer needs.
    init_phase: InitPhase,
    renderer_options: RendererOptions,
    output_sampler: gpu.vk.Sampler,

    io_threaded: std.Io.Threaded,
    io: std.Io,
    clock: platform.Clock,

    platform_host: platform.Platform,
    window: platform.Window,
    input: platform.Input,

    context: gpu.Context,
    surface: gpu.Surface,
    swapchain: gpu.Swapchain,
    frames: [frames_in_flight]gpu.Frame,
    frame_index: usize,
    // The framebuffer extent as the platform last reported it. Tracked from
    // surface events rather than queried: a compositor tells the client its
    // size, and being told is the whole point.
    surface_extent: platform.Extent2D,
    // Set when a present or acquire reports the swapchain no longer matches the
    // surface. The recreation happens at the top of the next frame, where no
    // work is in flight against the images being replaced.
    swapchain_stale: bool,
    // Scoped to one `run`, which clears it on entry. An application that leaves
    // the loop to do something the loop cannot do, such as replace the level,
    // re-enters it afterwards, and a request that outlived the run it was made
    // in would end the next one before its first frame.
    exit_requested: bool,
    // Whether the loop blocks on the event queue instead of running free. It
    // still draws one frame per wake, because input has to keep answering while
    // paused and a frame is what answers it. Owned by the application, which is
    // the only thing that knows when there is nothing to watch.
    paused: bool,

    memory: gpu.MemoryAllocator,
    staging: gpu.StagingPool,
    setup_pool: gpu.OneShotPool,
    // Declared before the subsystems that borrow it and torn down after them,
    // which is the ordering the borrow requires. Lifetimes are the engine's to
    // own, not a subsystem's: the ring this is keyed to is the one the frame
    // loop below drives, and the texture cache and the morph prepass both hand
    // their device resources to it.
    retirement: gpu.ResourceRetirement,
    textures: gpu.TextureCache,
    samplers: gpu.SamplerCache,
    morph_pass: gpu.MorphPass,
    ui_pass: gpu.UiPass,
    // The neutral image a solid fill samples. Registered once, from the texture
    // cache's own white texel, so the overlay creates no image of its own to
    // draw a rectangle.
    ui_white: res.ImageHandle,

    // The fonts, and the one image every face's coverage is packed into.
    //
    // One image for all of them, because a draw command names an image: a
    // second one is a second command, and a label in two weights would cost two
    // draws instead of one. It holds four channels of coverage per texel, which
    // is what lets one pipeline draw a solid fill, a grayscale glyph and a
    // glyph measured per colour stripe with no branch between them.
    fonts: font_module.Fonts,
    glyph_image: gpu.Image,
    // One copy of the atlas per frame slot. Sized to the whole of it so that a
    // dirty region always fits and there is no second upload path for the case
    // where it does not: loading a face dirties most of the atlas at once, and
    // splitting that across frames would be a mechanism serving one event.
    glyph_staging: gpu.PerFrame(u32),
    glyph_atlas: res.ImageHandle,
    // What `Options.interface_font` opened. Null when it asked for none, when
    // the host had no font to give, and when the one it named did not open.
    interface_font: ?font_module.FontId,

    // The overlay's host side: the widget tree's arrays, the façade over them
    // and the translation from what the window says. It names no device, and
    // the memory a frame's geometry goes into is handed to it per frame from
    // the pass above.
    //
    // It is why the engine may not move after `init`, along with the input
    // callbacks: it holds pointers into its own fields.
    ui: ui_module.Host,
    // Exactly one frame owner is initialized; frame zero owns no reference resources.
    renderer: ?gpu.Renderer,
    frame3d: ?*gpu.Frame3D.Frame,
    frame_zero_shadow: FrameZeroShadow,
    frame_zero_overhead: FrameZeroOverhead,
    materials: gpu.MaterialStorage,
    // FSR, when built and asked for (`Options.upscaler`).
    fsr_state: FsrState,

    camera: scene.Camera,
    previous_view_projection: ?zm.Mat,
    // Where the cloud layer stood over the ground on the last frame drawn
    // (`gpu.Clouds.offset`), for how far the cloud pass moves its history.
    previous_cloud_offset: [2]f32,
    // This frame's sub-pixel offset in the framebuffer's device coordinates,
    // which the camera block and the occlusion pass both carry.
    frame_jitter: [2]f32,
    look: Look,
    sun: ?Sun,

    // Set when the maps no longer describe what the scene casts: a level was
    // installed, or a setting the bake reads changed. Every cascade is baked
    // again, one per frame, and nothing is faded across it.
    shadow_dirty: bool,
    sun_cascade_widths: [scene.max_sun_cascades - 1]f32,
    sun_cascade_count: u32,
    // Bakes of each sun cascade since init, nearest first, and of every
    // cascade by what made it wait. Diagnostic: a window's difference says
    // which cascade cost its bakes and why.
    sun_cascade_bakes: [gpu.max_sun_cascades]u64,
    sun_bake_reasons: std.EnumArray(scene.SunCascadeBakeReason, u64),
    // What the previous frame decided, so the off-to-on edge is detectable. A
    // level or a look can change between any two frames.
    shadows_were_on: bool,

    // The local layers `refitLocalShadows` gave out, in layer order, and how
    // many. The light block carries the same prefix and the bake draws through
    // it, so the two cannot be filled from different fits.
    local_matrices: [gpu.max_shadow_layers]gpu.Mat4,
    local_layer_count: usize,
    // Set when the layers changed since the last local bake, as `shadow_dirty`
    // is for the sun's.
    local_shadow_dirty: bool,

    // The indirect-light probe field, once `buildIndirect` made one, and the
    // grid the light block carries to the main pass while it exists.
    probe_field: ?gpu.ProbeField,
    probe_grid: gpu.ProbeGridUniform,
    // Meaningful while `probe_field` is not null.
    indirect_settings: IndirectSettings,
    // The slot that recorded the final slice; only its completed fence makes
    // promotion and reuse of the preparation light buffer safe.
    indirect_completion: ?usize,
    // How long the last `buildIndirect` took on the host, waiting for the
    // device included: the acceleration structures and every settle update.
    indirect_build_ns: u64,
    // One sentinel after the last source also bounds primitive lookups.
    indirect_source_offsets: []usize,
    indirect_lights: [gpu.max_lights]gpu.LightUniform,
    indirect_light_count: usize,
    indirect_lighting: gpu.Probes.Lighting,

    frame_clock: FrameClock,
    // Where the host time of a frame went and how fast the frames came. A
    // component reads its last window rather than being called back, because a
    // rate is a thing to look at when convenient and not an event.
    metrics: FrameMetrics,
    // Null where the device cannot carry a timestamp on the graphics queue, or
    // where nothing asked for one. Absent rather than idle: ten timestamps a
    // frame is device work, and a frame nobody is measuring should not pay it.
    //
    // Apart from `metrics`, which reads no clock and touches no device. Where
    // the marks below go is which passes a frame is made of, and that is this
    // file's answer rather than a measurement's.
    gpu_timer: ?gpu.GpuTimer,
    // The last frame slot's decomposition, read where its fence signalled.
    // Null until a frame has been submitted and come back.
    last_gpu: ?gpu.GpuTimings,
    // What that same slot's frame carried, as the meter measured it. Read at the
    // same point and for the same reason: both are values the device produced,
    // and the fence is where a slot's results are known to exist. Null until a
    // metered frame has come back, and null for good in a run that does not
    // meter.
    last_meter: ?gpu.MeterCells,
    last_probe_inspection: ?gpu.ProbeInspection = null,
    probe_inspection_generation: u64 = 0,
    probe_inspection_requested: bool = false,

    // Which bank of `sky_table_keys` the installed sky's tables are held
    // under, and the split-sum table, built once; null until `setAtmosphere`.
    sky_keys: ?u1,
    sky_brdf: ?gpu.BoundTexture,
    // Which of `cloud_keys` holds the installed cloud textures; null while
    // the scene set holds the black fallbacks.
    cloud_bank: ?u1,
    high_cloud_bank: ?u1,
    star_bank: ?u1,
    moon_bank: ?u1,
    // Which of `style_texture_keys` holds the style's texture; null while the
    // output reads the black fallback.
    style_texture_bank: ?u1,
    // Frame zero's fog volumes as the light block carries them, and how many
    // the fog pass marches through.
    fog_rows: FogRows,
    fog_count: u32,
    moon_glow_bank: ?u1,
    star_field: ?gpu.StarField,
    // Frames that reached `record`. Not the presented count: a present that
    // fails leaves the frame recorded, and everything the recording counted
    // happened either way.
    recorded_frames: u64,
    presented_frames: u64,

    pub fn requestProbeInspection(self: *Engine) !void {
        _ = try self.referenceRenderer();
        if (self.probe_grid.enabled != 0) self.probe_inspection_requested = true;
    }

    // Initialization is in place because native callbacks retain &self.input.
    // The engine must not move after the window captures that address.
    pub fn init(self: *Engine, allocator: Allocator, options: Options) !void {
        try self.initDevice(allocator, options);
        errdefer self.deinit();
        try self.initRenderer(null);
    }

    // Builds the window, device and the shared resources an application may use
    // to construct a descriptor set layout and the storage behind its set. Any
    // shader slices and entry names in `options` remain borrowed until
    // `initRenderer` returns.
    pub fn initDevice(self: *Engine, allocator: Allocator, options: Options) !void {
        const morph_capacity: gpu.MorphCapacity = .{
            .meshes = @max(options.morph_capacity.meshes, 1),
            .weights = @max(options.morph_capacity.weights, 1),
        };

        self.allocator = allocator;
        self.renderer = null;
        self.frame3d = null;
        self.io_threaded = .init(allocator, .{});
        errdefer self.io_threaded.deinit();
        self.io = self.io_threaded.io();
        self.clock = .init(self.io);

        self.platform_host = try .init();
        errdefer self.platform_host.deinit();
        self.window = try self.platform_host.createWindow(.{
            .preferred = options.extent,
            .title = options.title,
            .app_id = options.app_id,
        });
        errdefer self.window.deinit();

        // The compositor tells a client its size and nothing here can ask.
        // Without reading those events the swapchain keeps the extent it was
        // created with, and the camera's aspect stops matching the window.
        self.input = try .init(
            allocator,
            self.clock,
            platform.initial_event_capacity,
            platform.max_event_capacity,
        );
        errdefer self.input.deinit();
        self.window.captureInput(&self.input);

        self.context = try .init(allocator, options.title, self.platform_host.nativeDisplay());
        errdefer self.context.deinit();

        self.surface = try .init(&self.context, self.window.nativeHandles());
        errdefer self.surface.deinit(&self.context);

        self.swapchain = try .init(
            &self.context,
            self.surface,
            allocator,
            options.extent,
            options.present,
            .ignored,
        );
        errdefer self.swapchain.deinit();

        var created: usize = 0;
        errdefer for (self.frames[0..created]) |frame| frame.deinit(&self.context);
        for (&self.frames) |*frame| {
            frame.* = try .init(&self.context);
            created += 1;
        }

        self.memory = try .init(&self.context, allocator, self.io, .{
            .device_buffer_block_size = 64 << 20,
            .device_image_block_size = 64 << 20,
            .upload_buffer_block_size = 16 << 20,
            .readback_buffer_block_size = 8 << 20,
        });
        errdefer _ = self.memory.deinit();

        // One pool for the whole run: every level, the fallbacks and the
        // environments draw on it in turn, and it is reclaimed by whichever
        // transfer finishes.
        self.staging = try .init(&self.context, &self.memory, allocator, .{});
        errdefer self.staging.deinit();

        self.setup_pool = try .init(&self.context);
        errdefer self.setup_pool.deinit(&self.context);

        // One list per frame slot, so a resource released mid-frame is destroyed
        // once the slot that could still be reading it comes round again.
        self.retirement = try .init(allocator, frames_in_flight);
        errdefer self.retirement.deinit(allocator);

        var cache_setup: gpu.Transfer = try .begin(&self.context, self.setup_pool.handle, &self.staging);
        self.textures = try .init(
            &self.context,
            &self.memory,
            allocator,
            &cache_setup,
            &self.retirement,
        );
        errdefer _ = self.textures.deinit();
        try cache_setup.finish();
        cache_setup.deinit();

        self.samplers = .init(&self.context);
        errdefer self.samplers.deinit(allocator);
        self.output_sampler = try self.samplers.get(allocator, .{
            .address_mode_u = .clamp_to_edge,
            .address_mode_v = .clamp_to_edge,
        });

        // Built even for a run whose models have no morph targets: it owns a
        // pipeline and a descriptor pool rather than per-model state, and a pass
        // created conditionally would be a second path through the frame loop
        // that the sample corpus barely exercises.
        self.morph_pass = try .init(
            &self.context,
            &self.memory,
            allocator,
            frames_in_flight,
            morph_capacity,
            shaders.morph,
            &self.retirement,
        );
        errdefer self.morph_pass.deinit();

        // Zero means none, and none is served by the smallest ring the modules
        // below will build. Normalized once before the phase boundary so the
        // renderer and material storage cannot disagree about the capacity the
        // application requested.
        // Rejected rather than clamped. A scale is a decision about how the
        // frame is spent, and an application that computed a nonsense one has a
        // defect that silently drawing at some other resolution would hide.
        // The first comparison is written against zero rather than as a range
        // so that a NaN fails it.
        if (!(options.render_scale > 0) or options.render_scale > 1)
            return error.InvalidRenderScale;
        if (options.pixel_art) |art| {
            if (art.min_height == 0 or options.render_scale != 1 or options.frame_renderer != .frame_zero)
                return error.InvalidPixelArt;
        }

        self.sun_cascade_widths = options.sun_cascade_widths;
        self.sun_cascade_count = options.sun_cascade_count;
        self.sun_cascade_bakes = @splat(0);
        self.sun_bake_reasons = .initFill(0);
        self.renderer_options = .{
            .frame_renderer = options.frame_renderer,
            .render_scale = options.render_scale,
            .pixel_art = options.pixel_art,
            .frame_capacity = .{
                .instances = @max(options.frame_capacity.instances, 1),
                .joints = @max(options.frame_capacity.joints, 1),
            },
            .material_capacity = @max(options.material_capacity, 1),
            .shadow_map_size = options.shadow_map_size,
            .sun_coarse_map_size = options.sun_coarse_map_size,
            .local_shadow_maps = .{
                .map_size = options.local_shadow_map_size,
                .layers = options.local_shadow_layers,
            },
            .ui_capacity = options.ui_capacity,
            .ui_widgets = options.ui_widgets,
            .font_capacity = options.font_capacity,
            .interface_font = options.interface_font,
            .fps_window_ns = options.fps_window_ns,
            .gpu_timing = options.gpu_timing,
            .metering = options.metering,
            .atmosphere = options.atmosphere,
            .clouds = options.clouds,
            .temporal = options.temporal,
            .upscaler = options.upscaler,
            .fsr_fp16 = options.fsr_fp16,
            .scene_shading = options.scene_shading,
            .background_shader = options.background_shader,
            .post_shader = options.post_shader,
        };
        self.init_phase = .device;
    }

    // Completes the engine with pipelines built against the application's set
    // layout. A failed attempt leaves the device phase intact and may be retried.
    pub fn initRenderer(self: *Engine, scene_extra_layout: ?gpu.vk.DescriptorSetLayout) !void {
        if (self.init_phase != .device) return error.RendererAlreadyInitialized;
        const allocator = self.allocator;
        const options = self.renderer_options;
        if (options.frame_renderer == .frame_zero and
            (scene_extra_layout != null or options.metering or options.atmosphere or options.clouds or
                options.temporal or options.upscaler == .fsr or options.scene_shading != null or
                options.background_shader != null or options.post_shader != null)) return error.ReferenceFrameOnly;

        // The engine's table with the application-owned look substitutions.
        // Geometry placement, depth coverage and pass layouts remain the
        // renderer's; surface radiance and the background may be authored by
        // the game.
        var renderer_shaders = shaders.renderer;
        if (options.frame_renderer == .reference) {
            renderer_shaders.scene_extra_layout = scene_extra_layout;
            renderer_shaders.scene_shading = options.scene_shading;
            if (options.metering) renderer_shaders.meter = shaders.meter;
            if (options.atmosphere) renderer_shaders.atmosphere = shaders.atmosphere;
            if (options.clouds) renderer_shaders.clouds = shaders.clouds;
            if (options.temporal) renderer_shaders.temporal = shaders.temporal;
            if (options.upscaler == .fsr) renderer_shaders.temporal_writer = .external;
            if (options.background_shader) |background| renderer_shaders.sky = background;
            if (options.post_shader) |present| renderer_shaders.post = present;
        }

        const extent = self.renderExtent();
        self.renderer = null;
        if (options.frame_renderer == .reference) self.renderer = try gpu.Renderer.init(
            &self.context,
            &self.memory,
            allocator,
            .{ .width = extent.width, .height = extent.height },
            outputExtent(self.swapchain.currentExtent()),
            frames_in_flight,
            options.frame_capacity,
            options.material_capacity,
            self.swapchain.surface_format.format,
            self.output_sampler,
            options.shadow_map_size,
            options.sun_coarse_map_size,
            options.local_shadow_maps,
            renderer_shaders,
        );
        errdefer if (self.renderer) |*renderer| {
            renderer.deinit();
            self.renderer = null;
        };

        self.frame3d = null;
        if (options.frame_renderer == .frame_zero) {
            const frame3d = try allocator.create(gpu.Frame3D.Frame);
            errdefer allocator.destroy(frame3d);
            try frame3d.init(&self.context, &self.memory, allocator, .{
                .frames = frames_in_flight,
                .capacity = .{ .instances = options.frame_capacity.instances, .joints = options.frame_capacity.joints },
                .material_capacity = options.material_capacity,
                .render_extent = .{ .width = extent.width, .height = extent.height },
                .present_format = self.swapchain.surface_format.format,
                .output_sampler = self.output_sampler,
                .shaders = .{ .surfaces = shaders.frame3d_opaque, .shadow = shaders.frame3d_shadow, .sky = shaders.frame3d_sky, .output = shaders.frame3d_output, .fog = shaders.frame3d_fog },
            });
            self.frame3d = frame3d;
        }
        errdefer if (self.frame3d) |frame3d| {
            frame3d.deinit();
            allocator.destroy(frame3d);
            self.frame3d = null;
        };
        self.frame_zero_shadow = .{};
        self.frame_zero_overhead = .{};

        self.fsr_state = .{};
        if (options.frame_renderer == .reference and options.temporal and options.upscaler == .fsr) {
            if (comptime fsr_available) {
                self.fsr_state.upscaler = try self.createUpscaler();
            } else {
                log.err("FSR was asked for, but the engine was built without it (zig build -Dfsr)", .{});
                return error.FsrNotBuilt;
            }
        }
        errdefer if (comptime fsr_available) {
            if (self.fsr_state.upscaler) |upscaler| upscaler.deinit();
        };

        self.materials = try .init(&self.context, &self.memory, options.material_capacity);
        errdefer self.materials.deinit();

        // After the renderer, because the pipeline is built against the format
        // the swapchain chose, and that is the image the overlay is composited
        // onto rather than the HDR target the scene writes.
        self.ui_pass = try .init(
            &self.context,
            &self.memory,
            allocator,
            frames_in_flight,
            options.ui_capacity,
            shaders.ui,
            self.swapchain.surface_format.format,
        );
        errdefer self.ui_pass.deinit();

        // The texture cache's white texel, registered rather than created: it is
        // already uploaded, already pinned and never released, and a solid fill
        // is a draw that samples it.
        const white = try self.textures.fallback(.white, .{});
        if (self.renderer) |*renderer| {
            // The cloud slots are written before any frame can record; with no
            // textures the layer's period is zero and no shader reads them.
            renderer.setClouds(.{
                .map = try self.textures.fallback(.black, gpu.cloudMapSampler),
                .shape = try self.textures.fallback(.black_volume, gpu.cloudMapSampler),
                .detail = try self.textures.fallback(.black_volume, gpu.cloudMapSampler),
                .flow = try self.textures.fallback(.black_volume, gpu.cloudMapSampler),
            });
            // Black fibres keep 0.65 of the strands at the default contrast
            // until the application installs both baked textures.
            const high_fallback = try self.textures.fallback(.black, gpu.highCloudMapSampler);
            renderer.setHighClouds(high_fallback, high_fallback);
            renderer.setMoonMap(try self.textures.fallback(.white, gpu.moonMapSampler));
            renderer.setStarMap(try self.textures.fallback(.black, gpu.starMapSampler));
            // Black is (0, 0, 0, 1): no cloud's light and the whole sky through.
            if (renderer.clouds == null)
                renderer.setCloudLayer(try self.textures.fallback(.black, .{})) catch unreachable;
        }
        if (self.frame3d) |frame3d| {
            frame3d.sky.setMoonMap(try self.textures.fallback(.white, gpu.moonMapSampler));
            frame3d.sky.setStarSky(try self.textures.fallback(.black_cube, gpu.Frame3D.star_sky_sampler));
            frame3d.sky.setMoonGlow(try self.textures.fallback(.black_volume, gpu.Frame3D.moon_glow_sampler));
            frame3d.output.setTexture(try self.textures.fallback(.black, gpu.Frame3D.texture_sampler));
        }
        self.ui_white = try self.ui_pass.registry.add(
            &self.context,
            allocator,
            white.view,
            white.sampler,
            .coverage,
        );

        self.fonts = try .init(allocator, options.font_capacity);
        errdefer self.fonts.deinit(allocator);

        const atlas_size = options.font_capacity.atlas_size;
        self.glyph_image = try .init(&self.context, &self.memory, .{
            .width = atlas_size,
            .height = atlas_size,
            .format = .r8g8b8a8_unorm,
            .usage = .{ .sampled_bit = true, .transfer_dst_bit = true },
            // No swizzle. A glyph measured per colour stripe stores three
            // different numbers and a fourth for the pixel as a whole, so the
            // channels are read as they are; the atlas writes one coverage into
            // all four when there is only one, which is what the view used to
            // do with a mapping.
        });
        errdefer self.glyph_image.deinit();

        // A quarter of the atlas's bytes, because a copy names a byte offset
        // and `vkCmdCopyBufferToImage` requires a multiple of four: a ring of
        // `u32` carries that alignment in the type rather than in arithmetic
        // this file would have to keep true. Four channels to a texel makes the
        // division exact.
        self.glyph_staging = try .init(
            &self.context,
            &self.memory,
            frames_in_flight,
            @as(usize, atlas_size) * atlas_size * font_module.atlas_channels / 4,
            .{ .transfer_src_bit = true },
        );
        errdefer self.glyph_staging.deinit();

        const glyph_sampler = try self.samplers.get(allocator, .{
            // A glyph quad is snapped to whole pixels and sized in whole
            // texels, so the filter reads texel centres and linear returns what
            // nearest would. Clamping matters more: the atlas has one texel of
            // unwritten padding around every glyph, and a repeat mode would
            // wrap the far edge into it.
            .address_mode_u = .clamp_to_edge,
            .address_mode_v = .clamp_to_edge,
            .mipmap_mode = .nearest,
            .anisotropic = false,
        });
        self.glyph_atlas = try self.ui_pass.registry.add(
            &self.context,
            allocator,
            self.glyph_image.view,
            glyph_sampler,
            .coverage,
        );

        // Into the layout the frame path expects to find it in. Nothing has
        // been copied, so what the image holds is undefined; that is sound
        // because a texel is only ever sampled through a placement, and a
        // placement exists only for a glyph whose rows have been uploaded.
        var atlas_setup: gpu.Transfer = try .begin(&self.context, self.setup_pool.handle, &self.staging);
        self.glyph_image.recordLayoutTransition(
            atlas_setup.commandBuffer(),
            .to_transfer_destination,
        );
        self.glyph_image.recordLayoutTransition(
            atlas_setup.commandBuffer(),
            .toShaderRead(.{ .fragment_shader_bit = true }),
        );
        try atlas_setup.finish();
        atlas_setup.deinit();

        self.interface_font = if (options.interface_font) |wanted|
            try self.openInterfaceFont(wanted)
        else
            null;

        // Over the first slot, which the loop replaces with the slot it is
        // about to fill before anything is appended.
        try self.ui.init(
            allocator,
            options.ui_widgets,
            self.ui_pass.storage(0),
            self.input.inputState().metrics,
            self.ui_white,
        );
        errdefer self.ui.deinit(allocator);

        // Refused rather than faked where the device says a timestamp on this
        // queue is worth nothing: a pool that cannot be written would report
        // every pass as taking no time, which reads like an answer.
        self.gpu_timer = null;
        self.last_gpu = null;
        self.last_meter = null;
        self.last_probe_inspection = null;
        self.probe_inspection_generation = 0;
        self.probe_inspection_requested = false;
        self.sky_keys = null;
        self.sky_brdf = null;
        self.cloud_bank = null;
        self.high_cloud_bank = null;
        self.star_bank = null;
        self.moon_bank = null;
        self.style_texture_bank = null;
        self.fog_rows = @splat(@splat(0));
        self.fog_count = 0;
        self.moon_glow_bank = null;
        self.star_field = null;
        if (options.gpu_timing) {
            const support = self.context.timestampSupport();
            if (support.available()) {
                self.gpu_timer = try .init(&self.context, support, frames_in_flight);
            } else {
                log.warn(
                    "device timings were asked for; this queue reports {d} valid timestamp bits",
                    .{support.valid_bits},
                );
            }
        }
        errdefer if (self.gpu_timer) |*timer| timer.deinit(&self.context);

        self.frame_index = 0;
        self.surface_extent = extent;
        self.swapchain_stale = false;
        self.exit_requested = false;
        self.paused = false;
        self.previous_view_projection = null;
        self.previous_cloud_offset = .{ 0, 0 };
        self.frame_jitter = .{ 0, 0 };
        self.camera = .{
            .anchor = .{ .orbit = .{ .target = @splat(0), .distance = 0.01 } },
            .yaw = -std.math.pi / 4.0,
            .pitch = -0.35,
        };
        self.look = .{};
        self.sun = null;
        self.shadow_dirty = true;
        self.shadows_were_on = false;
        self.local_matrices = undefined;
        self.local_layer_count = 0;
        self.local_shadow_dirty = true;
        self.probe_field = null;
        self.probe_grid = .none;
        self.indirect_settings = undefined;
        self.indirect_completion = null;
        self.indirect_build_ns = 0;
        self.indirect_source_offsets = &.{};
        self.indirect_light_count = 0;
        self.indirect_lighting = .{ .lights = &.{} };
        self.frame_clock = .start(self.clock);
        self.metrics = .init(options.fps_window_ns);
        self.recorded_frames = 0;
        self.presented_frames = 0;
        self.init_phase = .renderer;
    }

    // Vulkan specification, vkDestroyDevice: every use must have completed, and
    // a fence does not establish that. Presentation is queued after the
    // submission a fence covers and still holds the swapchain image and the
    // semaphore it waited on, so the whole device has to drain.
    pub fn deinit(self: *Engine) void {
        self.context.waitIdle() catch |err| {
            log.err("device did not drain during teardown: {t}", .{err});
        };

        switch (self.init_phase) {
            .renderer => {
                if (self.probe_field) |*field| field.deinit();
                self.allocator.free(self.indirect_source_offsets);
                if (self.gpu_timer) |*timer| timer.deinit(&self.context);
                self.materials.deinit();
                if (comptime fsr_available) {
                    if (self.fsr_state.upscaler) |upscaler| upscaler.deinit();
                }
                if (self.star_field) |*field| field.deinit();
                if (self.star_bank) |bank| self.textures.release(star_keys[bank]);
                if (self.moon_bank) |bank| self.textures.release(moon_keys[bank]);
                if (self.style_texture_bank) |bank| self.textures.release(style_texture_keys[bank]);
                if (self.moon_glow_bank) |bank| self.textures.release(moon_glow_keys[bank]);
                if (self.frame3d) |frame3d| {
                    frame3d.deinit();
                    self.allocator.destroy(frame3d);
                }
                if (self.renderer) |*renderer| renderer.deinit();
                if (self.sky_keys) |bank| {
                    self.textures.release(sky_table_keys[bank].transmittance);
                    self.textures.release(sky_table_keys[bank].multiple);
                }
                if (self.sky_brdf != null) self.textures.release(sky_brdf_key);
                if (self.high_cloud_bank) |bank| {
                    self.textures.release(high_cloud_keys[bank]);
                    self.textures.release(high_fibre_keys[bank]);
                }
                if (self.cloud_bank) |bank| for (cloud_keys[bank]) |key| self.textures.release(key);
                self.ui_pass.deinit();
                self.ui.deinit(self.allocator);
                // After the pass, whose registry held the view and the sampler
                // these two are, and after the drain at the top of this
                // function, which is what makes destroying an image the last
                // frame sampled correct.
                self.glyph_staging.deinit();
                self.glyph_image.deinit();
                self.fonts.deinit(self.allocator);
            },
            .device => {},
        }
        self.morph_pass.deinit();
        self.samplers.deinit(self.allocator);
        // Both report whether anything was still held, and the answer is a
        // return value nothing else can see. A reference outstanding here is an
        // image the run never gave back, and device memory is the one
        // allocation a host leak check does not cover.
        if (self.textures.deinit() == .leak) log.err("texture references outstanding", .{});
        // After the cache, because releasing anything it still held would have
        // gone here. The device drained at the top of this function, which is
        // what makes destroying the remainder correct: at teardown there is no
        // later frame for it to wait for.
        //
        // Nothing is reported. A run that changed levels in its last frames ends
        // with resources still queued, which is the type working rather than a
        // fault, and a warning that fires on every clean exit is one nobody
        // reads.
        self.retirement.deinit(self.allocator);
        self.setup_pool.deinit(&self.context);
        self.staging.deinit();
        if (self.memory.deinit() == .leak) log.err("device memory leaked", .{});

        for (self.frames) |frame| frame.deinit(&self.context);
        self.swapchain.deinit();
        self.surface.deinit(&self.context);
        self.context.deinit();

        self.window.deinit();
        self.input.deinit();
        self.platform_host.deinit();
        self.io_threaded.deinit();
        self.* = undefined;
    }

    // What a level needs from the device that outlives it.
    pub fn deps(self: *Engine) level_module.Deps {
        return .{
            .io = self.io,
            .clock = self.clock,
            .context = &self.context,
            .memory = &self.memory,
            .staging = &self.staging,
            .setup_pool = &self.setup_pool,
            .textures = &self.textures,
            .morph_pass = &self.morph_pass,
        };
    }

    // Installs a level and points the camera at it.
    //
    // The sun is resolved here rather than per frame because it is a function of
    // the level's extent and the lights, and neither moves inside a frame. Set
    // `look.lights` before calling: what lights a scene is the application's,
    // and the fit is taken from the block the shader will read rather than from
    // a second copy of it.
    pub fn install(
        self: *Engine,
        level: *const Level,
        model: *const @import("lenore-gltf").importer.Model,
    ) !void {
        try level.install(model, if (self.frame3d) |frame| .{ .frame_zero = frame } else .{ .reference = try self.referenceRenderer() }, &self.materials, &self.textures);
        self.frame_zero_shadow = .{};
        self.frame_zero_overhead = .{};

        self.sun = null;
        // Until the application refits from its camera, the cascades are
        // centred on the scene.
        if (self.frame3d == null) try self.refitSun(level.world.bounds, level.world.sphere.centre);
        _ = self.frameCamera(level.world.sphere);
    }

    // Releases a level and returns the device to a state a different one can be
    // installed into.
    //
    // Three things outlive a level and hold something of it. The prepass keeps a
    // registration and a destination buffer per morphed mesh; the renderer keeps
    // a record per material and descriptor sets pointing at that level's images;
    // the caches hold the images themselves. All three are given back here.
    //
    // The drain is for the meshes, and only for them. Images and the prepass's
    // destinations go to the frame ring; `Mesh.deinit` still destroys up to six
    // buffers inline, and any of them may be one a submitted frame is reading.
    //
    // It stays that way by decision rather than by omission. Meshes are
    // destroyed here and on a failed load, both inside a level change, which is
    // already a moment of reading files and compressing textures; a drain there
    // is not where stutter comes from. Retiring them would mean changing
    // `OwningStorage`, whose stated contract is that it destroys what it holds,
    // to buy nothing that can be measured.
    pub fn unload(self: *Engine, level: *Level) void {
        self.context.waitIdle() catch |err| {
            log.err("device did not drain before unloading: {t}", .{err});
        };
        self.morph_pass.reset();
        if (self.renderer) |*renderer| renderer.clearMaterials();
        if (self.frame3d) |frame3d| frame3d.clearMaterials();
        self.frame_zero_shadow = .{};
        self.frame_zero_overhead = .{};
        level.deinit(&self.textures);
        self.sun = null;
        // Nothing is installed, so nothing can be recorded until something is.
        // `Renderer.plan` enforces that on its own account; this is the map's
        // half of the same statement.
        self.shadow_dirty = true;
        // The layers were fitted to lights in that level's block, which the
        // caller replaces with the next level's.
        self.local_layer_count = 0;
        self.local_shadow_dirty = true;
        // Traced against that level's geometry. The drain above is what makes
        // destroying it here correct.
        self.dropIndirect();
    }

    // Installs the physical sky. The host's transport tables are uploaded as
    // they are (one source for the light the application computes and the sky
    // the device draws), the split-sum table is built the first time, and the
    // scene's environment becomes a black diffuse cube, the cube the
    // atmosphere is drawn into, and that table. While installed it takes
    // precedence over any environment a level installs, and the ambient's
    // reflected share is zeroed each frame, since the cube holds the sky. Where
    // the sun stands is `relightSky`'s.
    //
    // A load-time call: it waits for the device. A sky installed again uploads
    // under the other of two banks of keys, so the tables in use stay
    // acquired until their replacements are in place.
    //
    // RGBA32F for the tables, which keeps the host's f32 values whole; the
    // alpha is unused. The cube is RGBA16F and the split-sum table RG16F.
    pub fn setAtmosphere(self: *Engine, atmosphere: scene.Atmosphere, tables: *const scene.Tables) !void {
        const renderer = try self.referenceRenderer();
        if (renderer.atmosphere_shader == null) return error.AtmosphereDisabled;
        try atmosphere.validate();
        try self.context.waitIdle();
        const bank: u1 = if (self.sky_keys) |old| old ^ 1 else 0;
        const keys = sky_table_keys[bank];

        // Staging for the larger table; the smaller is written into its front.
        const pixels = try self.allocator.alloc([4]f32, 256 * 64);
        defer self.allocator.free(pixels);
        var transfer: gpu.Transfer = try .begin(&self.context, self.setup_pool.handle, &self.staging);
        defer transfer.deinit();

        try rgba(pixels, &tables.transmittance_lut);
        const transmittance = try self.textures.acquireRaw(keys.transmittance, .{
            .width = 256,
            .height = 64,
            .bytes = std.mem.sliceAsBytes(pixels),
        }, .r32g32b32a32_sfloat, gpu.environmentSampler, &transfer);
        errdefer if (!transfer.abandoned()) self.textures.release(keys.transmittance);

        try rgba(pixels[0 .. 32 * 32], &tables.multiple_scattering_lut);
        const multiple = try self.textures.acquireRaw(keys.multiple, .{
            .width = 32,
            .height = 32,
            .bytes = std.mem.sliceAsBytes(pixels[0 .. 32 * 32]),
        }, .r32g32b32a32_sfloat, gpu.environmentSampler, &transfer);
        errdefer if (!transfer.abandoned()) self.textures.release(keys.multiple);

        var brdf = self.sky_brdf;
        if (brdf == null) {
            const table = try self.allocator.create(scene.split_sum.Table);
            defer self.allocator.destroy(table);
            scene.split_sum.build(table);
            brdf = try self.textures.acquireRaw(sky_brdf_key, .{
                .width = scene.split_sum.size,
                .height = scene.split_sum.size,
                .bytes = std.mem.asBytes(table),
            }, .r16g16_sfloat, gpu.environmentSampler, &transfer);
        }
        errdefer if (self.sky_brdf == null and !transfer.abandoned()) self.textures.release(sky_brdf_key);
        try transfer.finish();

        var environment = try gpu.Environment.neutral(&self.textures);
        environment.lut = brdf.?;
        try renderer.setAtmosphere(atmosphereParameters(atmosphere), transmittance, multiple, environment);

        if (self.sky_keys) |old| {
            self.textures.release(sky_table_keys[old].transmittance);
            self.textures.release(sky_table_keys[old].multiple);
        }
        self.sky_keys = bank;
        self.sky_brdf = brdf;
        self.look.background = .environment;
    }

    // `gpu.AtmosphereParameters`' rows, in the order its comment lists them.
    // The viewer stands at the reference's offset above the ground, taken as
    // the f32 difference of the two radii, which is the altitude the host's
    // march starts from too.
    fn atmosphereParameters(a: scene.Atmosphere) gpu.AtmosphereParameters {
        return .{ .rows = .{
            .{ a.bottom_radius, a.top_radius, a.rayleigh_scale_height, a.mie_scale_height },
            .{ a.rayleigh_scattering[0], a.rayleigh_scattering[1], a.rayleigh_scattering[2], 0 },
            .{ a.mie_scattering[0], a.mie_scattering[1], a.mie_scattering[2], 0 },
            .{ a.mie_extinction[0], a.mie_extinction[1], a.mie_extinction[2], 0 },
            .{ a.ozone_absorption[0], a.ozone_absorption[1], a.ozone_absorption[2], 0 },
            .{ a.ozone_layer_width, a.ozone_linear_0, a.ozone_constant_0, a.ozone_linear_1 },
            .{ a.ozone_constant_1, a.aerosol, a.ozone, a.mie_g },
            .{ a.sky_samples_min, a.sky_samples_max, (a.bottom_radius + scene.planet_radius_offset) - a.bottom_radius, 0 },
            .{ a.ground_albedo[0], a.ground_albedo[1], a.ground_albedo[2], 0 },
            .{ a.bottom_radius + a.airglow_bottom, a.bottom_radius + a.airglow_top, a.airglow_field, 0 },
        } };
    }

    // A host table's RGB texels as RGBA, row by row, refusing anything a
    // transport table cannot hold.
    fn rgba(out: [][4]f32, table: anytype) error{InvalidAtmosphereTables}!void {
        var index: usize = 0;
        for (table) |row| for (row) |texel| {
            for (texel) |c| if (!std.math.isFinite(c) or c < 0) return error.InvalidAtmosphereTables;
            out[index] = .{ texel[0], texel[1], texel[2], 1 };
            index += 1;
        };
    }

    // Installs the low cloud layer's textures, which `Look.clouds` then
    // places: the weather map `map_side` texels square, the shape, detail and
    // flow volumes their sides cubed, all RGBA8 with x fastest (`lenore-scene`'s
    // `clouds` bakes them). A load-time call that waits for the device; the
    // textures in use stay acquired until their replacements are in.
    pub fn setClouds(self: *Engine, textures: CloudTextures) !void {
        const renderer = try self.referenceRenderer();
        const sides = [4]u32{ textures.map_side, textures.shape_side, textures.detail_side, textures.flow_side };
        const depths = [4]u32{ 1, textures.shape_side, textures.detail_side, textures.flow_side };
        const bytes = [4][]const [4]u8{ textures.map, textures.shape, textures.detail, textures.flow };
        for (sides, depths, bytes) |side, depth, texels| {
            if (side == 0 or texels.len != @as(usize, side) * side * depth) return error.InvalidCloudTextures;
        }
        try self.context.waitIdle();
        const bank: u1 = if (self.cloud_bank) |old| old ^ 1 else 0;
        var transfer: gpu.Transfer = try .begin(&self.context, self.setup_pool.handle, &self.staging);
        defer transfer.deinit();
        var bound: [4]gpu.BoundTexture = undefined;
        var acquired: usize = 0;
        errdefer if (!transfer.abandoned()) for (cloud_keys[bank][0..acquired]) |key| self.textures.release(key);
        for (&bound, cloud_keys[bank], sides, depths, bytes) |*b, key, side, depth, texels| {
            b.* = try self.textures.acquireRaw(key, .{
                .width = side,
                .height = side,
                .depth = depth,
                .bytes = std.mem.sliceAsBytes(texels),
            }, .r8g8b8a8_unorm, gpu.cloudMapSampler, &transfer);
            acquired += 1;
        }
        try transfer.finish();

        renderer.setClouds(.{ .map = bound[0], .shape = bound[1], .detail = bound[2], .flow = bound[3] });
        if (self.cloud_bank) |old| for (cloud_keys[old]) |key| self.textures.release(key);
        self.cloud_bank = bank;
    }

    // Catalogue and map share a frame; only the background reads them.
    // Scene descriptors change after all earlier submissions have finished.
    pub fn setStars(self: *Engine, stars: []const scene.Star, map: StarMap) !void {
        const renderer = try self.referenceRenderer();
        const source: gpu.Raw = .{ .width = map.width, .height = map.height, .bytes = std.mem.sliceAsBytes(map.texels) };
        try gpu.TextureCache.validateRaw(source, .r16g16b16a16_sfloat);
        for (map.texels) |texel| for (texel) |c| {
            if (!std.math.isFinite(c) or c < 0) return error.InvalidStarMap;
        };
        var field = try scene.stars.build(self.allocator, stars, 128, std.math.degreesToRadians(0.5));
        defer field.deinit(self.allocator);
        var densest: u32 = 0;
        for (field.offsets[0 .. field.offsets.len - 1], field.offsets[1..]) |first, end| densest = @max(densest, end - first);
        std.log.info("star field: {d} stars, densest cell {d} records (shader cap 160)", .{ stars.len, densest });
        try self.context.waitIdle();
        var uploaded = try gpu.StarField.init(&self.context, &self.memory, std.mem.sliceAsBytes(field.offsets), std.mem.sliceAsBytes(field.stars));
        errdefer uploaded.deinit();
        const bank: u1 = if (self.star_bank) |old| old ^ 1 else 0;
        var transfer: gpu.Transfer = try .begin(&self.context, self.setup_pool.handle, &self.staging);
        defer transfer.deinit();
        const bound = try self.textures.acquireRaw(star_keys[bank], source, .r16g16b16a16_sfloat, gpu.starMapSampler, &transfer);
        errdefer if (!transfer.abandoned()) self.textures.release(star_keys[bank]);
        try transfer.finish();
        renderer.setStars(&uploaded, bound);
        if (self.star_field) |*old| old.deinit();
        if (self.star_bank) |old| self.textures.release(star_keys[old]);
        self.star_field = uploaded;
        self.star_bank = bank;
        self.look.stars.cells_per_face = field.cells_per_face;
        self.look.stars.count = @intCast(stars.len);
    }

    // Installs producer-filtered high strands and fibres at load time. Both banks stay
    // alive until the upload finishes and the idle scene set can be written.
    pub fn setHighClouds(self: *Engine, texture: HighCloudTexture) !void {
        const renderer = try self.referenceRenderer();
        const source: gpu.Raw = .{
            .width = texture.side,
            .height = texture.side,
            .levels = texture.levels,
            .bytes = std.mem.sliceAsBytes(texture.texels),
        };
        const fibre_source: gpu.Raw = .{
            .width = texture.fibre_side,
            .height = texture.fibre_side,
            .levels = texture.fibre_levels,
            .bytes = std.mem.sliceAsBytes(texture.fibres),
        };
        try gpu.TextureCache.validateRaw(source, .r8g8b8a8_unorm);
        try gpu.TextureCache.validateRaw(fibre_source, .r8g8b8a8_unorm);
        try self.context.waitIdle();
        const bank: u1 = if (self.high_cloud_bank) |old| old ^ 1 else 0;
        var transfer: gpu.Transfer = try .begin(&self.context, self.setup_pool.handle, &self.staging);
        defer transfer.deinit();
        const bound = try self.textures.acquireRaw(high_cloud_keys[bank], source, .r8g8b8a8_unorm, gpu.highCloudMapSampler, &transfer);
        errdefer if (!transfer.abandoned()) self.textures.release(high_cloud_keys[bank]);
        const fibres = try self.textures.acquireRaw(high_fibre_keys[bank], fibre_source, .r8g8b8a8_unorm, gpu.highCloudMapSampler, &transfer);
        errdefer if (!transfer.abandoned()) self.textures.release(high_fibre_keys[bank]);
        try transfer.finish();
        renderer.setHighClouds(bound, fibres);
        if (self.high_cloud_bank) |old| {
            self.textures.release(high_cloud_keys[old]);
            self.textures.release(high_fibre_keys[old]);
        }
        self.high_cloud_bank = bank;
    }

    // The night sky's airglow in the installed sky: `zenith` is the radiance
    // it shows straight up before extinction, in the cube's units and not
    // scaled by the sun (`scene.airglowRadiance`). Zero, the default, is none.
    // The next frame draws the cube again.
    pub fn setAirglow(self: *Engine, zenith: [3]f32) !void {
        const renderer = try self.referenceRenderer();
        if (renderer.atmosphere_shader == null) return error.AtmosphereDisabled;
        try renderer.setAirglow(zenith);
    }

    // Moves the sun in the installed sky: the next frame draws the cube again,
    // before its main pass samples it. `toward_sun` need not be of unit
    // length and `top` is the sun's irradiance above the atmosphere; a
    // direction that is zero or not finite, or a negative irradiance, is
    // refused and the sky keeps its sun.
    pub fn relightMoon(self: *Engine, toward_moon: [3]f32, top: f32) !void {
        const renderer = try self.referenceRenderer();
        try renderer.relightMoon(.{ .toward_sun = toward_moon, .top = top });
    }

    // RGBA8 sRGB albedo, longitude zero at the centre column and north up.
    // Descriptor replacement and release happen only after all readers finish.
    pub fn setMoonMap(self: *Engine, width: u32, height: u32, texels: []const u8) !void {
        if (self.frame3d == null) _ = try self.referenceRenderer();
        const source: gpu.Raw = .{ .width = width, .height = height, .bytes = texels };
        try gpu.TextureCache.validateRaw(source, .r8g8b8a8_srgb);
        try self.context.waitIdle();
        const bank: u1 = if (self.moon_bank) |old| old ^ 1 else 0;
        var transfer: gpu.Transfer = try .begin(&self.context, self.setup_pool.handle, &self.staging);
        defer transfer.deinit();
        const bound = try self.textures.acquireRaw(moon_keys[bank], source, .r8g8b8a8_srgb, gpu.moonMapSampler, &transfer);
        errdefer if (!transfer.abandoned()) self.textures.release(moon_keys[bank]);
        try transfer.finish();
        if (self.frame3d) |frame3d| frame3d.sky.setMoonMap(bound) else self.renderer.?.setMoonMap(bound);
        if (self.moon_bank) |old| self.textures.release(moon_keys[old]);
        self.moon_bank = bank;
    }

    // The texture a game's own composition reads (`compose.slang`): a palette,
    // a colour table. Replaces any earlier one. Descriptor replacement and
    // release happen only after all readers finish.
    pub fn setStyleTexture(self: *Engine, source: gpu.Raw, format: gpu.vk.Format) !void {
        const frame3d = self.frame3d orelse return error.FrameZeroOnly;
        try self.context.waitIdle();
        const bank: u1 = if (self.style_texture_bank) |old| old ^ 1 else 0;
        var transfer: gpu.Transfer = try .begin(&self.context, self.setup_pool.handle, &self.staging);
        defer transfer.deinit();
        const bound = try self.textures.acquireRaw(style_texture_keys[bank], source, format, gpu.Frame3D.texture_sampler, &transfer);
        errdefer if (!transfer.abandoned()) self.textures.release(style_texture_keys[bank]);
        try transfer.finish();
        frame3d.output.setTexture(bound);
        if (self.style_texture_bank) |old| self.textures.release(style_texture_keys[old]);
        self.style_texture_bank = bank;
    }

    // The level's fog volumes for frame zero's fog pass as the engine's fog
    // shader reads them, at most `scene.fog_volume.capacity`; an empty slice
    // clears them. Replaces any earlier set from the next frame's light block
    // on.
    pub fn setFogVolumes(self: *Engine, volumes: []const scene.fog_volume.Volume) !void {
        comptime std.debug.assert(@sizeOf(scene.fog_volume.Texels) <= @sizeOf(FogRows));
        if (self.frame3d == null) return error.FrameZeroOnly;
        var packed_rows: scene.fog_volume.Texels = undefined;
        try scene.fog_volume.pack(volumes, &packed_rows);
        self.fog_rows = @splat(@splat(0));
        @memcpy(self.fog_rows[0..packed_rows.len], &packed_rows);
        self.fog_count = @intCast(volumes.len);
    }

    // The fog rows as a game's own fog (`build.zig`'s `style`) reads them,
    // packed by the application, and `count`, the volumes its march loops over.
    // The rows past `rows` are cleared. The shader reads a volume's rows by its
    // own stride, so `count` has to agree with what was packed; that much the
    // engine cannot check.
    pub fn setFogRows(self: *Engine, rows: []const [4]f32, count: usize) !void {
        if (self.frame3d == null) return error.FrameZeroOnly;
        if (rows.len > self.fog_rows.len or count > self.fog_rows.len) return error.TooManyFogRows;
        self.fog_rows = @splat(@splat(0));
        @memcpy(self.fog_rows[0..rows.len], rows);
        self.fog_count = @intCast(count);
    }

    // Frame zero's stars and diffuse map, baked into one cube of `extent`
    // texels a side in the catalogue's frame; the look's `star_rotation`
    // turns it with the clock. 2048 puts a texel at about a pixel at 1600
    // rows and 70 degrees, 96 MiB as E5B9G9R9.
    pub fn setStarSky(self: *Engine, stars: []const scene.Star, map: StarMap, extent: u32, gains: scene.star_sky.Gains) !void {
        const frame3d = self.frame3d orelse return error.FrameZeroOnly;
        const faces = try self.allocator.alloc(u32, 6 * @as(usize, extent) * extent);
        defer self.allocator.free(faces);
        try scene.star_sky.bake(self.allocator, faces, extent, stars, .{ .texels = map.texels, .width = map.width, .height = map.height }, gains);
        try self.context.waitIdle();
        const bank: u1 = if (self.star_bank) |old| old ^ 1 else 0;
        var transfer: gpu.Transfer = try .begin(&self.context, self.setup_pool.handle, &self.staging);
        defer transfer.deinit();
        const bound = try self.textures.acquireCube(star_keys[bank], std.mem.sliceAsBytes(faces), extent, 4, .e5b9g9r9_ufloat_pack32, gpu.Frame3D.star_sky_sampler, &transfer);
        errdefer if (!transfer.abandoned()) self.textures.release(star_keys[bank]);
        try transfer.finish();
        frame3d.sky.setStarSky(bound);
        if (self.star_bank) |old| self.textures.release(star_keys[old]);
        self.star_bank = bank;
    }

    // Bakes the moon's glow for a disc drawn at this sine of its angular
    // radius, the value the frame's look draws it at. Frame zero only.
    pub fn setMoonGlow(self: *Engine, sin_radius: f32) !void {
        const frame3d = self.frame3d orelse return error.FrameZeroOnly;
        const G = scene.moon_glow;
        const texels = try self.allocator.alloc([4]f16, G.angles * G.azimuths * G.phases);
        defer self.allocator.free(texels);
        try G.bake(texels, sin_radius);
        const source: gpu.Raw = .{ .width = G.angles, .height = G.azimuths, .depth = G.phases, .bytes = std.mem.sliceAsBytes(texels) };
        try self.context.waitIdle();
        const bank: u1 = if (self.moon_glow_bank) |old| old ^ 1 else 0;
        var transfer: gpu.Transfer = try .begin(&self.context, self.setup_pool.handle, &self.staging);
        defer transfer.deinit();
        const bound = try self.textures.acquireRaw(moon_glow_keys[bank], source, .r16g16b16a16_sfloat, gpu.Frame3D.moon_glow_sampler, &transfer);
        errdefer if (!transfer.abandoned()) self.textures.release(moon_glow_keys[bank]);
        try transfer.finish();
        frame3d.sky.setMoonGlow(bound);
        if (self.moon_glow_bank) |old| self.textures.release(moon_glow_keys[old]);
        self.moon_glow_bank = bank;
    }

    pub fn relightSky(self: *Engine, toward_sun: [3]f32, top: f32) !void {
        const renderer = try self.referenceRenderer();
        try renderer.relightSky(.{ .toward_sun = toward_sun, .top = top });
    }

    // The sky cube's level zero, read back for comparing against the host's
    // model. A cold diagnostic that waits for the device. `output` holds the
    // six faces one after another, each 128 texels square, row major.
    pub fn readSkyCube(self: *Engine, output: [][4]f16) !void {
        const renderer = try self.referenceRenderer();
        if (output.len != 6 * 128 * 128) return error.InvalidSkyReadback;
        try self.context.waitIdle();
        var buffer = try gpu.Buffer.init(&self.context, &self.memory, output.len * 8, .{ .transfer_dst_bit = true }, .readback);
        var release_buffer = true;
        defer if (release_buffer) buffer.deinit();
        var transfer: gpu.Transfer = try .begin(&self.context, self.setup_pool.handle, &self.staging);
        defer transfer.deinit();
        try renderer.recordSkyReadback(transfer.commandBuffer(), &buffer);
        transfer.finish() catch |err| {
            // A failed wait cannot prove that the copy has stopped using this
            // buffer. Device loss is dealt with by the engine's teardown.
            if (transfer.abandoned()) {
                release_buffer = false;
                log.err("sky readback buffer leaked because the copy may still be pending", .{});
            }
            return err;
        };
        const bytes = buffer.mapped() orelse return error.SkyReadbackNotMapped;
        @memcpy(std.mem.sliceAsBytes(output), bytes[0 .. output.len * 8]);
    }

    fn withoutReflected(ambient: gpu.AmbientUniform) gpu.AmbientUniform {
        var kept = ambient;
        kept.reflected = 0;
        return kept;
    }

    // Builds the indirect-light probe field over `settings.bounds` from the
    // triangles of `sources`, settles it under `lighting`, and shows it alone.
    // Replaces a field built before.
    //
    // Synchronous and a load-time cost: the acceleration structures are built
    // and the field updated `settings.iterations` times before this returns.
    // Call it after `install`. The light slice is consumed before returning.
    //
    // Non-fixture meshes of every source are taken as static, at the model's
    // placement composed with the source's matrix, and lit by its material's
    // base colour factor: textures are not sampled by the update.
    pub fn buildIndirect(self: *Engine, sources: []const IndirectSource, settings: IndirectSettings, lighting: gpu.Probes.Lighting) !void {
        const renderer = try self.referenceRenderer();
        if (settings.iterations == 0 or settings.warm_iterations == 0 or settings.max_probes_per_frame == 0 or
            !std.math.isFinite(settings.hysteresis) or settings.hysteresis < 0 or settings.hysteresis >= 1 or
            !std.math.isFinite(settings.max_distance) or settings.max_distance <= 0 or
            std.math.isNan(settings.max_ray_radiance) or settings.max_ray_radiance < 0) return error.InvalidIndirectSettings;
        const started = self.clock.now();
        const grid_fit = try scene.probe_grid.ProbeGrid.fit(settings.bounds, settings.spacing);
        const grid: gpu.ProbeGridUniform = .{
            .origin = grid_fit.origin,
            .spacing = grid_fit.spacing,
            .counts = grid_fit.counts,
            .enabled = 1,
        };

        var triangle_count: usize = 0;
        for (sources) |source| {
            // A fixture sits centimetres from its light; a probe ray landing
            // on it carries that light at 1/d^2.
            for (source.model.meshes) |mesh| {
                if (mesh.fixture) continue;
                triangle_count += if (mesh.indices.len > 0) mesh.indices.len / 3 else mesh.vertices.len / 3;
            }
        }
        const triangles = try self.allocator.alloc(gpu.Probes.Triangle, triangle_count);
        defer self.allocator.free(triangles);
        const offsets = try self.allocator.alloc(usize, sources.len + 1);
        errdefer self.allocator.free(offsets);
        var written: usize = 0;
        for (sources, 0..) |source, source_index| {
            offsets[source_index] = written;
            for (source.model.meshes) |mesh| {
                if (mesh.fixture) continue;
                const colour = source.model.materials[mesh.material].factors.base_colour;
                const corners = if (mesh.indices.len > 0) mesh.indices.len else mesh.vertices.len;
                var corner: usize = 0;
                while (corner + 2 < corners) : (corner += 3) {
                    var points: [3][4]f32 = undefined;
                    for (&points, 0..) |*point, k| {
                        const index = if (mesh.indices.len > 0) mesh.indices[corner + k] else @as(u32, @intCast(corner + k));
                        const p = mesh.vertices[index].position;
                        const world = zm.mul(zm.f32x4(p[0], p[1], p[2], 1), source.matrix);
                        point.* = .{ world[0], world[1], world[2], colour[k] };
                    }
                    triangles[written] = .{ .a = points[0], .b = points[1], .c = points[2] };
                    written += 1;
                }
            }
        }

        offsets[sources.len] = written;

        var field = try gpu.ProbeField.init(
            &self.context,
            &self.memory,
            self.allocator,
            self.setup_pool.handle,
            grid,
            triangles[0..written],
            shaders.probes,
        );
        errdefer field.deinit();
        var key = lighting;
        key.max_distance = settings.max_distance;
        key.max_ray_radiance = settings.max_ray_radiance;
        try field.settle(self.setup_pool.handle, key, settings.iterations, settings.hysteresis, .cold);
        field.shown_alone = true;

        // The previous field may still be read by a frame in flight.
        try self.context.waitIdle();
        self.dropIndirect();
        self.probe_field = field;
        self.indirect_source_offsets = offsets;
        self.rememberIndirectLighting(key);
        renderer.setProbeField(&self.probe_field.?);
        self.probe_grid = grid;
        self.indirect_settings = settings;
        self.indirect_build_ns = self.clock.now() - started;
        log.info("indirect: {d} probes over {d} triangles, {d} updates, {d:.2} s", .{
            grid.probeCount(),
            written,
            settings.iterations,
            @as(f64, @floatFromInt(self.indirect_build_ns)) / std.time.ns_per_s,
        });
    }

    // Settles a new newer key under `lighting` and waits: cold from nothing
    // with `iterations` updates, warm from the newer key with
    // `warm_iterations`. The newer key becomes the older. Cancels a
    // preparation in progress. A stall the length of the settle, for a load or
    // a jump in time.
    //
    // Drains the device first: a frame in flight may still read the light
    // buffer and the working buffers this writes.
    pub fn settleIndirect(self: *Engine, lighting: gpu.Probes.Lighting, mode: gpu.Probes.SettleMode) !void {
        _ = try self.referenceRenderer();
        const field = if (self.probe_field) |*field| field else return error.NoIndirectField;
        try self.context.waitIdle();
        const settings = self.indirect_settings;
        var key = lighting;
        key.max_distance = settings.max_distance;
        key.max_ray_radiance = settings.max_ray_radiance;
        const updates = if (mode == .cold) settings.iterations else settings.warm_iterations;
        const started = self.clock.now();
        try field.settle(self.setup_pool.handle, key, updates, settings.hysteresis, mode);
        self.indirect_completion = null;
        self.rememberIndirectLighting(key);
        log.info("indirect settled ({t}): {d} updates, {d:.2} s", .{
            mode,
            updates,
            @as(f64, @floatFromInt(self.clock.now() - started)) / std.time.ns_per_s,
        });
    }

    // Begins a warm key under `lighting`, recorded over the frames that follow
    // as `look.indirect_progress` says is due. Refused while one is in progress
    // or not yet promoted.
    pub fn prepareIndirect(self: *Engine, lighting: gpu.Probes.Lighting) !void {
        _ = try self.referenceRenderer();
        const field = if (self.probe_field) |*field| field else return error.NoIndirectField;
        var key = lighting;
        key.max_distance = self.indirect_settings.max_distance;
        key.max_ray_radiance = self.indirect_settings.max_ray_radiance;
        try field.prepare(key, self.indirect_settings.warm_iterations, self.indirect_settings.hysteresis);
        self.rememberIndirectLighting(key);
    }

    // No frame in flight may still read the preparation's lights. The caller
    // must drain those readers before abandoning and preparing another key.
    pub fn abandonIndirect(self: *Engine) !void {
        _ = try self.referenceRenderer();
        if (self.probe_field) |*field| field.abandon();
        self.indirect_completion = null;
    }

    fn rememberIndirectLighting(self: *Engine, lighting: gpu.Probes.Lighting) void {
        @memcpy(self.indirect_lights[0..lighting.lights.len], lighting.lights);
        self.indirect_light_count = lighting.lights.len;
        self.indirect_lighting = lighting;
        self.indirect_lighting.lights = &.{};
    }

    pub fn inspectProbeRays(self: *Engine, probe: u32, out: []gpu.ProbeRay) !usize {
        _ = try self.referenceRenderer();
        const field = if (self.probe_field) |*field| field else return error.NoIndirectField;
        var lighting = self.indirect_lighting;
        lighting.lights = self.indirect_lights[0..self.indirect_light_count];
        return field.inspectRays(self.setup_pool.handle, probe, lighting, out);
    }

    pub fn inspectProbeCoefficients(self: *Engine, probe: u32) !gpu.Probes.ProbeCoefficients {
        _ = try self.referenceRenderer();
        const field = if (self.probe_field) |*field| field else return error.NoIndirectField;
        return field.inspectCoefficients(self.setup_pool.handle, probe);
    }

    // Reference field metadata; no installed field yields null in either frame.
    pub fn indirectSourceOf(self: *const Engine, primitive: u32) ?usize {
        const offsets = self.indirect_source_offsets;
        if (offsets.len < 2 or primitive >= offsets[offsets.len - 1]) return null;
        for (offsets[1..], 0..) |end, i| {
            if (primitive < end) return i;
        }
        return null;
    }

    // The prepared key is finished on the device and may be promoted.
    // No installed reference field yields false in either frame.
    pub fn indirectPrepared(self: *const Engine) bool {
        return if (self.probe_field) |*field| field.prepared() else false;
    }

    // The prepared key becomes the newer, the newer the older. The
    // application starts `indirect_blend` again from where the new pair is.
    pub fn promoteIndirect(self: *Engine) !void {
        _ = try self.referenceRenderer();
        const field = if (self.probe_field) |*field| field else return error.NoIndirectField;
        try field.promote();
    }

    // No field: the main pass lights from the ambient again. Only when no
    // frame can be reading it.
    fn dropIndirect(self: *Engine) void {
        if (self.probe_field) |*field| {
            if (self.renderer) |*renderer| renderer.setProbeField(null);
            field.deinit();
            self.probe_field = null;
        }
        self.allocator.free(self.indirect_source_offsets);
        self.indirect_source_offsets = &.{};
        self.probe_grid = .none;
        self.indirect_completion = null;
    }

    // Gives a device resource back, to be destroyed once no frame can be reading
    // it. Takes ownership: the value is moved in and the caller's copy is spent.
    //
    // This is how an application frees a buffer or an image it made itself, and
    // it is correct from any hook. Destroying one directly is correct only where
    // the device happens to be idle, which is true inside a `resize` hook because
    // `recreate` drains first and is true nowhere else the application can see.
    // Nothing in a signature says which is which, so this exists to make the
    // question not arise.
    //
    // Infallible for the reason `TextureCache.release` is: teardown paths have
    // nowhere to report, and what happens when the queue will not take the
    // resource is stated once, at `gpu.retireOrDestroy`.
    pub fn retire(self: *Engine, resource: gpu.RetiredResource) void {
        gpu.retireOrDestroy(&self.retirement, self.allocator, resource);
    }

    // Re-fits the shadow map to the first directional light in the block.
    //
    // Cheap enough to call whenever the sun or the camera may have moved. A
    // cascade whose fit still lines up is kept: it is given a new one only
    // once the sun has turned past `scene.sun_resample_degrees` since its bake
    // or the camera has walked a quarter of its square, so a nudge of either
    // costs nothing.
    //
    // `box` holds everything that casts, props included: the cascades reach
    // back toward the sun to its edge, and the last one covers the sphere
    // around it. `at` is the eye: the near squares are centred ahead of it
    // along the camera's view, on the slice of it each can hold; the
    // camera's position as a rule.
    //
    // The light block itself is the caller's, and moving a light there changes
    // the shading with no fit and no bake at all. Only the maps need this.
    pub fn refitSun(self: *Engine, box: res.Aabb, at: res.Vec3) !void {
        const renderer = try self.referenceRenderer();
        // The first directional light, so the index carried to the device and
        // the direction the fits were built from name the same entry rather
        // than two that agree by order.
        for (self.look.lights, 0..) |light, index| {
            if (light.kind != .directional) continue;
            // Toward the sun, which is what a fit takes; a light's own
            // direction is the way it travels.
            const travel = light.direction;
            const toward: res.Vec3 = .{ -travel[0], -travel[1], -travel[2] };

            var sun: Sun = if (self.sun) |current| current else .{ .index = @intCast(index), .cascades = .{} };
            // Another light's maps are nothing to fade from.
            if (sun.index != index) sun = .{ .index = @intCast(index), .cascades = .{} };
            // The camera's look, for squares centred on what it sees; the
            // eye alone when the camera has no valid projection.
            const view: scene.SunCascadeView = if (self.camera.rayBasis(self.aspect())) |basis| .{
                .eye = at,
                .forward = basis.front,
                .spread = @sqrt(@reduce(.Add, basis.right * basis.right) + @reduce(.Add, basis.up * basis.up)),
            } else |_| .{ .eye = at, .forward = .{ 0, 0, 0 }, .spread = 1 };
            sun.cascades.refitView(box, toward, view, .{
                .widths = self.sun_cascade_widths,
                .count = self.sun_cascade_count,
                .fine_size = renderer.shadowMapSize(),
                .coarse_size = renderer.shadowCoarseMapSize(),
            }) catch |err| {
                // A scene with no extent, or a light with no direction. One
                // light less of a shadow is still a frame, and which one it was
                // is not recoverable from anywhere else.
                log.warn("sun shadow fit rejected: {t}", .{err});
                self.sun = null;
                return;
            };
            self.sun = sun;
            return;
        }
        self.sun = null;
    }

    // Toward the sun from a directional light's entry: its direction is the way
    // the light travels.
    fn towardLight(light: gpu.LightUniform) res.Vec3 {
        return .{ -light.direction[0], -light.direction[1], -light.direction[2] };
    }

    // The sun block for this frame: every cascade baked so far, nearest
    // first, each with its newer and older map and their lookup shifts toward
    // the sun at `toward`. A cascade not yet baked ends the list.
    fn sunBlock(sun: *const Sun, settings: scene.SunShadowSettings, toward: res.Vec3) gpu.SunShadowUniform {
        var block = gpu.SunShadowUniform.off;
        block.strength = settings.clampedStrength();
        block.source_tangent = settings.sourceTangent();
        block.light = sun.index;
        for (sun.cascades.active(), 0..) |*cascade, index| {
            const shown = cascade.shown orelse break;
            const previous = cascade.previous orelse shown;
            const newer = shown.parallax(toward);
            const older: [2]f32 = if (cascade.previous) |fit| fit.parallax(toward) else .{ 0, 0 };
            block.view_projections[index] = gpu.mat4(shown.view_proj);
            block.previous_view_projections[index] = gpu.mat4(previous.view_proj);
            block.parallax[index] = .{ newer[0], newer[1], older[0], older[1] };
            block.shares[index] = cascade.share();
            block.layers[index] = cascade.shownLayer();
            block.previous_layers[index] = cascade.previousLayer();
            block.images[index] = @intFromBool(cascade.image == .coarse);
            block.texels[index] = shown.texel_world_size / shown.lateral_span;
            block.normal_offsets[index] = settings.normalOffsetWorld(&shown);
            block.depth_ratios[index] = shown.depth_span / shown.lateral_span;
            block.count = @intCast(index + 1);
        }
        return block;
    }

    // Gives local shadow layers to the lights at `casting`, which index
    // `lights`, in priority order, and takes them from every other light.
    //
    // `lights` is the array `look.lights` is a view of: the layer each light
    // reads is written into its own entry, so the block the shader reads and
    // the fits the bake draws through come from one call. Call it after
    // changing a casting light, as `refitSun` after moving the sun; a light
    // whose shadow did not change keeps its layer and costs no bake.
    //
    // A light that cannot cast (a kind with no local map, or one the fit
    // refuses) is logged and passed over, and so is one past the layers the
    // engine was built with: one lamp less of a shadow is still a frame.
    pub fn refitLocalShadows(self: *Engine, lights: []gpu.LightUniform, casting: []const usize) !void {
        const renderer = try self.referenceRenderer();
        for (lights) |*light| {
            light.shadow_layer = gpu.no_shadow_layer;
            light.shadow_texel_slope = 0;
        }
        const map_size = renderer.localShadowMapSize();
        const capacity = renderer.localShadowLayers();
        var matrices: [gpu.max_shadow_layers]gpu.Mat4 = undefined;
        var used: u32 = 0;
        for (casting) |index| {
            if (index >= lights.len) {
                log.warn("local shadow requested for light {d} of {d}", .{ index, lights.len });
                continue;
            }
            const light = &lights[index];
            const fit = scene.LocalShadowFit.compute(sceneLightOf(light.*) orelse {
                log.warn("light {d} has no local shadow: kind {t}", .{ index, light.kind });
                continue;
            }, map_size) catch |err| {
                log.warn("local shadow fit rejected for light {d}: {t}", .{ index, err });
                continue;
            };
            if (fit.layers > capacity - used) {
                log.warn("light {d} has no local shadow: {d} of {d} layers given out", .{ index, used, capacity });
                continue;
            }
            for (fit.view_proj[0..fit.layers], matrices[used..][0..fit.layers]) |from, *to| to.* = gpu.mat4(from);
            light.shadow_layer = used;
            light.shadow_texel_slope = fit.texel_slope;
            light.shadow_near = fit.near;
            used += fit.layers;
        }
        if (used != self.local_layer_count or
            !std.mem.eql(u8, std.mem.sliceAsBytes(matrices[0..used]), std.mem.sliceAsBytes(self.local_matrices[0..used])))
        {
            self.local_shadow_dirty = true;
        }
        @memcpy(self.local_matrices[0..used], matrices[0..used]);
        self.local_layer_count = used;
    }

    // Fits the camera around a sphere and returns the distance it stood off at.
    //
    // A vertical field of view narrows horizontally below aspect one, so the
    // distance grows by the inverse aspect there and the same sphere stays
    // inside both axes when a compositor gives the window a portrait extent.
    pub fn frameCamera(self: *Engine, sphere: res.Sphere) f32 {
        const distance = @max(sphere.radius * 3.0 / @min(self.aspect(), 1.0), 0.01);
        self.camera.anchor = .{ .orbit = .{
            .target = .{ sphere.centre[0], sphere.centre[1], sphere.centre[2] },
            .distance = distance,
        } };
        self.camera.projection = .{ .perspective = .{
            .near = @max(distance * 0.01, 1.0e-4),
            .far = distance * 10.0,
        } };
        return distance;
    }

    // What a component lays its UI out against: logical units multiplied by this
    // are framebuffer pixels, which is the space a region is tested in.
    //
    // Identity until the window has described itself. That is the same picture
    // an unscaled display gives, so a component that ignores the distinction is
    // wrong only on a scaled output and not before the first frame.
    pub fn uiScale(self: *const Engine) imui.ScaleFactor {
        const metrics = self.input.inputState().metrics orelse return .identity;
        return translate.uiScale(metrics) orelse .identity;
    }

    // Reference-only APIs return ReferenceFrameOnly before any work when this
    // owner is absent. This also guards application access to reference targets
    // without a frame-zero equivalent (motion, bloom, temporal, scene extras).
    pub fn referenceRenderer(self: *Engine) !*gpu.Renderer {
        return if (self.renderer) |*renderer| renderer else error.ReferenceFrameOnly;
    }

    // Targets used by application record/depth hooks. Valid after initRenderer;
    // resize replaces the images, so hooks fetch them again after a resize.
    pub fn colourTarget(self: *const Engine) *const gpu.Image {
        if (self.frame3d) |frame| return &frame.targets.colour;
        return &self.renderer.?.hdr;
    }

    pub fn depthTarget(self: *const Engine) *const gpu.Image {
        if (self.frame3d) |frame| return &frame.targets.depth;
        return &self.renderer.?.depth;
    }

    pub fn targetExtent(self: *const Engine) gpu.vk.Extent2D {
        const colour = self.colourTarget();
        return .{ .width = colour.width, .height = colour.height };
    }

    pub fn mainPassFormats(self: *const Engine) gpu.PipelineFormats {
        return .{ .colour = self.colourTarget().format, .depth = self.depthTarget().format };
    }

    // The requested raster extent; the overlay and pointer positions use the surface.
    pub fn renderExtent(self: *const Engine) platform.Extent2D {
        const surface = self.swapchain.currentExtent();
        if (self.renderer_options.pixel_art) |art| return pixelGrid(surface, art).extent;
        return scaledExtent(surface, self.renderer_options.render_scale);
    }

    // A pixel-art target's size comes from its grid, so it takes no scale.
    pub fn setRenderScale(self: *Engine, scale: f32) !void {
        if (!(scale > 0) or scale > 1) return error.InvalidRenderScale;
        if (self.renderer_options.pixel_art != null) return error.InvalidRenderScale;
        if (scale == self.renderer_options.render_scale) return;
        self.renderer_options.render_scale = scale;
        // The swapchain path drains users and rebuilds targets and the upscaler together.
        self.swapchain_stale = true;
    }

    pub fn pixelArt(self: *const Engine) ?PixelArt {
        return self.renderer_options.pixel_art;
    }

    // Another grid for an engine made with one: the target is rebuilt at the
    // new grid's extent as it is for a resized window.
    pub fn setPixelArt(self: *Engine, art: PixelArt) !void {
        const current = self.renderer_options.pixel_art orelse return error.InvalidRenderScale;
        if (art.min_height == 0) return error.InvalidRenderScale;
        if (art.min_height == current.min_height) return;
        self.renderer_options.pixel_art = art;
        self.swapchain_stale = true;
    }

    // The picture enlarged about its middle so a texel covers `zoom` output
    // pixels, at least the grid's whole scale; zero for that scale. The
    // target and what is drawn into it stay as the grid has them.
    pub fn setPixelZoom(self: *Engine, zoom: f32) !void {
        const art = self.renderer_options.pixel_art orelse return error.InvalidRenderScale;
        const scale: f32 = @floatFromInt(pixelGrid(self.swapchain.currentExtent(), art).scale);
        if (zoom != 0 and !(zoom >= scale and std.math.isFinite(zoom))) return error.InvalidRenderScale;
        self.renderer_options.pixel_zoom = zoom;
    }

    // A camera cut: the next frame's resolve takes that frame alone, and the
    // motion it is drawn with starts from its own camera rather than from the
    // view it cut away from.
    pub fn resetTemporalHistory(self: *Engine) !void {
        const renderer = try self.referenceRenderer();
        renderer.resetTemporalHistory();
        if (comptime fsr_available) self.fsr_state.reset = true;
        self.previous_view_projection = null;
    }

    // The ratio of the image the triangles land in, which is what a projection
    // has to match. Below a render scale of one that is the scaled target: the
    // two ratios agree to within a pixel of rounding, and the one the geometry
    // is measured against is this.
    pub fn aspect(self: *const Engine) f32 {
        const extent = self.renderExtent();
        return @as(f32, @floatFromInt(extent.width)) / @as(f32, @floatFromInt(extent.height));
    }

    // Ends the loop after the frame in progress. A window closing does the same
    // thing; this is for an application that has seen what it came for, or that
    // wants the loop back to do work between runs. Why it ended is the caller's
    // to record: the engine knows only that it was asked.
    pub fn requestExit(self: *Engine) void {
        self.exit_requested = true;
    }

    // Runs frames until the window closes or `requestExit`, then drains the
    // device, and drains it on an error as well. An application's own device
    // resources may therefore be destroyed as soon as this returns, whichever
    // way it returned. On an error a failed drain is logged rather than
    // returned, because the error that ended the loop is the one the caller
    // has to see.
    pub fn run(self: *Engine, level: *Level, components: anytype) !void {
        comptime checkComponents(@TypeOf(components));
        self.exit_requested = false;

        self.loop(level, components) catch |err| {
            self.context.waitIdle() catch |drain| {
                log.err("device did not drain after the loop failed: {t}", .{drain});
            };
            return err;
        };
        try self.context.waitIdle();
    }

    fn loop(self: *Engine, level: *Level, components: anytype) !void {
        // One timer for the whole run rather than one per frame. A timer built
        // at the top of a frame cannot measure what happened before it was
        // built, and what happened there is every wait the loop does outside a
        // phase: the phases would then sum to a fraction of the frame and the
        // report would say the host was idle when it was blocked.
        var phase: time_module.PhaseTimer = .begin(self.clock);

        while (!self.window.shouldClose() and !self.exit_requested) {
            // Blocking here rather than at the end of the frame is what makes a
            // pause cost nothing: the loop sleeps until the compositor has
            // something, then runs one whole iteration on it. The frame that
            // iteration draws is what keeps the camera and the toggles alive.
            if (self.paused) self.platform_host.waitEvents();
            self.platform_host.pollEvents();
            // The surface as the compositor last described it. The pump folds
            // metrics into the polled state as it delivers them, so this is
            // current without the batch having been drained, and the batch is
            // not drained until the regions it will be routed against exist.
            if (self.input.inputState().metrics) |metrics|
                self.surface_extent = metrics.framebuffer_extent;

            // A minimised window has nothing to present to, and a swapchain
            // cannot be created at a zero extent. Blocking on the event queue
            // rather than spinning is what keeps an idle window free.
            if (self.surface_extent.width == 0 or self.surface_extent.height == 0) {
                self.platform_host.waitEvents();
                continue;
            }
            if (self.swapchain_stale or !self.swapchain.matchesExtent(self.surface_extent))
                try self.recreate(components);

            self.metrics.beginFrame();
            self.metrics.record(.events, phase.split());

            const extent = self.swapchain.currentExtent();
            // The overlay's first two passes, and the reason they sit above the
            // fence rather than beside the drawing.
            //
            // Nothing here writes the frame slot. `Canvas.begin` touches no
            // vertex or index memory, registration emits no geometry, and the
            // clip array both do write is ordinary host memory rather than one
            // of the device-read rings. What `PerFrame` forbids before a slot's
            // fence has signalled is writing that slot.
            //
            // What the placement buys is that every event is routed against
            // this frame's regions before a component hears about it. A component
            // reading the previous frame's answer instead is wrong in exactly
            // the case that matters: a panel that has just appeared or moved
            // under the pointer takes the click and starts a camera drag with
            // it, and the drag lasts until the button comes back up.
            try self.ui.beginFrame(self.ui_pass.storage(self.frame_index), .{
                .x = 0,
                .y = 0,
                .width = @floatFromInt(extent.width),
                .height = @floatFromInt(extent.height),
            });
            {
                // A frame that fails here stops in a pass `beginFrame` refuses,
                // so without this the next `run` reports `InvalidPhase` and the
                // real failure, a widget tree too large for its capacity or a
                // scope left open, is the one nobody sees. Leaving the loop and
                // re-entering it is ordinary: it is how a level is replaced.
                errdefer self.ui.abandonFrame();
                try callHooks(components, "ui_regions", .{ self, level, &self.ui.widgets });
                try self.ui.beginRouting();
                try self.drainInput(components);
                try self.ui.finishRouting();
            }
            self.metrics.record(.ui, phase.split());

            // Here and not above the routing, which is the phase machine's
            // doing rather than a preference: `beginFrame` refuses a context
            // that is still registering or routing, so a frame left in either
            // would take the next `run` down with it. Leaving the loop to swap
            // a level and re-entering it is what the walker does.
            if (self.exit_requested) break;

            const frame = self.frames[self.frame_index];
            try frame.waitForGpu(&self.context);
            if (self.indirect_completion == self.frame_index) {
                if (self.probe_field) |*field| field.complete();
                self.indirect_completion = null;
            }
            // The fence is what makes this safe: everything this slot submitted
            // has completed, so anything retired while it was recording can go.
            // Immediately after the wait rather than later in the frame, so a
            // texture released this frame is not held for an extra round.
            self.retirement.beginFrame(self.frame_index);
            // The fence this slot was submitted with has signalled, so its
            // queries hold results and reading them waits for nothing. Taken
            // before anything overwrites the slot, which the reset below does.
            if (self.gpu_timer) |*timer| self.last_gpu = timer.read(&self.context, self.frame_index);
            // The same window, and the same reason it is this one: the slot's
            // dispatch has completed and nothing has overwritten its buffer yet.
            // A slot no metered frame has reached answers null on its own.
            if (self.frame3d == null) {
                self.last_meter = self.renderer.?.meterCells(self.frame_index);
                if (self.renderer.?.probeInspection(self.frame_index)) |inspection| {
                    self.last_probe_inspection = inspection;
                    self.probe_inspection_generation +%= 1;
                }
            }
            self.metrics.record(.wait, phase.split());

            // An acquire that fails this way has signalled nothing and consumed
            // nothing, and the fence is still signalled because only a
            // submission resets it, so the loop can run again.
            const acquired = self.swapchain.acquireNextImage(frame.image_acquired) catch |err| switch (err) {
                error.OutOfDateKHR => {
                    self.swapchain_stale = true;
                    continue;
                },
                else => return err,
            };
            if (acquired.state == .suboptimal) self.swapchain_stale = true;
            self.metrics.record(.acquire, phase.split());

            // One reading of the clock per frame, and the only one. Everything
            // that advances takes the delta it produced.
            //
            // Below the acquire, which is the last point a frame can be
            // abandoned from. A tick taken above one and then thrown away
            // takes its interval with it: the world would advance by less than
            // the wall clock, and the rate would read high by whatever the
            // abandoned frames cost.
            const time = self.frame_clock.tick();

            // The frame's simulation, and the reason it is here rather than
            // after the recording. Everything below reads what it writes: the
            // camera the frame is built from, the lights, and the look every
            // pass is planned against. A component advancing them after the
            // recording instead would have each frame drawn from the state
            // before the input that produced it, at every rate.
            //
            // After the wait and the acquire rather than before them. Under
            // FIFO most of a frame is spent in `wait_ns`, so simulating above
            // it would hand the recording a state that much older, which is
            // the latency this placement exists to remove.
            try callHooks(components, "update", .{ self, level, time });
            self.metrics.record(.update, phase.split());
            // After the update, which may have refitted the sun and started a
            // fade, so the frame of the bake shows the older map whole.
            if (self.frame3d != null) {
                if (level.world.takeStreamedChange() != null) {
                    self.frame_zero_shadow.dirty = true;
                    self.frame_zero_overhead.dirty = true;
                }
            } else if (self.sun) |*sun| {
                if (level.world.takeStreamedChange()) |changed| sun.cascades.recast(changed);
                sun.cascades.advance(time.delta);
            }

            const ratio = self.aspect();
            // The output's shift, in texels with y down, when the eye is snapped,
            // and where the dither pattern starts so it stays on the world: the
            // snapped eye's grid place, y flipped like the shift, kept within
            // the pattern's four texels so the shader's floats stay small.
            var pixel_shift: [2]f32 = .{ 0, 0 };
            var dither_offset: [2]f32 = .{ 0, 0 };
            const view_camera = if (self.renderer_options.pixel_art != null and self.camera.projection == .orthographic) snapped: {
                const snapped = try scene.snapToTexels(self.camera, self.renderExtent().height);
                pixel_shift = .{ snapped.remainder[0], -snapped.remainder[1] };
                dither_offset = .{ @mod(snapped.texel[0], 4), @mod(-snapped.texel[1], 4) };
                break :snapped snapped.camera;
            } else self.camera;
            const view_projection = try view_camera.viewProjection(ratio);
            const ray_basis = try view_camera.rayBasis(ratio);
            const eye = view_camera.placement().position;

            // The same matrix the camera block below is filled from, so what a
            // draw is culled against and what it is transformed by cannot come
            // from two different cameras.
            // The cascade this frame may bake, chosen before the plan so its
            // casters are ordered into runs the bake can read. Whether it is
            // baked is decided after, once the plan knows whether casters moved.
            const bake_candidate: ?u32 = if (self.sun) |*sun| sun.cascades.candidate() else null;
            const caster_box: ?zm.Mat = if (self.sun) |*sun| box: {
                const cascade = &sun.cascades.cascades[bake_candidate.?];
                const fit = cascade.target orelse cascade.shown orelse break :box null;
                break :box fit.view_proj;
            } else null;
            // A metre one metre ahead covers the render height over the
            // view's height at that distance, 2 tan(fov / 2).
            //
            // An orthographic metre covers the same pixels at every distance,
            // while the plan's error test grows its allowance with the distance
            // to the eye. That test has no answer for a parallel view, so every
            // mesh is drawn whole.
            level.world.setLodScale(switch (self.camera.projection) {
                .perspective => |perspective| @as(f32, @floatFromInt(self.renderExtent().height)) /
                    (2 * @tan(perspective.fov_y / 2)),
                .orthographic => null,
            });
            const state = try level.world.update(
                &self.morph_pass,
                self.frame_index,
                time,
                eye,
                view_projection,
                caster_box,
            );
            self.metrics.record(.world, phase.split());

            // The overlay's geometry, written straight into this frame slot's
            // rings. It has to be here and cannot be earlier: the slot is only
            // safe to write once its fence has signalled, which `waitForGpu`
            // above established, and it has to be before the recording that
            // reads it.
            //
            // What a widget reads here is this frame's result. The regions were
            // registered before the fence and the frame's events have already
            // been routed against them, so a click and what it does appear in
            // the same picture rather than one apart.
            try callHooks(components, "ui_draw", .{ self, level, &self.ui.widgets });

            // One reading of the look per frame, below the last hook that can
            // write one. Every stage below takes this copy and none of them
            // reads the field again, which is what gives the whole struct a
            // single deadline: the lights and the shadow settings are wanted
            // here, the background, the bloom and the post operator when the
            // frame is planned, and the shadow decision later still. Read
            // separately they would land a component's two writes in two
            // different frames, and which field went into which is not
            // something a picture shows.
            const look = self.look;
            const render_extent = self.renderExtent();
            // FSR states the cycle its accumulation is tuned for, longer as
            // the ratio grows; the resolve takes the look's.
            const jitter_phases = phases: {
                if (self.frame3d != null) break :phases @as(u32, 0);
                if (comptime fsr_available) {
                    if (self.fsr_state.upscaler != null and look.jitter_phases > 0)
                        break :phases fsr.jitterPhaseCount(render_extent.width, outputExtent(self.swapchain.currentExtent()).width);
                }
                break :phases look.jitter_phases;
            };
            self.frame_jitter = if (jitter_phases > 0)
                scene.jitter.deviceOffset(time.index, jitter_phases, render_extent.width, render_extent.height)
            else
                .{ 0, 0 };

            // The scene's clip space goes in and the framebuffer's comes
            // out. The conversion is named here rather than performed
            // inside the renderer, so the value a frame is filled with says
            // which of the two it is.
            const frame_camera = jitterCamera(gpu.vulkanClipCamera(.{
                .view_projection = gpu.mat4(view_projection),
                .previous_view_projection = gpu.mat4(self.previous_view_projection orelse view_projection),
                .motion = .{ @intCast(state.joints.len), 0, 0, 0 },
                // The fourth lane is the frame's clock and not a
                // homogeneous one: nothing multiplies this by a matrix, and
                // a shader that animates has nowhere else to read a clock.
                .position = .{ eye[0], eye[1], eye[2], time.shaderSeconds() },
                // The same pose and the same aspect the matrix above was
                // built from, so the background's rays and the geometry's
                // clip coordinates cannot describe two different cameras.
                .ray_right = lane(ray_basis.right),
                .ray_up = lane(ray_basis.up),
                .ray_front = lane(ray_basis.front),
            }), self.frame_jitter);

            // Before the sun block is filled, because a bake that is not the
            // sun's move drops the older map, and the block names it.
            var sun_bake: ?gpu.SunBake = null;
            var zero_fit: ?scene.SunShadowFit = null;
            var overhead_fit: ?scene.SunShadowFit = null;
            var shadow_moving = false;
            var overhead_moving = false;
            const zero_output = if (self.frame3d != null) try gpu.Frame3D.Output.pushConstants(
                look.frame_zero.exposure,
                if (self.renderer_options.pixel_art) |art| .{
                    .scale = pixelGrid(self.swapchain.currentExtent(), art).scale,
                    .margin = pixel_margin,
                    .shift = pixel_shift,
                    .zoom = self.renderer_options.pixel_zoom,
                } else null,
                .{ .offset = dither_offset },
                look.frame_zero.compose,
            ) else null;
            if (self.frame3d) |frame3d| {
                if (level.world.castersMove()) {
                    self.frame_zero_shadow.moved = true;
                    self.frame_zero_overhead.moved = true;
                }
                if (self.frame_zero_overhead.needsBake(look.frame_zero.overhead)) {
                    overhead_fit = try scene.SunShadowFit.compute(scene.sphereAroundAabb(level.world.bounds), .{ 0, 1, 0 }, gpu.Frame3D.overhead_map_size);
                } else {
                    overhead_moving = self.frame_zero_overhead.needsMovingBake(look.frame_zero.overhead);
                }
                if (self.frame_zero_shadow.needsBake(look.frame_zero.day)) {
                    // compute takes a vector toward the light and fits forward
                    // depth around every scene bound, independent of the eye.
                    zero_fit = try scene.SunShadowFit.compute(scene.sphereAroundAabb(level.world.bounds), look.frame_zero.day.toward, gpu.Frame3D.shadow_map_size);
                } else {
                    shadow_moving = self.frame_zero_shadow.needsMovingBake(look.frame_zero.day);
                }
                const fit = zero_fit orelse self.frame_zero_shadow.fit;
                const matrix = if (fit) |view| gpu.Uniforms.vulkanClip(gpu.mat4(view.view_proj)) else gpu.mat4(zm.identity());
                const ready = zero_fit != null or (frame3d.shadowReady() and self.frame_zero_shadow.source == look.frame_zero.day.source);
                try frame3d.update(self.frame_index, .{
                    .camera = (gpu.Frame3D.Camera{
                        .view_projection = gpu.mat4(view_projection),
                        .position = .{ eye[0], eye[1], eye[2], time.shaderSeconds() },
                        .ray_right = lane(ray_basis.right),
                        .ray_up = lane(ray_basis.up),
                        .ray_front = lane(ray_basis.front),
                    }).framebuffer(),
                    .instances = state.instances,
                    .joints = state.joints,
                    .light = light: {
                        var block = look.frame_zero.pack(matrix, fit, ready);
                        block.pattern = .{ dither_offset[0], dither_offset[1], 0, 0 };
                        block.fog_volumes = self.fog_rows;
                        const overhead = overhead_fit orelse self.frame_zero_overhead.fit;
                        block.overhead_view_projection = if (overhead) |view| gpu.Uniforms.vulkanClip(gpu.mat4(view.view_proj)) else gpu.mat4(zm.identity());
                        const overhead_ready = look.frame_zero.overhead and (overhead_fit != null or (frame3d.overheadReady() and overhead != null));
                        block.overhead = .{ 0, 0, 0, if (overhead_ready) 1 else 0 };
                        break :light block;
                    },
                });
            } else {
                sun_bake = self.shadowBake(look, level, bake_candidate);
                try self.renderer.?.update(self.frame_index, .{
                    .camera = frame_camera,
                    .models = state.instances,
                    .joints = state.joints,
                    .previous_joints = state.previous_joints,
                    .lights = look.lights,
                    .box_occlusion = look.box_occlusion,
                    // Off unless a directional light was found and fitted. The
                    // block's strength is what the shader tests, so an absent sun is
                    // one value rather than a branch on both sides.
                    .sun_shadow = if (self.sun) |*sun| sunBlock(sun, look.sun_shadow, towardLight(look.lights[sun.index])) else .off,
                    .local_shadow = look.local_shadow,
                    .shadow_view_projections = self.local_matrices[0..self.local_layer_count],
                    // With the sky installed the environment cube holds it, so the
                    // reflections and the background take none of the ambient on
                    // top. Set here rather than once in `setAtmosphere`: an
                    // application writing its ambient each step would otherwise
                    // put the default share back and count the sky twice.
                    .ambient = if (self.renderer.?.atmosphere != null) withoutReflected(look.ambient) else look.ambient,
                    .probe_grid = self.probe_grid,
                    .debug = .{ .view = look.debug_view, .probe_test = look.probe_test },
                    .halo = look.halo,
                    .clouds = withFrame(look.clouds, time.index),
                    .high_clouds = look.high_clouds,
                    .stars = look.stars,
                    .moon = look.moon,
                });
            }

            self.metrics.record(.rings, phase.split());

            const commands = try frame.beginCommands(&self.context);
            // Before anything is recorded into the frame and outside any
            // rendering, which is where a query pool may be reset. Every slot
            // this frame will write is cleared here, so a pass it skips leaves
            // its pair unwritten and reads as zero rather than as whatever the
            // frame two ago left there.
            if (self.gpu_timer) |*timer| timer.reset(commands, &self.context, self.frame_index);
            // The glyphs rasterised since the last frame, if any. Here because
            // a copy cannot be recorded inside a rendering and the overlay that
            // samples them is recorded inside one, and in this frame rather
            // than through the install path every other upload takes: that path
            // submits and waits, which is right for a level and not for
            // something a frame can produce.
            try self.uploadGlyphs(commands);
            // Before any rendering is opened: a dispatch cannot be recorded
            // inside one, and each compute owner ends with the barrier that
            // hands its writes to the stages below. The morph pass is the
            // engine's; application compute follows it through the same command
            // buffer and cannot escape the frame's fence lifetime.
            self.mark(commands, .compute, .begin);
            self.morph_pass.record(commands, self.frame_index);
            try callHooks(components, "compute", .{ self, level, commands });
            self.mark(commands, .compute, .end);
            var indirect_finished = false;
            if (self.frame3d) |frame3d| {
                // One timed span for both bakes: a query slot is written once a
                // frame.
                // The overhead map's set is bound to the fog pass whether or not
                // anything bakes it, and a shader that reads it reads an image
                // in the layout the bake leaves. Until the first real bake, one
                // with no casters clears it to nothing standing and leaves it so;
                // the light block's flag stays down, having no view to name.
                const overhead_cleared = overhead_fit == null and !frame3d.overheadReady();
                const baking = zero_fit != null or overhead_fit != null or overhead_cleared or shadow_moving or overhead_moving;
                if (baking) self.mark(commands, .shadow, .begin);
                if (overhead_cleared) frame3d.recordOverhead(commands, self.frame_index, &.{}, .{ .view_projection = gpu.mat4(zm.identity()) });
                if (zero_fit) |fit| {
                    frame3d.recordShadow(commands, self.frame_index, state.records, .{
                        .view_projection = gpu.Uniforms.vulkanClip(gpu.mat4(fit.view_proj)),
                    });
                    self.frame_zero_shadow = .{ .fit = fit, .source = look.frame_zero.day.source, .dirty = false };
                } else if (shadow_moving) {
                    frame3d.recordShadowMoving(commands, self.frame_index, state.records);
                    self.frame_zero_shadow.moved = false;
                }
                if (overhead_fit) |fit| {
                    frame3d.recordOverhead(commands, self.frame_index, state.records, .{
                        .view_projection = gpu.Uniforms.vulkanClip(gpu.mat4(fit.view_proj)),
                    });
                    self.frame_zero_overhead = .{ .fit = fit, .dirty = false };
                } else if (overhead_moving) {
                    frame3d.recordOverheadMoving(commands, self.frame_index, state.records);
                    self.frame_zero_overhead.moved = false;
                }
                if (baking) self.mark(commands, .shadow, .end);
                self.mark(commands, .main, .begin);
                frame3d.recordMain(commands, self.frame_index, state.records[0..state.visible_records]);
                try callHooks(components, "record", .{ self, level, commands });
                frame3d.endMain(commands);
                self.mark(commands, .main, .end);

                // Recorded with no volumes too: the glaze's draws and the output
                // read the fog image every frame, and with none the pass writes
                // clear air.
                self.mark(commands, .fog, .begin);
                const medium = look.frame_zero;
                frame3d.recordFog(commands, self.frame_index, .{
                    .inverse_view_projection = gpu.mat4(zm.inverse(gpu.Uniforms.vulkanClip(view_projection))),
                    .scatter = .{
                        @max(medium.fog_albedo[0], 0),
                        @max(medium.fog_albedo[1], 0),
                        @max(medium.fog_albedo[2], 0),
                        // Henyey-Greenstein is defined for |g| below one.
                        std.math.clamp(medium.fog_anisotropy, -0.95, 0.95),
                    },
                    .march = .{
                        @floatFromInt(self.fog_count),
                        time.shaderSeconds(),
                        @floatFromInt(std.math.clamp(medium.fog_steps, 1, 128)),
                        @max(medium.fog_ambient, 0),
                    },
                    .pattern = .{
                        dither_offset[0],
                        dither_offset[1],
                        if (medium.fog_self_shadow > 0 and medium.fog_self_shadow < std.math.inf(f32)) medium.fog_self_shadow else 0,
                        if (medium.fog_shadow_reach > 0.01 and medium.fog_shadow_reach < 100) medium.fog_shadow_reach else 1.5,
                    },
                });
                self.mark(commands, .fog, .end);

                self.mark(commands, .after_main, .begin);
                try callHooks(components, "depth", .{ self, level, commands });
                frame3d.beginGlaze(commands);
                try callHooks(components, "glaze", .{ self, level, commands });
                frame3d.endGlaze(commands);
                self.mark(commands, .after_main, .end);

                self.mark(commands, .post, .begin);
                const target: gpu.Frame3D.Output.Target = .{
                    .image = self.swapchain.images[acquired.image_index].image,
                    .view = self.swapchain.images[acquired.image_index].view,
                    .extent = .{ .width = extent.width, .height = extent.height },
                };
                frame3d.beginOutput(commands, target, zero_output.?);
                self.ui_pass.record(commands, self.frame_index, self.ui.commands(), target.extent);
                frame3d.endOutput(commands, target);
                self.mark(commands, .post, .end);
            } else {
                self.mark(commands, .indirect, .begin);
                if (self.probe_field) |*field| {
                    indirect_finished = try field.recordPreparation(commands, look.indirect_progress, self.indirect_settings.max_probes_per_frame);
                    try field.recordShown(commands, look.indirect_blend);
                }
                self.mark(commands, .indirect, .end);
                self.mark(commands, .atmosphere, .begin);
                self.renderer.?.recordSky(commands);
                self.mark(commands, .atmosphere, .end);

                // Everything a frame can be refused for is refused here, before a
                // single command is recorded. What comes back is what every stage
                // below takes, so a frame that failed cannot be half drawn.
                const frame_plan = try self.renderer.?.plan(.{
                    .frame_index = self.frame_index,
                    // Every batch, and how many of them the camera can see. The main
                    // pass draws that prefix and the shadow bake draws all of them:
                    // a caster the camera cannot see still casts into what it can.
                    .batches = state.records,
                    .visible = state.visible_records,
                    .casters = state.caster_runs,
                    .background = look.background,
                    .bloom = look.bloom,
                    .post = look.post,
                });
                // The frame, stage by stage. This sequence is the engine's and not
                // the renderer's: which passes a frame is made of, and in what
                // order, is composition. Each stage carries its own precondition,
                // and they are met by this order alone.
                //
                // The bake first, because it opens a rendering of its own and the
                // map it writes is sampled by every fragment the main pass shades.
                self.mark(commands, .shadow, .begin);
                self.renderer.?.recordShadowBake(commands, sun_bake, frame_plan);
                // Every frame, for the renderer's first-frame transition; off, or
                // with nothing given a layer, it passes no layers and records
                // nothing after that, and the lookup reads nothing either.
                const local_on = look.local_shadow.strength > 0 and self.local_layer_count > 0;
                self.renderer.?.recordLocalShadowBake(
                    commands,
                    if (local_on) self.localShadowBake(level) else .reuse,
                    if (local_on) self.local_matrices[0..self.local_layer_count] else &.{},
                    frame_plan,
                );
                self.mark(commands, .shadow, .end);

                self.mark(commands, .depth, .begin);
                self.renderer.?.beginDepthPrepass(commands);
                self.renderer.?.recordDepthPrepass(commands, frame_plan);
                self.renderer.?.endDepthPrepass(commands);
                self.mark(commands, .depth, .end);

                // Between the prepass and the shaded pass: the stored depth is
                // complete there and not yet loaded again.
                self.mark(commands, .screen_shadow, .begin);
                self.renderer.?.recordScreenShadow(commands, self.screenShadowFrame(look, frame_camera));
                self.mark(commands, .screen_shadow, .end);
                const occlusion = self.occlusionFrame(look, ratio);
                self.mark(commands, .occlusion, .begin);
                self.renderer.?.recordOcclusionEstimate(commands, occlusion);
                self.mark(commands, .occlusion, .end);
                self.mark(commands, .occlusion_blur, .begin);
                self.renderer.?.recordOcclusionBlur(commands, occlusion);
                self.mark(commands, .occlusion_blur, .end);

                // The probe field's light at half resolution, which the main pass
                // upsamples. Through the camera block's own matrix, jitter and
                // flip included, so a stored depth goes back to its point.
                self.mark(commands, .probe_light, .begin);
                self.renderer.?.recordProbeLight(commands, self.frame_index, if (self.probe_grid.enabled != 0) .{
                    .inverse_view_projection = gpu.mat4(zm.inverse(zmatOf(frame_camera.block.view_projection))),
                    .eye = eye,
                } else null, self.probe_inspection_requested);
                self.probe_inspection_requested = false;
                self.mark(commands, .probe_light, .end);

                // The cloud layer, for the background to read. With no last
                // frame to move from (the first, after a resize or a reset) the
                // pass drops its history, as the temporal resolve does.
                const clouds = self.cloudFrame(look.clouds, time.index);
                self.mark(commands, .cloud_shadow, .begin);
                self.renderer.?.recordCloudShadow(commands, self.frame_index, if (clouds != null) (if (self.sun) |sun| sun.index else null) else null);
                self.mark(commands, .cloud_shadow, .end);
                self.mark(commands, .clouds, .begin);
                self.renderer.?.recordCloudMarch(commands, self.frame_index, clouds);
                self.mark(commands, .clouds, .end);
                self.mark(commands, .cloud_resolve, .begin);
                self.renderer.?.recordCloudResolve(commands, clouds);
                self.mark(commands, .cloud_resolve, .end);
                self.previous_cloud_offset = look.clouds.offset;

                self.mark(commands, .main, .begin);
                self.renderer.?.beginMain(commands);
                self.renderer.?.recordScene(commands, frame_plan);
                // Inside the main pass and after the scene, which is the only place
                // an application's own draws can go without disturbing it: binding
                // a descriptor set through a different pipeline layout invalidates
                // what is already bound, and the scene's sets have to be the last
                // word for the draws that read them.
                //
                // What a component records here writes the HDR target and is tone
                // mapped with everything else, so it is in scene radiance and not
                // in display colour. The chain and the operator run after it.
                //
                // A component that names no `record` hook costs nothing here.
                try callHooks(components, "record", .{ self, level, commands });
                self.renderer.?.endMain(commands);
                self.mark(commands, .main, .end);

                // What the frame drew, as depth, for compute that reads it.
                self.mark(commands, .after_main, .begin);
                try callHooks(components, "depth", .{ self, level, commands });
                self.mark(commands, .after_main, .end);

                // After the application's depth readers and before the meter and
                // the chain, which read what it writes when it exists.
                self.mark(commands, .temporal, .begin);
                const upscaled = upscaled: {
                    if (comptime fsr_available) {
                        if (self.fsr_state.upscaler) |upscaler| switch (self.camera.projection) {
                            .perspective => |perspective| {
                                try self.recordUpscaler(upscaler, commands, look.fsr, time, perspective);
                                break :upscaled true;
                            },
                            // ffx_upscale.h: the dispatch takes a vertical field
                            // of view, and none of its creation or dispatch flags
                            // describes a parallel projection. The engine's own
                            // resolve takes the frame instead.
                            .orthographic => {},
                        };
                    }
                    break :upscaled false;
                };
                if (!upscaled) self.renderer.?.recordTemporal(commands, .{
                    .jitter = self.frame_jitter,
                    .sky = gpu.Temporal.skyFor(frame_camera),
                });
                self.mark(commands, .temporal, .end);

                // Before the chain rather than after it: both read the target the
                // main pass filled, and neither changes it, so the order between
                // them is free and this one keeps the frame's stages in the order
                // they are reported in.
                self.mark(commands, .meter, .begin);
                self.renderer.?.recordMeter(commands, frame_plan);
                self.mark(commands, .meter, .end);

                // Between the two passes: the chain reads what the main pass wrote
                // and the post pass reads what the chain leaves.
                self.mark(commands, .bloom, .begin);
                self.renderer.?.recordBloom(commands, frame_plan);
                self.mark(commands, .bloom, .end);

                self.mark(commands, .post, .begin);
                const present_target: gpu.PostTarget = .{
                    .image = self.swapchain.images[acquired.image_index].image,
                    .view = self.swapchain.images[acquired.image_index].view,
                    .extent = .{ .width = extent.width, .height = extent.height },
                };
                self.renderer.?.beginPost(commands, present_target);
                self.renderer.?.recordPost(commands, frame_plan);
                // Inside the same rendering and after the operator, which is the
                // only place an overlay can go: before it the target holds scene
                // radiance, and after `endPost` the image belongs to presentation.
                self.ui_pass.record(
                    commands,
                    self.frame_index,
                    self.ui.commands(),
                    present_target.extent,
                );
                self.renderer.?.endPost(commands, present_target);
                self.mark(commands, .post, .end);
            }
            self.recorded_frames += 1;
            self.metrics.record(.record, phase.split());

            if (self.gpu_timer) |*timer| timer.markSubmitted(self.frame_index);
            try frame.submit(&self.context, .{
                .wait = frame.image_acquired,
                // The first thing the frame does to the presentable image is
                // render into it, which the post pass's barrier prepares.
                .wait_stage = .{ .color_attachment_output_bit = true },
                .signal = try self.swapchain.renderFinishedSemaphore(acquired.image_index),
                // After everything, including the transition to the presentable
                // layout. A tighter stage would signal before it completed.
                .signal_stage = .{ .all_commands_bit = true },
            });
            if (indirect_finished) self.indirect_completion = self.frame_index;
            self.previous_view_projection = view_projection;
            self.metrics.record(.submit, phase.split());

            // Held rather than unwrapped, so that the last two splits and the
            // measurement below are taken on the path a stale surface takes as
            // well. A window closed before them would carry a mean over frames
            // whose two ends were counted as nothing.
            const presented = self.swapchain.present(acquired.image_index);
            self.metrics.record(.present, phase.split());
            self.metrics.endFrame(time);

            const present_state = presented catch |err| switch (err) {
                // The frame was submitted and this slot is in flight, so the
                // slot is deliberately not advanced: the next frame takes it
                // again and waits on the fence this submission signals.
                error.OutOfDateKHR => {
                    self.swapchain_stale = true;
                    continue;
                },
                else => return err,
            };
            if (present_state == .suboptimal) self.swapchain_stale = true;

            self.frame_index = (self.frame_index + 1) % frames_in_flight;
            self.presented_frames += 1;
        }
    }

    // The raster size a face of `logical` units is opened at.
    //
    // This is the one place logical units become a size a face can be built at.
    // An application doing the multiplication itself is sizing text against a
    // scale this engine already holds, and has to pick an axis and a rounding of
    // its own to do it; both were picked here once instead.
    //
    // **The vertical ratio**, because a size is a vertical measure. The two axes
    // are not the same number wherever the compositor rounded the logical extent
    // into whole pixels: on the reference host they read 1.50000 across against
    // 1.49952 down.
    //
    // **A face is a face at one size**, so this is answered once, when a font
    // is loaded, and the face does not follow the window afterwards. A
    // component that wants text to track a scale change hears the change
    // through `resize` and reopens the face itself. The engine does not do it
    // for it: `Fonts` appends faces and never reclaims the atlas room a dropped
    // one held, so reopening on every change would spend both the face budget
    // and the atlas.
    //
    // What a size out of range becomes, and what every `load` below then answers
    // with, is `pixelsFor`'s to say.
    pub fn fontPixels(self: *const Engine, logical: f32) u32 {
        return font_module.pixelsFor(logical, self.uiScale().y);
    }

    // Opens a face over bytes the caller keeps, and over a file this reads.
    //
    // The two are the two kinds of font an application has. A game's is in its
    // binary or its archive and already lives for the length of the program, so
    // it is borrowed and nothing is copied; a system font is a file on the host
    // that has to be read and held resident, because FreeType parses it in
    // place. Neither uploads: what a face writes is host coverage, and the
    // frame that follows carries it to the device.
    //
    // The bytes handed to `loadFont` must outlive the engine.
    // `rendering` is how the display wants glyphs made, which is the host's
    // answer and not the font's. A caller with no answer passes `.{}` and gets
    // the reference target's; a caller that asked the host passes
    // `Rendering.fromHost`. `loadSystemFont` does the asking itself.
    pub fn loadFont(
        self: *Engine,
        bytes: []const u8,
        face_index: u32,
        pixel_size: u32,
        rendering: font_module.Rendering,
    ) font_module.Error!font_module.FontId {
        return self.fonts.add(self.allocator, bytes, face_index, pixel_size, rendering);
    }

    pub fn loadFontFile(
        self: *Engine,
        io: std.Io,
        directory: std.Io.Dir,
        path: []const u8,
        face_index: u32,
        pixel_size: u32,
        rendering: font_module.Rendering,
    ) !font_module.FontId {
        return self.fonts.addFile(self.allocator, io, directory, path, face_index, pixel_size, rendering);
    }

    // Opens the font the host prefers for a role, or reports that it has none.
    //
    // A role and not a name: `sans-serif` is a question the machine answers out
    // of its own configuration, and it is the only sense in which "the system
    // font" means anything once the program leaves the machine it was built on.
    // What comes back is a file the engine reads and holds, which is the second
    // of the two ownership cases `loadFont` and `loadFontFile` divide.
    //
    // Null is the host having no answer to give: no fontconfig, or a
    // configuration that matched nothing. An application that meets it draws no
    // text, which is a decision it has to be able to take anyway, since a font
    // is a thing a host may simply not have.
    pub fn loadSystemFont(
        self: *Engine,
        io: std.Io,
        request: platform.SystemFontRequest,
        pixel_size: u32,
    ) !?font_module.FontId {
        var path: [std.Io.Dir.max_path_bytes]u8 = undefined;
        const found = try platform.findSystemFont(&path, request) orelse return null;
        // The same answer carries how the host wants text drawn, so asking for
        // the file and asking for the mode is one question. A caller that opens
        // a font of its own is the one that has to ask separately.
        const rendering: font_module.Rendering = .fromHost(found.rendering);

        // Before the open, so a file that fails names itself. Nothing on the
        // screen says which face the host chose, and a line of empty boxes is
        // a face without those characters in it.
        log.info("opening {s}, face {d} at {d} px, {t} hinting and {t} coverage", .{
            found.path,
            found.index,
            pixel_size,
            rendering.hinting,
            rendering.antialias,
        });
        // Absolute, so the directory the path is resolved against is not read.
        return try self.loadFontFile(io, .cwd(), found.path, found.index, pixel_size, rendering);
    }

    // A host without a usable font costs the application its interface text
    // and not its window. Running out of memory and a face budget of zero are
    // the application's own limits rather than the host's, and are returned.
    fn openInterfaceFont(self: *Engine, wanted: InterfaceFont) !?font_module.FontId {
        const pixels = self.fontPixels(wanted.points);
        const id = self.loadSystemFont(self.io, wanted.request, pixels) catch |err| switch (err) {
            error.OutOfMemory, error.TooManyFaces => |budget| return budget,
            else => {
                log.warn("the interface font did not open, so no interface text is drawn: {t}", .{err});
                return null;
            },
        };
        if (id == null) {
            log.warn("the host offers no {s} font, so no interface text is drawn", .{wanted.request.family});
        }
        return id;
    }

    // The image a run of glyphs is drawn from. `ui_white` is its counterpart
    // for a solid fill, and a draw naming either is one command.
    pub fn glyphAtlas(self: *const Engine) res.ImageHandle {
        return self.glyph_atlas;
    }

    // Shapes and places a run against the atlas, rasterising anything new.
    //
    // On the engine rather than reached through `fonts` because the atlas it
    // writes into is uploaded by the frame loop, and a caller shaping through
    // another route would leave coverage the device never receives.
    pub fn shapeText(
        self: *Engine,
        id: font_module.FontId,
        source: []const u8,
        glyphs: []res.ShapedGlyph,
        placements: []res.GlyphPlacement,
    ) font_module.Error!res.GlyphRun {
        return self.fonts.shape(self.allocator, id, source, glyphs, placements);
    }

    pub fn fontMetrics(self: *const Engine, id: font_module.FontId) font_module.Error!res.FontMetrics {
        return self.fonts.metrics(id);
    }

    // A caption, shaped once and measurable before it is drawn.
    //
    // This is what a layout node is sized from: `advance` is the width it needs
    // and `Label.height` the height, both available before there is a rectangle
    // to draw into. Then the same value is handed to `Context.label`, so the
    // line that was measured is the line that is drawn.
    //
    // Shaping once is the point. The four parts of a label come from four
    // places — the run from the shaper, the metrics from the face, the width
    // from the run and the atlas from the engine — and a caller assembling them
    // by hand either shapes twice, once to measure and once to draw, or carries
    // the pieces between the two passes itself. It is also where the parts can
    // silently disagree: metrics of one face over a run shaped with another
    // draws a line at the wrong height with nothing to say so.
    //
    // **The label borrows `glyphs` and `placements`.** The run points into
    // them, so both must outlive the drawing and not only this call. A caller
    // that measures in one pass and draws in another therefore owns arrays that
    // live across the frame, which is the same rule every other borrowed slice
    // in this engine follows.
    pub fn shapeLabel(
        self: *Engine,
        id: font_module.FontId,
        source: []const u8,
        glyphs: []res.ShapedGlyph,
        placements: []res.GlyphPlacement,
    ) font_module.Error!imui.Label {
        const shaped = try self.shapeText(id, source, glyphs, placements);
        return .{
            .run = shaped,
            .metrics = try self.fontMetrics(id),
            .advance = font_module.advance(shaped.glyphs),
            .atlas = self.glyphAtlas(),
        };
    }

    // Carries whatever the atlas has gained to the image, as whole rows.
    //
    // Rows and not the dirty rectangle's columns: the coverage is stored row by
    // row at the atlas's full width, so a run of rows is one contiguous copy
    // while a rectangle is one copy per row of it. What that costs is the
    // texels either side of a new glyph, on the frames a new glyph appears.
    //
    // Two barriers around it, and the first is what the image being sampled
    // every frame makes necessary: the copy has to wait for the fragment reads
    // of frames still in flight, and the sampling below has to wait for the
    // copy. Nothing is recorded at all on a frame that rasterised nothing,
    // which after a face is loaded is every frame a Latin interface draws.
    fn uploadGlyphs(self: *Engine, commands: gpu.vk.CommandBuffer) !void {
        const box = self.fonts.takeDirty() orelse return;

        // In bytes, which is four to a texel. The row is the unit of the copy
        // and the atlas is the unit of the ring, so both are that many times
        // what the texel count says.
        const row_bytes = @as(usize, self.fonts.atlasSize()) * font_module.atlas_channels;
        const first = @as(usize, box.y) * row_bytes;
        const length = @as(usize, box.height) * row_bytes;
        const slot = std.mem.sliceAsBytes(self.glyph_staging.slice(self.frame_index));
        @memcpy(slot[0..length], self.fonts.coverage()[first..][0..length]);

        self.glyph_image.recordLayoutTransition(
            commands,
            .fromShaderRead(.{ .fragment_shader_bit = true }),
        );
        try self.glyph_image.recordCopyFrom(
            self.glyph_staging.storageBuffer(),
            commands,
            .{
                .buffer_offset = self.glyph_staging.dynamicOffset(self.frame_index),
                .mip_level = 0,
                .first_row = box.y,
                .row_count = box.height,
            },
        );
        self.glyph_image.recordLayoutTransition(
            commands,
            .toShaderRead(.{ .fragment_shader_bit = true }),
        );
    }

    // One pass boundary, or nothing when no timer exists. Written from here
    // rather than from inside the renderer because which passes a frame is made
    // of is composition, and this loop is where that sequence is stated.
    fn mark(self: *const Engine, commands: gpu.vk.CommandBuffer, pass: gpu.GpuPass, edge: gpu.GpuTimestampEdge) void {
        const timer = if (self.gpu_timer) |*value| value else return;
        timer.write(commands, &self.context, self.frame_index, pass, edge);
    }

    // Takes the frame's look rather than reading the field, so the decision and
    // the block the shader tests come from the same reading. `candidate` is
    // the cascade the plan ordered its casters for; it is baked if it waits
    // for a bake, and no other cascade is this frame.
    fn shadowBake(self: *Engine, look: Look, level: *const Level, candidate: ?u32) ?gpu.SunBake {
        const request: ShadowBakeRequest = .{
            .shadows_on = look.sun_shadow.enabled and self.sun != null,
            .were_on = self.shadows_were_on,
            .map_stale = self.shadow_dirty,
            .casters_move = level.world.castersMove(),
        };
        self.shadows_were_on = request.shadows_on;
        if (!request.shadows_on) return null;
        const sun = &self.sun.?;
        // Anything but the sun's turn or the camera's walk changed what the
        // maps hold, so every cascade is baked again and none fades.
        if (request.decide() == .rebake) sun.cascades.invalidate();
        self.shadow_dirty = false;

        const index = candidate orelse return null;
        const cascade = &sun.cascades.cascades[index];
        const fit = cascade.target orelse return null;
        const bake: gpu.SunBake = .{
            .image = switch (cascade.image) {
                .fine => .fine,
                .coarse => .coarse,
            },
            .layer = cascade.bakeLayer(),
            .view_projection = gpu.mat4(fit.view_proj),
            .bias_clamp = look.sun_shadow.biasClampDepth(&fit),
        };
        const reason = cascade.reason;
        _ = sun.cascades.serve(index);
        self.sun_cascade_bakes[index] += 1;
        self.sun_bake_reasons.getPtr(reason).* += 1;
        return bake;
    }

    // A device matrix back into zmath's rows.
    fn zmatOf(m: gpu.Mat4) zm.Mat {
        return .{ zm.loadArr4(m[0]), zm.loadArr4(m[1]), zm.loadArr4(m[2]), zm.loadArr4(m[3]) };
    }

    // A block light as the fit takes it: position, axis, range and cone, which
    // is all a fit reads. Null for a kind with no local map.
    fn sceneLightOf(light: gpu.LightUniform) ?scene.Light {
        const position: res.Vec3 = light.position;
        const kind: scene.Light.Kind = switch (light.kind) {
            .point => .{ .point = .{ .position = position, .range = light.range } },
            .spot => .{ .spot = .{
                .position = position,
                .direction = light.direction,
                .range = light.range,
                .cos_inner = light.cos_inner,
                .cos_outer = light.cos_outer,
            } },
            .directional, .rect => return null,
        };
        return .{ .colour = light.colour, .intensity = light.intensity, .kind = kind, .shadow_near = light.shadow_near };
    }

    // The framebuffer camera with this frame's sub-pixel offset applied to the
    // matrix the geometry is drawn through. The previous matrix stays as it
    // was, since motion is measured between unjittered positions, and the ray
    // basis stays too: the background is smooth at the scale of a pixel.
    // The presented image's extent, which the temporal resolve writes at.
    fn outputExtent(surface: anytype) gpu.vk.Extent2D {
        return .{ .width = surface.width, .height = surface.height };
    }

    fn createUpscaler(self: *Engine) !*fsr.Upscaler {
        const renderer = try self.referenceRenderer();
        const images = renderer.temporalImages() orelse return error.NoTemporalPass;
        if (!fsr.supportsStorageWithoutFormat(&self.context, images.resolved.format)) {
            log.err("FSR: {t} cannot be written as a storage image without a format here", .{images.resolved.format});
            return error.UpscalerOutputUnsupported;
        }
        const upscaler = try fsr.Upscaler.init(self.allocator, &self.context, &self.memory, .{
            .max_render = images.colour.extent,
            .depth_inverted = true,
            .max_output = images.resolved.extent,
            .frames = frames_in_flight,
            .tuning = self.look.fsr.tuning,
            // Its passes, beside the frame's: the same request.
            .profile = self.renderer_options.gpu_timing,
            .fp16 = self.renderer_options.fsr_fp16,
        });
        self.fsr_state.tuning = self.look.fsr.tuning;
        self.fsr_state.reset = true;
        return upscaler;
    }

    // FSR in place of the resolve: the same inputs, written into the image the
    // passes after it read. The states are what the passes around it leave and
    // expect, stated here beside the call rather than inferred: the main pass
    // and the prepass hand colour and motion to the fragment stage and depth
    // to fragment and compute (`gpu.MainPass.endBarriers`,
    // `gpu.Motion.endBarrier`); bloom, the meter and the post pass read the
    // picture from fragment and compute.
    fn recordUpscaler(
        self: *Engine,
        upscaler: *fsr.Upscaler,
        commands: gpu.vk.CommandBuffer,
        settings: FsrLook,
        time: FrameTime,
        perspective: scene.Projection.Perspective,
    ) !void {
        const renderer = try self.referenceRenderer();
        // Exists whenever an upscaler does: both come from the same option.
        const images = renderer.temporalImages().?;
        if (!std.meta.eql(settings.tuning, self.fsr_state.tuning)) {
            upscaler.setTuning(settings.tuning);
            self.fsr_state.tuning = settings.tuning;
        }

        const fragment_read: fsr.Access = .{
            .layout = .shader_read_only_optimal,
            .stage = .{ .fragment_shader_bit = true },
            .access = .{ .shader_sampled_read_bit = true },
        };
        const any_read: fsr.Access = .{
            .layout = .shader_read_only_optimal,
            .stage = .{ .fragment_shader_bit = true, .compute_shader_bit = true },
            .access = .{ .shader_sampled_read_bit = true },
        };
        const colour = upscalerInput(images.colour, .{ .color_bit = true }, fragment_read);
        const depth = upscalerInput(images.depth, .{ .depth_bit = true }, any_read);
        const motion = upscalerInput(images.motion, .{ .color_bit = true }, fragment_read);
        const output: fsr.External = .{
            .image = images.resolved.image,
            .sampled_view = images.resolved.view,
            .storage_view = images.resolved.view,
            .format = images.resolved.format,
            .width = images.resolved.extent.width,
            .height = images.resolved.extent.height,
            // Last frame's readers; what they read is replaced whole.
            .before = .{ .layout = .undefined, .stage = any_read.stage, .access = .{} },
            .after = any_read,
        };

        const render = images.colour.extent;
        try upscaler.dispatch(commands, @intCast(self.frame_index), .{
            .colour = &colour,
            .depth = &depth,
            .motion = &motion,
            .output = &output,
        }, .{
            .render = render,
            .output = images.resolved.extent,
            // The resolve's convention too: render pixels, x right and y down,
            // the sample sitting at the texel centre minus this.
            .jitter = gpu.Temporal.jitterPixels(self.frame_jitter, render),
            // Motion is current minus previous in UV units; FidelityFX reads
            // `uv + motion * scale / render` as last frame's position.
            .motion_scale = .{ -@as(f32, @floatFromInt(render.width)), -@as(f32, @floatFromInt(render.height)) },
            .delta_ms = time.delta * 1000,
            .reset = self.fsr_state.reset,
            .camera_near = perspective.near,
            .camera_far = perspective.far,
            .camera_fov_y = perspective.fov_y,
            .sharpness = settings.sharpness,
            .debug_view = settings.debug_view,
        });
        self.fsr_state.reset = false;
    }

    fn upscalerInput(image: gpu.TemporalImage, aspect_mask: gpu.vk.ImageAspectFlags, state: fsr.Access) fsr.External {
        return .{
            .image = image.image,
            .sampled_view = image.view,
            .format = image.format,
            .aspect = aspect_mask,
            .width = image.extent.width,
            .height = image.extent.height,
            .before = state,
            .after = state,
        };
    }

    fn jitterCamera(camera: gpu.FramebufferCamera, offset: [2]f32) gpu.FramebufferCamera {
        var moved = camera;
        moved.block.view_projection = gpu.jitterClip(camera.block.view_projection, offset);
        moved.block.jitter = .{ offset[0], offset[1], 0, 0 };
        return moved;
    }

    // The cloud pass's values for this frame, or null with no layer.
    fn cloudFrame(self: *const Engine, clouds: gpu.Clouds, index: u64) ?gpu.CloudFrame {
        if (clouds.period <= 0) return null;
        return .{
            .frame = index,
            .shift = .{
                clouds.offset[0] - self.previous_cloud_offset[0],
                clouds.offset[1] - self.previous_cloud_offset[1],
            },
            .reset = self.previous_view_projection == null,
        };
    }

    // Screen-space sun visibility from the prepass camera, or null when no
    // shadowed sun or usable settings are present.
    fn screenShadowFrame(self: *const Engine, look: Look, camera: gpu.FramebufferCamera) ?gpu.ScreenShadow.Frame {
        const settings = look.screen_shadows;
        if (!settings.enabled or !(settings.surface_thickness > 0) or
            !std.math.isFinite(settings.surface_thickness) or
            !(settings.bilinear_threshold >= 0) or !std.math.isFinite(settings.bilinear_threshold) or
            !(settings.contrast >= 1) or !std.math.isFinite(settings.contrast)) return null;
        const sun_index = if (self.sun) |*sun| sun.index else return null;
        const toward = towardLight(look.lights[sun_index]);
        const projected = zm.mul(zm.f32x4(toward[0], toward[1], toward[2], 0), zmatOf(camera.block.view_projection));
        // This is the prepass's device matrix, including jitter. Bend takes
        // clip Y up, so undo only the Vulkan Y flip, after the projection.
        const light = [4]f32{ projected[0], -projected[1], projected[2], projected[3] };
        const size = [2]i32{ @intCast(self.renderer.?.depth.width), @intCast(self.renderer.?.depth.height) };
        const list = scene.screen_shadow.buildDispatchList(light, size, .{ 0, 0 }, size);
        var frame: gpu.ScreenShadow.Frame = .{
            .light_coordinate = list.light_coordinate,
            .dispatches = undefined,
            .count = list.count,
            .surface_thickness = settings.surface_thickness,
            .bilinear_threshold = settings.bilinear_threshold,
            .contrast = settings.contrast,
            .ignore_edges = settings.ignore_edges,
        };
        for (list.dispatches[0..list.count], frame.dispatches[0..list.count]) |from, *to| to.* = .{ .wave_count = from.wave_count, .wave_offset = from.wave_offset };
        return frame;
    }

    // The occlusion pass's values for this frame, or null when it is off or
    // its settings cannot describe one. The projection is the frame's own, so
    // the reconstruction inverts the matrix the depth was written through.
    fn occlusionFrame(self: *const Engine, look: Look, ratio: f32) ?gpu.Ao.Frame {
        const settings = look.ambient_occlusion;
        const intensity = settings.clampedIntensity();
        if (intensity == 0) return null;
        const radius = settings.usableRadius() orelse return null;
        const projection = self.camera.projectionMatrix(ratio) catch return null;
        const reconstruction = scene.AmbientOcclusionReconstruction.compute(projection) catch return null;
        return .{
            .half_width = reconstruction.half_width,
            .half_height = reconstruction.half_height,
            .depth_scale = reconstruction.depth_scale,
            .depth_offset = reconstruction.depth_offset,
            .pixels_per_unit = reconstruction.pixelsPerUnit(self.renderExtent().height),
            .radius = radius,
            .intensity = intensity,
            .jitter = self.frame_jitter,
        };
    }

    // The local layers' decision. Simpler than the sun's: the renderer bakes on
    // its own account when the layers to be read were never written, which
    // covers the first frame and the switch back on.
    fn localShadowBake(self: *Engine, level: *const Level) gpu.ShadowBake {
        if (self.local_shadow_dirty or level.world.castersMove()) {
            self.local_shadow_dirty = false;
            return .rebake;
        }
        return .reuse;
    }

    // The frame's events, to the UI first and to the components with what the UI
    // did about it. Called inside the routing pass, which is what makes the
    // second half of that sentence true.
    fn drainInput(self: *Engine, components: anytype) !void {
        const batch = self.input.takeBatch() catch |err| switch (err) {
            error.InputEventOverflow => {
                log.warn(
                    "input overflowed; batch discarded ({d} so far)",
                    .{self.input.overflowCount()},
                );
                // The discarded batch may have held the release that ends a
                // gesture in progress, and a widget waiting for one it will
                // never get stays held for as long as the pointer is not
                // pressed again. Abandoning the gesture is what the UI's
                // `cancel` is for, and it does nothing when there is none.
                try self.ui.cancel();
                return;
            },
        };
        defer self.input.releaseBatch();

        // By pointer, because the UI's text event borrows the bytes a chunk
        // carries inline. The ring holds them until `releaseBatch`, which is
        // past the routing this loop does.
        for (batch) |*event| {
            try callHooks(components, "event", .{ self, event.*, try self.ui.route(event) });
        }
    }

    // Vulkan specification, vkDestroySwapchainKHR: every use of an acquired
    // image must have completed, which includes the presentation queued after
    // the last submission. A fence covers the submission and not the
    // presentation, so this drains the device instead. Resizing is cold enough
    // to pay for it.
    fn recreate(self: *Engine, components: anytype) !void {
        try self.context.waitIdle();
        try self.swapchain.recreate(self.surface_extent);

        const target = self.renderExtent();
        if (self.renderer) |*renderer| try renderer.resize(.{ .width = target.width, .height = target.height }, outputExtent(self.swapchain.currentExtent()));
        if (self.frame3d) |frame3d| try frame3d.resize(&self.memory, .{ .width = target.width, .height = target.height });
        // Created for the extents it serves, and the drain above covers its
        // images. A failure leaves no upscaler and the picture unwritten; the
        // error is the caller's.
        if (comptime fsr_available) {
            if (self.fsr_state.upscaler) |upscaler| {
                upscaler.deinit();
                self.fsr_state.upscaler = null;
                self.fsr_state.upscaler = try self.createUpscaler();
            }
        }
        self.previous_view_projection = null;
        self.swapchain_stale = false;

        // The surface extent and not the target's. A component lays out an overlay
        // and reads a pointer against the window, both of which the scale does
        // not move.
        try callHooks(components, "resize", .{ self, self.swapchain.currentExtent() });
    }
};

// The extent a render scale asks a surface to be rasterized at.
//
// Rounded to nearest, so the two axes hold the surface's ratio as closely as a
// pair of integers can, and floored at one pixel: no image has a zero side, and
// a window small enough to reach that is not one to take further down.
//
// Safe against a scale `Options` accepted: it is finite and at most one, so the
// product is inside the side it came from and the conversion back cannot
// overflow.
pub fn scaledExtent(surface: platform.Extent2D, scale: f32) platform.Extent2D {
    return .{
        .width = scaledSide(surface.width, scale),
        .height = scaledSide(surface.height, scale),
    };
}

fn scaledSide(side: u32, scale: f32) u32 {
    const scaled = @round(@as(f32, @floatFromInt(side)) * scale);
    return @max(@as(u32, @intFromFloat(scaled)), 1);
}

// A direction in the four lanes a uniform block's vector field has. The last one
// is the alignment's padding and is read by nothing.
fn lane(direction: res.Vec3) [4]f32 {
    return .{ direction[0], direction[1], direction[2], 0 };
}

// The texture cache's keys for the sky's tables, in two banks so a sky
// installed again does not release what is in use before it is replaced.
const SkyTableKeys = struct { transmittance: []const u8, multiple: []const u8 };
const sky_table_keys = [2]SkyTableKeys{
    .{ .transmittance = "lenore.sky.transmittance.0", .multiple = "lenore.sky.multiple.0" },
    .{ .transmittance = "lenore.sky.transmittance.1", .multiple = "lenore.sky.multiple.1" },
};
const sky_brdf_key = "lenore.sky.split_sum";

// Two banks retain active cloud views until their replacements finish upload.
const high_cloud_keys = [2][]const u8{ "lenore.clouds.high.0", "lenore.clouds.high.1" };

const high_fibre_keys = [2][]const u8{ "lenore.clouds.high.fibres.0", "lenore.clouds.high.fibres.1" };

const cloud_keys = [2][4][]const u8{
    .{ "lenore.clouds.map.0", "lenore.clouds.shape.0", "lenore.clouds.detail.0", "lenore.clouds.flow.0" },
    .{ "lenore.clouds.map.1", "lenore.clouds.shape.1", "lenore.clouds.detail.1", "lenore.clouds.flow.1" },
};

fn withFrame(clouds: gpu.Clouds, index: u64) gpu.Clouds {
    var stamped = clouds;
    stamped.frame = @truncate(index);
    return stamped;
}

const star_keys = [2][]const u8{ "lenore.stars.0", "lenore.stars.1" };

const moon_keys = [2][]const u8{ "lenore.moon.0", "lenore.moon.1" };
const style_texture_keys = [2][]const u8{ "lenore.style_texture.0", "lenore.style_texture.1" };

const moon_glow_keys = [2][]const u8{ "lenore.moon_glow.0", "lenore.moon_glow.1" };
