const std = @import("std");
const gpu = @import("lenore-gpu");
const imui = @import("lenore-imui");
const platform = @import("lenore-platform");
const res = @import("lenore-resources");
const scene = @import("lenore-scene");
const gltf = @import("lenore-gltf");
const zm = @import("zmath");

// Frame zero's fog rows as the light block carries them: the engine's fog
// shader's volumes, or an application's as it packs them.
const FogRows = @FieldType(gpu.frame3d.Light, "fog_volumes");

const font_module = @import("text/fonts.zig");
const GlyphAtlas = @import("text/atlas.zig").GlyphAtlas;
const level_module = @import("world/level.zig");
// The shading every pass below is built from. Named here rather than taken as
// an option, because this is the engine's own composition and what it draws
// with is the engine's answer. An application wanting another one builds the
// passes itself.
const shaders = @import("shaders.zig");
const time_module = @import("time.zig");
const translate = @import("translate.zig");
const Banked = @import("3d/banked.zig").Banked;
const indirect = @import("3d/indirect.zig");
const look_module = @import("3d/look.zig");
const shadow = @import("3d/shadow.zig");
const sky = @import("3d/sky.zig");
const upscaling = @import("3d/upscaler.zig");
const ui_module = @import("ui.zig");

const Allocator = std.mem.Allocator;
const log = std.log.scoped(.lenore);
const FrameClock = time_module.FrameClock;
const FrameMetrics = time_module.FrameMetrics;
const FrameTime = time_module.FrameTime;
const Level = level_module.Level;
const Look = look_module.Look;
const lane = look_module.lane;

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
    frame_capacity: gpu.frame_set.Capacity,
    material_capacity: u32,
    shadow_map_size: u32,
    sun_coarse_map_size: u32,
    main_stencil: bool,
    local_shadow_maps: gpu.shadow.LocalMaps,
    ui_capacity: gpu.ui.Capacity,
    ui_widgets: ui_module.Capacity,
    font_capacity: font_module.Capacity,
    interface_font: ?InterfaceFont,
    fps_window_ns: u64,
    gpu_timing: bool,
    metering: bool,
    atmosphere: bool,
    clouds: bool,
    temporal: bool,
    upscaler: upscaling.Upscaler,
    fsr_fp16: bool,
    scene_shading: ?gpu.renderer.SceneShading,
    background_shader: ?gpu.sky.Shader,
    post_shader: ?gpu.post.Shader,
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
pub const SunCasterPass = gpu.renderer.SunCasterPass;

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
        // Reference renderer only. Record graphics draws after the engine's camera
        // prepass draws. Write depth to the depth attachment and motion to colour
        // location 0. Use .solid and depthPrepassFormats() for the prepass
        // formats and strict reversed depth compare (.greater).
        prepass: ?fn (*Component, *Engine, *Level, gpu.vk.CommandBuffer) anyerror!void = null,
        // Reference renderer sun bakes, after the level casters. Use .solid,
        // gpu.shadow.depth_direction and gpu.shadow.depth_bias. The pass sets
        // the dynamic bias, viewport and scissor.
        shadow: ?fn (*Component, *Engine, *Level, gpu.vk.CommandBuffer, SunCasterPass) anyerror!void = null,
        // Reference renderer only. After the shadow maps and the prepass and
        // before the main pass opens, outside any rendering: for passes into the
        // component's own images that `record` samples, such as light at a lower
        // resolution. Fragment and compute shaders may sample sunShadowSet() here.
        // Each pass ends with its own dependency to the fragment stage.
        prelight: ?fn (*Component, *Engine, *Level, gpu.vk.CommandBuffer) anyerror!void = null,
        // Inside the main pass, after the scene and before it closes. Fragment
        // shaders may sample screenShadowView() here on the reference renderer.
        // See the call site for the rendering constraints.
        record: ?fn (*Component, *Engine, *Level, gpu.vk.CommandBuffer) anyerror!void = null,
        // After the main pass closes, with its depth stored and readable by
        // compute in `gpu.main_pass.sampled_layout`. Dispatches only, and they
        // may only read depth: the next frame's prepass writes it after them.
        // What they write ends with its own dependency to whatever reads it.
        depth: ?fn (*Component, *Engine, *Level, gpu.vk.CommandBuffer) anyerror!void = null,
        // Reference renderer only. After the temporal resolve and before the meter
        // and the bloom, outside any rendering: for draws over the picture those
        // read, between `Renderer.beginPicture` and `endPicture`. No history keeps
        // them, so this is the place for what is elsewhere the next frame, such as
        // rain. They are in scene radiance and test depth by sampling it.
        picture: ?fn (*Component, *Engine, *Level, gpu.vk.CommandBuffer) anyerror!void = null,
        // Frame zero only: inside the glaze's rendering (`gpu.frame3d.Glaze`),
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
    present: gpu.swapchain.PresentModePreference = .fifo,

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
    frame_capacity: gpu.frame_set.Capacity = .{ .instances = 64, .joints = 256 },
    // What the morph prepass holds. The Khronos morph samples reach two
    // registrations of eight targets, and a face rig is the shape that would
    // move these.
    morph_capacity: gpu.morph.Capacity = .{ .meshes = 16, .weights = 256 },
    // The largest material count a level may carry. A capacity and not a count:
    // the descriptor table is allocated once here, so one device serves models
    // of different sizes without rebuilding a pipeline.
    material_capacity: u32 = 64,

    // Attaches eight bits of stencil beside the main pass's depth, cleared to
    // zero before each frame's first draw there. The engine's own draws leave
    // it alone: it is for the application to sort pixels by and shade each kind
    // with a shader of its own (`gpu.pipeline.Stencil`). A byte a pixel.
    // Reference renderer only.
    main_stencil: bool = false,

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
    // The fourth cascade's width, 0 for the map around the scene; see
    // `SunCascadeSettings.last_width`.
    sun_last_cascade_width: f32 = 0,
    // The most cascades kept; see `SunCascadeSettings.count`.
    sun_cascade_count: u32 = scene.max_sun_cascades,
    // Cached cascades reuse their maps, share one bake per frame, and fade
    // between fits. Every-frame cascades follow the view automatically and
    // each bake from this frame's casters, with no fade or parallax shift,
    // outside that one-bake budget. Call refitSun when the caster box or
    // the light changes.
    sun_cascade_bake: [scene.max_sun_cascades]scene.SunCascadeBakeMode = @splat(.cached),
    sun_cascade_bake_intervals: [scene.max_sun_cascades]u32 = @splat(1),

    // The local lights' shadow layers: their extent, square, and how many. A
    // spot takes one layer and a point light six. Zero layers is no local
    // shadows and the default, since every layer is memory whether or not a
    // scene lights anything through it: at 1024 and four bytes of depth, four
    // megabytes each.
    //
    // DECIDE: the size is provisional, half the sun's, because a lamp lights a
    // room and the sun a scene. Closed by a lamp-lit interior on the device.
    local_shadow_map_size: u32 = 1024,
    local_shadow_layers: u32 = 0,

    // What one frame's overlay may hold. The defaults are the pass's own, and
    // an application that draws more than a few panels sets its own.
    ui_capacity: gpu.ui.Capacity = .{},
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
    upscaler: upscaling.Upscaler = .resolve,
    // FSR's 16-bit variants where the device enables 16-bit arithmetic.
    fsr_fp16: bool = true,

    // Optional game-authored surface shading. The renderer retains its vertex
    // transforms, MASK depth prepass and descriptor layouts; only the two
    // shaded fragment entry points are exchanged. Null is the engine's glTF PBR
    // implementation.
    scene_shading: ?gpu.renderer.SceneShading = null,

    // The shader that fills every pixel no opaque surface covered. Null is the
    // engine's own, which samples the environment cube along the view ray.
    background_shader: ?gpu.sky.Shader = null,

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
    post_shader: ?gpu.post.Shader = null,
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
    setup_pool: gpu.commands.OneShotPool,
    // Declared before the subsystems that borrow it and torn down after them,
    // which is the ordering the borrow requires. Lifetimes are the engine's to
    // own, not a subsystem's: the ring this is keyed to is the one the frame
    // loop below drives, and the texture cache and the morph prepass both hand
    // their device resources to it.
    retirement: gpu.retirement.ResourceRetirement,
    rejected_screen_shadow_samples: ?gpu.screen_shadow.Samples = null,
    textures: gpu.TextureCache,
    samplers: gpu.sampler.SamplerCache,
    morph_pass: gpu.morph.MorphPass,
    ui_pass: gpu.ui.UiPass,
    // The neutral image a solid fill samples. Registered once, from the texture
    // cache's own white texel, so the overlay creates no image of its own to
    // draw a rectangle.
    ui_white: res.ImageHandle,

    // The fonts, and the one image every face's coverage is packed into.
    fonts: font_module.Fonts,
    glyph_atlas: GlyphAtlas,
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
    frame3d: ?*gpu.frame3d.Frame,
    materials: gpu.materials.MaterialStorage,
    // FSR, when built and asked for (`Options.upscaler`).
    fsr_state: upscaling.State,

    camera: scene.Camera,
    previous_view_projection: ?zm.Mat,
    // Where the cloud layer stood over the ground on the last frame drawn
    // (`gpu.uniforms.Clouds.offset`), for how far the cloud pass moves its history.
    previous_cloud_offset: [2]f32,
    // This frame's sub-pixel offset in the framebuffer's device coordinates,
    // which the camera block and the occlusion pass both carry.
    frame_jitter: [2]f32,
    // The last submitted frame's, for `temporal_frame`.
    previous_frame_jitter: [2]f32,
    // How far the application moved the origin since the last submitted
    // frame (`shiftOrigin`), summed until a frame is built from it.
    origin_shift: [3]f64,
    // What `temporalFrame` returns, built with the frame's camera before the
    // compute and record hooks run.
    temporal_frame: gpu.uniforms.TemporalFrame,
    look: Look,
    // Every shadow map's fit and the state its bake is decided from.
    shadows: shadow.Shadows,
    // The sun uniform for this frame, built after planning the bakes and
    // shared by the scene uniform and application readers of sunShadowBlock.
    sun_shadow_block: gpu.uniforms.SunShadow,

    indirect: indirect.Indirect,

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
    gpu_timer: ?gpu.timing.GpuTimer,
    // The last frame slot's decomposition, read where its fence signalled.
    // Null until a frame has been submitted and come back.
    last_gpu: ?gpu.timing.Frame,
    // What that same slot's frame carried, as the meter measured it. Read at the
    // same point and for the same reason: both are values the device produced,
    // and the fence is where a slot's results are known to exist. Null until a
    // metered frame has come back, and null for good in a run that does not
    // meter.
    last_meter: ?gpu.meter.Cells,
    last_probe_inspection: ?gpu.probe_light.ProbeInspection = null,
    probe_inspection_generation: u64 = 0,
    probe_inspection_requested: bool = false,

    // The sky's installed textures, in either frame.
    sky: sky.Sky,
    // The texture a game's own composition reads; nothing installed while the
    // output reads the black fallback.
    style_texture: Banked(1),
    // Frame zero's fog volumes as the light block carries them, and how many
    // the fog pass marches through.
    fog_rows: FogRows,
    fog_count: u32,
    // Frames that reached `record`. Not the presented count: a present that
    // fails leaves the frame recorded, and everything the recording counted
    // happened either way.
    recorded_frames: u64,
    presented_frames: u64,

    pub fn requestProbeInspection(self: *Engine) !void {
        _ = try self.referenceRenderer();
        if (self.indirect.grid.enabled != 0) self.probe_inspection_requested = true;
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
        const morph_capacity: gpu.morph.Capacity = .{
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

        self.shadows = .init(options.sun_cascade_widths, options.sun_cascade_count, options.sun_cascade_bake);
        self.shadows.cascade_bake_intervals = options.sun_cascade_bake_intervals;
        self.shadows.last_cascade_width = options.sun_last_cascade_width;
        self.sun_shadow_block = .off;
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
            .main_stencil = options.main_stencil,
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
            (scene_extra_layout != null or options.main_stencil or options.metering or options.atmosphere or options.clouds or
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
            options.main_stencil,
            renderer_shaders,
        );
        errdefer if (self.renderer) |*renderer| {
            renderer.deinit();
            self.renderer = null;
        };

        self.frame3d = null;
        if (options.frame_renderer == .frame_zero) {
            const frame3d = try allocator.create(gpu.frame3d.Frame);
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
        self.fsr_state = .{};
        if (options.frame_renderer == .reference and options.temporal and options.upscaler == .fsr) {
            if (comptime upscaling.fsr_available) {
                try self.fsr_state.start(self.upscalerDevice(), try self.referenceRenderer(), self.look.fsr.tuning);
            } else {
                log.err("FSR was asked for, but the engine was built without it (zig build -Dfsr)", .{});
                return error.FsrNotBuilt;
            }
        }
        errdefer if (comptime upscaling.fsr_available) self.fsr_state.deinit();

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
                .map = try self.textures.fallback(.black, gpu.cloud_map.sampler_config),
                .shape = try self.textures.fallback(.black_volume, gpu.cloud_map.sampler_config),
                .detail = try self.textures.fallback(.black_volume, gpu.cloud_map.sampler_config),
                .flow = try self.textures.fallback(.black_volume, gpu.cloud_map.sampler_config),
            });
            // Black fibres keep 0.65 of the strands at the default contrast
            // until the application installs both baked textures.
            const high_fallback = try self.textures.fallback(.black, gpu.cloud_map.high_sampler_config);
            renderer.setHighClouds(high_fallback, high_fallback);
            renderer.setMoonMap(try self.textures.fallback(.white, gpu.star_field.sampler_config));
            renderer.setStarMap(try self.textures.fallback(.black, gpu.star_field.sampler_config));
            // Black is (0, 0, 0, 1): no cloud's light and the whole sky through.
            if (renderer.clouds == null)
                renderer.setCloudLayer(try self.textures.fallback(.black, .{})) catch unreachable;
        }
        if (self.frame3d) |frame3d| {
            frame3d.sky.setMoonMap(try self.textures.fallback(.white, gpu.star_field.sampler_config));
            frame3d.sky.setStarSky(try self.textures.fallback(.black_cube, gpu.frame3d.star_sky_sampler));
            frame3d.sky.setMoonGlow(try self.textures.fallback(.black_volume, gpu.frame3d.moon_glow_sampler));
            frame3d.output.setTexture(try self.textures.fallback(.black, gpu.frame3d.texture_sampler));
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

        self.glyph_atlas = try .init(.{
            .allocator = allocator,
            .context = &self.context,
            .memory = &self.memory,
            .staging = &self.staging,
            .pool = self.setup_pool.handle,
            .samplers = &self.samplers,
            .frames = frames_in_flight,
        }, &self.ui_pass.registry, options.font_capacity.atlas_size);
        errdefer self.glyph_atlas.deinit();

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
        self.sky = .{};
        self.style_texture = .init(.{ .{"lenore.style_texture.0"}, .{"lenore.style_texture.1"} });
        self.fog_rows = @splat(@splat(0));
        self.fog_count = 0;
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
        self.previous_frame_jitter = .{ 0, 0 };
        self.origin_shift = @splat(0);
        self.temporal_frame = std.mem.zeroes(gpu.uniforms.TemporalFrame);
        self.camera = .{
            .anchor = .{ .orbit = .{ .target = @splat(0), .distance = 0.01 } },
            .yaw = -std.math.pi / 4.0,
            .pitch = -0.35,
        };
        self.look = .{};
        self.shadows.reset();
        self.shadows.were_on = false;
        self.indirect = .{};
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
                self.indirect.deinit(self.allocator);
                if (self.gpu_timer) |*timer| timer.deinit(&self.context);
                self.materials.deinit();
                if (comptime upscaling.fsr_available) self.fsr_state.deinit();
                self.style_texture.release(&self.textures);
                if (self.frame3d) |frame3d| {
                    frame3d.deinit();
                    self.allocator.destroy(frame3d);
                }
                if (self.renderer) |*renderer| renderer.deinit();
                self.sky.deinit(&self.textures);
                self.ui_pass.deinit();
                self.ui.deinit(self.allocator);
                // After the pass, whose registry named the atlas's view and
                // sampler, and after the drain at the top of this
                // function, which is what makes destroying an image the last
                // frame sampled correct.
                self.glyph_atlas.deinit();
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
        self.shadows.reset();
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
        level.deinit(&self.textures);
        // Nothing is installed, so nothing can be recorded until something is.
        // `Renderer.plan` enforces that on its own account; this is the maps'
        // half of the same statement. The local layers were fitted to lights in
        // that level's block, which the caller replaces with the next level's.
        self.shadows.reset();
        // Traced against that level's geometry. The drain above is what makes
        // destroying it here correct.
        self.indirect.drop(self.allocator, if (self.renderer) |*renderer| renderer else null);
    }

    // Installs the physical sky (`sky.Sky.setAtmosphere`). While installed it
    // takes precedence over any environment a level installs, and the
    // ambient's reflected share is zeroed each frame, since the cube holds the
    // sky. Where the sun stands is `relightSky`'s.
    //
    // A load-time call: it waits for the device. A sky installed again uploads
    // under the other of two banks of keys, so the tables in use stay
    // acquired until their replacements are in place. The same holds for
    // every texture setter below.
    pub fn setAtmosphere(self: *Engine, atmosphere: scene.Atmosphere, tables: *const scene.Tables) !void {
        try self.setAtmosphereSeenFrom(atmosphere, tables, scene.planet_radius_offset);
    }

    // As `setAtmosphere`, for a viewer `altitude_km` above the ground, the
    // top of the atmosphere and beyond included.
    pub fn setAtmosphereSeenFrom(self: *Engine, atmosphere: scene.Atmosphere, tables: *const scene.Tables, altitude_km: f32) !void {
        const renderer = try self.referenceRenderer();
        try self.sky.setAtmosphere(self.skyDevice(), renderer, atmosphere, tables, altitude_km);
        self.look.background = .environment;
    }

    // The low cloud layer's textures, which `Look.clouds` then places.
    pub fn setClouds(self: *Engine, textures: sky.CloudTextures) !void {
        const renderer = try self.referenceRenderer();
        try self.sky.setClouds(self.skyDevice(), renderer, textures);
    }

    pub fn setStars(self: *Engine, stars: []const scene.Star, map: sky.StarMap) !void {
        const renderer = try self.referenceRenderer();
        self.look.stars.cells_per_face = try self.sky.setStars(self.skyDevice(), renderer, stars, map);
        self.look.stars.count = @intCast(stars.len);
    }

    pub fn setHighClouds(self: *Engine, texture: sky.HighCloudTexture) !void {
        const renderer = try self.referenceRenderer();
        try self.sky.setHighClouds(self.skyDevice(), renderer, texture);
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

    // Moves the moon in the installed sky, as `relightSky` moves the sun.
    pub fn relightMoon(self: *Engine, toward_moon: [3]f32, top: f32) !void {
        const renderer = try self.referenceRenderer();
        try renderer.relightMoon(.{ .toward_sun = toward_moon, .top = top });
    }

    // Either frame.
    pub fn setMoonMap(self: *Engine, width: u32, height: u32, texels: []const u8) !void {
        const target: sky.MoonTarget = if (self.frame3d) |frame3d| .{ .frame_zero = &frame3d.sky } else .{ .reference = try self.referenceRenderer() };
        try self.sky.setMoonMap(self.skyDevice(), target, width, height, texels);
    }

    // The texture a game's own composition reads (`compose.slang`): a palette,
    // a colour table. Replaces any earlier one. Descriptor replacement and
    // release happen only after all readers finish.
    pub fn setStyleTexture(self: *Engine, source: gpu.Raw, format: gpu.vk.Format) !void {
        const frame3d = self.frame3d orelse return error.FrameZeroOnly;
        try self.context.waitIdle();
        const bank = self.style_texture.next();
        const key = self.style_texture.keys[bank][0];
        var transfer: gpu.Transfer = try .begin(&self.context, self.setup_pool.handle, &self.staging);
        defer transfer.deinit();
        const bound = try self.textures.acquireRaw(key, source, format, gpu.frame3d.texture_sampler, &transfer);
        errdefer if (!transfer.abandoned()) self.textures.release(key);
        try transfer.finish();
        frame3d.output.setTexture(bound);
        self.style_texture.commit(&self.textures, bank);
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

    pub fn setStarSky(self: *Engine, stars: []const scene.Star, map: sky.StarMap, extent: u32, gains: scene.star_sky.Gains) !void {
        const frame3d = self.frame3d orelse return error.FrameZeroOnly;
        try self.sky.setStarSky(self.skyDevice(), &frame3d.sky, stars, map, extent, gains);
    }

    pub fn setMoonGlow(self: *Engine, sin_radius: f32) !void {
        const frame3d = self.frame3d orelse return error.FrameZeroOnly;
        try self.sky.setMoonGlow(self.skyDevice(), &frame3d.sky, sin_radius);
    }

    // Moves the sun in the installed sky: the next frame draws the cube again,
    // before its main pass samples it. `toward_sun` need not be of unit
    // length and `top` is the sun's irradiance above the atmosphere; a
    // direction that is zero or not finite, or a negative irradiance, is
    // refused and the sky keeps its sun.
    pub fn relightSky(self: *Engine, toward_sun: [3]f32, top: f32) !void {
        const renderer = try self.referenceRenderer();
        try renderer.relightSky(.{ .toward_sun = toward_sun, .top = top });
    }

    pub fn readSkyCube(self: *Engine, output: [][4]f16) !void {
        const renderer = try self.referenceRenderer();
        try sky.readCube(self.skyDevice(), renderer, output);
    }

    fn skyDevice(self: *Engine) sky.Device {
        return .{
            .allocator = self.allocator,
            .context = &self.context,
            .memory = &self.memory,
            .staging = &self.staging,
            .pool = self.setup_pool.handle,
            .textures = &self.textures,
        };
    }

    // Builds the indirect-light probe field over `settings.bounds` from the
    // triangles of `sources`, settles it under `lighting`, and shows it alone.
    // Replaces a field built before.
    //
    // Synchronous and a load-time cost: the acceleration structures are built
    // and the field updated `settings.iterations` times before this returns.
    // Call it after `install`. The light slice is consumed before returning.
    //
    // Non-fixture meshes of every source are taken as static.
    pub fn buildIndirect(self: *Engine, sources: []const indirect.Source, settings: indirect.Settings, lighting: gpu.probes.Lighting) !void {
        const renderer = try self.referenceRenderer();
        try self.indirect.build(self.indirectDevice(), renderer, sources, settings, lighting);
    }

    pub fn settleIndirect(self: *Engine, lighting: gpu.probes.Lighting, mode: gpu.probes.SettleMode) !void {
        _ = try self.referenceRenderer();
        try self.indirect.settle(self.indirectDevice(), lighting, mode);
    }

    pub fn prepareIndirect(self: *Engine, lighting: gpu.probes.Lighting) !void {
        _ = try self.referenceRenderer();
        try self.indirect.prepare(lighting);
    }

    pub fn abandonIndirect(self: *Engine) !void {
        _ = try self.referenceRenderer();
        self.indirect.abandon();
    }

    pub fn inspectProbeRays(self: *Engine, probe: u32, out: []gpu.probes.ProbeRay) !usize {
        _ = try self.referenceRenderer();
        return self.indirect.inspectRays(self.setup_pool.handle, probe, out);
    }

    pub fn inspectProbeCoefficients(self: *Engine, probe: u32) !gpu.probes.ProbeCoefficients {
        _ = try self.referenceRenderer();
        return self.indirect.inspectCoefficients(self.setup_pool.handle, probe);
    }

    // Reference field metadata; no installed field yields null in either frame.
    pub fn indirectSourceOf(self: *const Engine, primitive: u32) ?usize {
        return self.indirect.sourceOf(primitive);
    }

    // No installed reference field yields false in either frame.
    pub fn indirectPrepared(self: *const Engine) bool {
        return self.indirect.prepared();
    }

    pub fn promoteIndirect(self: *Engine) !void {
        _ = try self.referenceRenderer();
        try self.indirect.promote();
    }

    fn indirectDevice(self: *Engine) indirect.Device {
        return .{
            .allocator = self.allocator,
            .context = &self.context,
            .memory = &self.memory,
            .pool = self.setup_pool.handle,
            .clock = self.clock,
        };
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
    // resource is stated once, at `gpu.retirement.retireOrDestroy`.
    pub fn retire(self: *Engine, resource: gpu.retirement.Resource) void {
        gpu.retirement.retireOrDestroy(&self.retirement, self.allocator, resource);
    }

    // Fits cascades to the first directional light in the light block.
    //
    // For cached cascades this is cheap enough to call whenever the sun or
    // the camera may have moved. With the same box, a cascade keeps its fit
    // until the sun turns past `scene.sun_resample_degrees` or the eye walks
    // a quarter of its square, so a nudge of either costs no bake.
    // Every-frame cascades follow the view by themselves, using the last box
    // supplied here when the frame needs its own refit. Call this when the
    // caster box or the light changes.
    //
    // `box` holds everything that casts, props included: the cascades reach
    // back toward the sun to its edge, and an uncapped last cascade covers
    // the sphere around it. `at` is the eye: the squares are centred ahead of it
    // along the camera's view, on the slice of it each can hold; the
    // camera's position as a rule.
    //
    // The light block itself is the caller's, and moving a light there changes
    // the shading with no fit and no bake at all. Only the maps need this.
    // Call shiftOrigin before refitting so the new fit uses the new origin.
    pub fn refitSun(self: *Engine, box: res.Aabb, at: res.Vec3) !void {
        const renderer = try self.referenceRenderer();
        self.shadows.refitSun(renderer, self.look.lights, box, self.sunCascadeView(at));
        self.shadows.sun_refitted = true;
    }

    // The camera's look, for squares centred on what it sees. Use the eye
    // alone when the camera has no valid projection.
    fn sunCascadeView(self: *const Engine, at: res.Vec3) scene.SunCascadeView {
        return if (self.camera.rayBasis(self.aspect())) |basis| .{
            .eye = at,
            .forward = basis.front,
            .spread = @sqrt(@reduce(.Add, basis.right * basis.right) + @reduce(.Add, basis.up * basis.up)),
        } else |_| .{ .eye = at, .forward = .{ 0, 0, 0 }, .spread = 1 };
    }

    // How many of the sun's maps the last refit gave to this frame to draw, of
    // those held for more than `frames`. An app spreads its own work by it.
    pub fn sunMapsDue(self: *const Engine, frames: u32) u32 {
        const sun = if (self.shadows.sun) |*sun| sun else return 0;
        var count: u32 = 0;
        for (sun.cascades.active()) |*cascade| {
            if (cascade.target != null and cascade.bake == .every_frame and cascade.bake_interval > frames) count += 1;
        }
        return count;
    }

    // Applies the modes on the next refit. With a retained caster box and
    // an active cascade in every-frame mode, either fitted or requested,
    // the frame refits automatically if the caller has not already refitted
    // since the previous frame. Set the modes before calling refitSun to
    // apply them in that call.
    pub fn setSunCascadeBakeModes(self: *Engine, modes: [scene.max_sun_cascades]scene.SunCascadeBakeMode) void {
        self.shadows.cascade_bake = modes;
    }

    // Applies the intervals on the next refit.
    pub fn setSunCascadeBakeIntervals(self: *Engine, intervals: [scene.max_sun_cascades]u32) void {
        self.shadows.cascade_bake_intervals = intervals;
    }

    // Call before the frame plans its bakes, normally in update.
    pub fn sunCastersMoved(self: *Engine) void {
        if (self.shadows.sun != null) self.shadows.app_casters_moved = true;
    }

    // Changes inside the box wait for each cached cascade's recast interval.
    pub fn recastSun(self: *Engine, box: res.Aabb) void {
        if (self.shadows.sun) |*sun| sun.cascades.recast(box);
    }

    // `lights` is the array `look.lights` is a view of (`shadow.Shadows.refitLocal`).
    // Call it after changing a casting light, as `refitSun` after moving the sun.
    pub fn refitLocalShadows(self: *Engine, lights: []gpu.uniforms.Light, casting: []const usize) !void {
        const renderer = try self.referenceRenderer();
        self.shadows.refitLocal(renderer, lights, casting);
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
    pub fn referenceRenderer(self: *Engine) error{ReferenceFrameOnly}!*gpu.Renderer {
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

    // Reference renderer only. The view is available after initRenderer and
    // replaced on resize. Sample from the fragment stage of the main pass.
    // When the pass is off the result reads white.
    pub fn screenShadowView(self: *const Engine) error{ReferenceFrameOnly}!struct { view: gpu.vk.ImageView, layout: gpu.vk.ImageLayout } {
        const renderer = if (self.renderer) |*renderer| renderer else return error.ReferenceFrameOnly;
        return .{ .view = renderer.screen_shadows.result.view, .layout = gpu.main_pass.sampled_layout };
    }

    // Depth only, forward compare and dynamic bias. See the shadow hook.
    pub fn sunShadowFormats(self: *const Engine) error{ReferenceFrameOnly}!gpu.pipeline.Formats {
        const renderer = if (self.renderer) |*renderer| renderer else return error.ReferenceFrameOnly;
        return .{ .depth = renderer.shadows.map.format };
    }

    pub fn sunShadowSetLayout(self: *const Engine) error{ReferenceFrameOnly}!gpu.vk.DescriptorSetLayout {
        const renderer = if (self.renderer) |*renderer| renderer else return error.ReferenceFrameOnly;
        return renderer.shadows.descriptorSetLayout();
    }

    // Shared across frame slots. Sample from the fragment stage of the prelight
    // hook or the main pass, or from a dispatch in the prelight hook.
    pub fn sunShadowSet(self: *const Engine) error{ReferenceFrameOnly}!gpu.vk.DescriptorSet {
        const renderer = if (self.renderer) |*renderer| renderer else return error.ReferenceFrameOnly;
        return renderer.shadows.descriptorSet();
    }

    // The block written for this frame, available during recording.
    pub fn sunShadowBlock(self: *const Engine) error{ReferenceFrameOnly}!gpu.uniforms.SunShadow {
        if (self.renderer == null) return error.ReferenceFrameOnly;
        return self.sun_shadow_block;
    }

    pub fn depthPrepassFormats(self: *const Engine) error{ReferenceFrameOnly}!gpu.pipeline.Formats {
        const renderer = if (self.renderer) |*renderer| renderer else return error.ReferenceFrameOnly;
        return gpu.Renderer.depthPrepassFormats(renderer.depth.format);
    }

    pub fn targetExtent(self: *const Engine) gpu.vk.Extent2D {
        const colour = self.colourTarget();
        return .{ .width = colour.width, .height = colour.height };
    }

    pub fn mainPassFormats(self: *const Engine) gpu.pipeline.Formats {
        if (self.renderer) |*renderer| return renderer.mainPassFormats();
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

    // What the loop has measured and decided, as of the last frame, in one
    // value. A readout takes it once instead of reaching into the fields the
    // loop writes, so those stay free to change shape.
    pub const Stats = struct {
        // The last closed FPS window, and the host phases' mean and longest
        // frame over it. Null and zero until a window has closed.
        fps: ?time_module.FpsCounter.Report,
        phases: time_module.FramePhases,
        longest: time_module.FramePhases,
        // Counts every closed window, so a reader can tell a new report from
        // one it has seen.
        closed_windows: u64,
        // The last frame slot back from the device, by pass. Null without a
        // timer or before the first slot returns.
        gpu: ?gpu.timing.Frame,
        output: platform.Extent2D,
        target: platform.Extent2D,
        // Output pixels per target texel: the pixel grid's, 1 without one.
        pixel_scale: u32,
        fog_volumes: u32,
        // Frame zero's sun map fit. Null under the reference renderer, whose
        // cascades each have their own.
        shadow_fit: ?scene.SunShadowFit,
        recorded_frames: u64,
        presented_frames: u64,
    };

    pub fn stats(self: *const Engine) Stats {
        const output = self.swapchain.currentExtent();
        return .{
            .fps = self.metrics.last_fps,
            .phases = self.metrics.last_phases,
            .longest = self.metrics.last_longest,
            .closed_windows = self.metrics.closed_windows,
            .gpu = self.last_gpu,
            .output = output,
            .target = self.renderExtent(),
            .pixel_scale = if (self.renderer_options.pixel_art) |art| pixelGrid(output, art).scale else 1,
            .fog_volumes = self.fog_count,
            .shadow_fit = if (self.renderer_options.frame_renderer == .frame_zero) self.shadows.frame_zero.fit else null,
            .recorded_frames = self.recorded_frames,
            .presented_frames = self.presented_frames,
        };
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

    // For a camera anchored at an origin the application moves with it, as a
    // large world keeps its coordinates small: `delta` is the new origin less
    // the old one, in the units the camera is in, found by the application in
    // whatever precision its own positions carry. Called any number of times
    // between two frames, the shifts add. Call before refitSun so only fits
    // in the old coordinates are shifted.
    pub fn shiftOrigin(self: *Engine, delta: [3]f64) void {
        for (&self.origin_shift, delta) |*total, part| total.* += part;
        if (self.shadows.sun) |*sun| {
            sun.cascades.shiftOrigin(.{ @floatCast(delta[0]), @floatCast(delta[1]), @floatCast(delta[2]) });
        }
    }

    // The frame's cameras for an application pipeline that jitters its own
    // samples and writes its own motion (`include/temporal.slang`). Valid from
    // the compute hook to the end of the frame's hooks.
    pub fn temporalFrame(self: *const Engine) gpu.uniforms.TemporalFrame {
        return self.temporal_frame;
    }

    // Binding 0 is a vertex and fragment uniform buffer. The layout lives
    // from reference renderer initialization through engine teardown.
    pub fn temporalLayout(self: *Engine) error{ReferenceFrameOnly}!gpu.vk.DescriptorSetLayout {
        return (try self.referenceRenderer()).temporalLayout();
    }

    // Bind the current frame slot's set with no dynamic offsets in the prelight
    // or record hook. The engine fills the slot before the frame's compute hook.
    pub fn temporalSet(self: *Engine, frame_index: usize) (error{ReferenceFrameOnly} || gpu.renderer.FrameError)!gpu.vk.DescriptorSet {
        return (try self.referenceRenderer()).temporalSet(frame_index);
    }

    // A camera cut: the next frame's resolve takes that frame alone, and the
    // motion it is drawn with starts from its own camera rather than from the
    // view it cut away from.
    pub fn resetTemporalHistory(self: *Engine) !void {
        const renderer = try self.referenceRenderer();
        renderer.resetTemporalHistory();
        if (comptime upscaling.fsr_available) self.fsr_state.reset = true;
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
    //
    // This is the one drain an application's teardown needs. Frames are
    // submitted from the loop only, and every other submission the engine
    // makes waits for itself (`gpu.Transfer.finish`). So outside `run` no
    // engine work is in flight, and resources made before it, released in
    // `defer`s after it or on an error before it, need no wait of their own.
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
            if (self.indirect.completion == self.frame_index) {
                if (self.indirect.field) |*field| field.complete();
                self.indirect.completion = null;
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
            if (self.renderer) |*renderer| {
                if (self.shadows.takeSunRefitBox()) |box| {
                    const view = self.sunCascadeView(self.camera.placement().position);
                    self.shadows.refitSun(renderer, self.look.lights, box, view);
                }
            }
            // After the update, which may have refitted the sun and started a
            // fade, so the frame of the bake shows the older map whole.
            if (self.frame3d != null) {
                if (level.world.takeStreamedChange() != null) {
                    self.shadows.frame_zero.dirty = true;
                    self.shadows.overhead.dirty = true;
                }
            } else if (self.shadows.sun) |*sun| {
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
            const bake_candidate: ?u32 = if (self.shadows.sun) |*sun| sun.cascades.candidate() else null;
            const caster_box: ?zm.Mat = if (self.shadows.sun) |*sun| box: {
                const cascade = &sun.cascades.cascades[bake_candidate.?];
                if (cascade.bake != .cached) break :box null;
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
            // FSR states its own cycle; the resolve takes the look's.
            const jitter_phases = phases: {
                if (self.frame3d != null) break :phases @as(u32, 0);
                if (comptime upscaling.fsr_available) {
                    if (look.jitter_phases > 0) {
                        if (self.fsr_state.jitterPhases(render_extent.width, outputExtent(self.swapchain.currentExtent()).width)) |phases|
                            break :phases phases;
                    }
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
            const frame_camera = jitterCamera(gpu.uniforms.vulkanClipCamera(.{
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
            self.temporal_frame = .{
                .view_projection = gpu.uniforms.vulkanClip(gpu.mat4(view_projection)),
                .previous_view_projection = gpu.uniforms.vulkanClip(gpu.uniforms.shiftOrigin(
                    gpu.mat4(self.previous_view_projection orelse view_projection),
                    self.origin_shift,
                )),
                .jitter = self.frame_jitter ++ self.previous_frame_jitter,
                .extent = .{ @floatFromInt(render_extent.width), @floatFromInt(render_extent.height) },
                .history_valid = @intFromBool(self.previous_view_projection != null),
                // The soft gather would blur what the finer texels bring.
                .texture_bias = switch (look.temporal_gather) {
                    .soft => 0,
                    .sharp, .steady => @log2(@as(f32, @floatFromInt(render_extent.height)) /
                        @as(f32, @floatFromInt(outputExtent(self.swapchain.currentExtent()).height))),
                },
            };
            // waitForGpu above waited for this slot's fence, so its previous
            // GPU readers have finished before the mapped write.
            if (self.renderer) |*renderer|
                try renderer.writeTemporalFrame(self.frame_index, self.temporal_frame);

            const screen_shadow = shadow: {
                const renderer = if (self.renderer) |*renderer| renderer else break :shadow null;
                const shadow_frame = look.screenShadowFrame(
                    self.shadows.sunToward(look.lights),
                    zmatOf(frame_camera.block.view_projection),
                    .{ @intCast(renderer.depth.width), @intCast(renderer.depth.height) },
                ) orelse break :shadow null;
                // Retry a rejected variant after the requested sample counts change.
                if (self.rejected_screen_shadow_samples) |rejected| {
                    if (std.meta.eql(rejected, shadow_frame.samples)) break :shadow null;
                    self.rejected_screen_shadow_samples = null;
                }
                renderer.screen_shadows.prepare(shadow_frame.samples, &self.retirement) catch |err| {
                    self.rejected_screen_shadow_samples = shadow_frame.samples;
                    log.warn("screen shadows disabled for samples {d}/{d}/{d} (march/hard/fade): {t}", .{
                        shadow_frame.samples.march, shadow_frame.samples.hard, shadow_frame.samples.fade, err,
                    });
                    break :shadow null;
                };
                break :shadow shadow_frame;
            };

            var bake_storage: [scene.max_sun_cascades]gpu.renderer.SunBake = undefined;
            var sun_bakes: []const gpu.renderer.SunBake = &.{};
            var zero_fit: ?scene.SunShadowFit = null;
            var overhead_fit: ?scene.SunShadowFit = null;
            var shadow_moving = false;
            var overhead_moving = false;
            const zero_output = if (self.frame3d != null) try gpu.frame3d.Output.pushConstants(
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
                    self.shadows.frame_zero.moved = true;
                    self.shadows.overhead.moved = true;
                }
                if (self.shadows.overhead.needsBake(look.frame_zero.overhead)) {
                    overhead_fit = try scene.SunShadowFit.compute(scene.sphereAroundAabb(level.world.bounds), .{ 0, 1, 0 }, gpu.frame3d.overhead_map_size);
                } else {
                    overhead_moving = self.shadows.overhead.needsMovingBake(look.frame_zero.overhead);
                }
                if (self.shadows.frame_zero.needsBake(look.frame_zero.day)) {
                    // compute takes a vector toward the light and fits forward
                    // depth around every scene bound, independent of the eye.
                    zero_fit = try scene.SunShadowFit.compute(scene.sphereAroundAabb(level.world.bounds), look.frame_zero.day.toward, gpu.frame3d.shadow_map_size);
                } else {
                    shadow_moving = self.shadows.frame_zero.needsMovingBake(look.frame_zero.day);
                }
                const fit = zero_fit orelse self.shadows.frame_zero.fit;
                const matrix = if (fit) |view| gpu.uniforms.vulkanClip(gpu.mat4(view.view_proj)) else gpu.mat4(zm.identity());
                const ready = zero_fit != null or (frame3d.shadowReady() and self.shadows.frame_zero.source == look.frame_zero.day.source);
                try frame3d.update(self.frame_index, .{
                    .camera = (gpu.frame3d.Camera{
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
                        const overhead = overhead_fit orelse self.shadows.overhead.fit;
                        block.overhead_view_projection = if (overhead) |view| gpu.uniforms.vulkanClip(gpu.mat4(view.view_proj)) else gpu.mat4(zm.identity());
                        const overhead_ready = look.frame_zero.overhead and (overhead_fit != null or (frame3d.overheadReady() and overhead != null));
                        block.overhead = .{ 0, 0, 0, if (overhead_ready) 1 else 0 };
                        break :light block;
                    },
                });
            } else {
                // Plan the bakes before filling the sun block. The plan can
                // drop an older map and publish the layers this frame writes,
                // and the block has to name the layers the lookup can read.
                sun_bakes = self.shadows.sunBakes(look.sun_shadow, level.world.castersMove(), bake_candidate, &bake_storage);
                self.sun_shadow_block = self.shadows.sunBlock(look.sun_shadow, look.lights, time.index);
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
                    .sun_shadow = self.sun_shadow_block,
                    .local_shadow = look.local_shadow,
                    .shadow_view_projections = self.shadows.localMatrices(),
                    // With the sky installed the environment cube holds it, so the
                    // reflections and the background take none of the ambient on
                    // top. Set here rather than once in `setAtmosphere`: an
                    // application writing its ambient each step would otherwise
                    // put the default share back and count the sky twice.
                    .ambient = look.frameAmbient(self.renderer.?.atmosphere != null),
                    .probe_grid = self.indirect.grid,
                    .debug = .{
                        .view = look.debug_view,
                        .probe_test = look.probe_test,
                        .screen_shadow_strength = if (look.screen_shadows.toward != null)
                            0
                        else if (screen_shadow != null)
                            look.screen_shadows.strength
                        else
                            1,
                    },
                    .halo = look.halo,
                    .clouds = look.frameClouds(time.index),
                    .high_clouds = look.high_clouds,
                    .stars = look.stars,
                    .moon = look.moon,
                });
            }

            self.metrics.record(.rings, phase.split());

            const commands = try frame.beginCommands(&self.context);
            // A clear recorded by an abandoned frame never reached the image.
            errdefer if (self.renderer) |*renderer| {
                renderer.screen_shadow_cleared = false;
            };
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
            try self.glyph_atlas.upload(commands, &self.fonts, self.frame_index);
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
                        .view_projection = gpu.uniforms.vulkanClip(gpu.mat4(fit.view_proj)),
                    });
                    self.shadows.frame_zero = .{ .fit = fit, .source = look.frame_zero.day.source, .dirty = false };
                } else if (shadow_moving) {
                    frame3d.recordShadowMoving(commands, self.frame_index, state.records);
                    self.shadows.frame_zero.moved = false;
                }
                if (overhead_fit) |fit| {
                    frame3d.recordOverhead(commands, self.frame_index, state.records, .{
                        .view_projection = gpu.uniforms.vulkanClip(gpu.mat4(fit.view_proj)),
                    });
                    self.shadows.overhead = .{ .fit = fit, .dirty = false };
                } else if (overhead_moving) {
                    frame3d.recordOverheadMoving(commands, self.frame_index, state.records);
                    self.shadows.overhead.moved = false;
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
                    .inverse_view_projection = gpu.mat4(zm.inverse(gpu.uniforms.vulkanClip(view_projection))),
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
                const target: gpu.frame3d.Output.Target = .{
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
                if (self.indirect.field) |*field| {
                    indirect_finished = try field.recordPreparation(commands, look.indirect_progress, self.indirect.settings.max_probes_per_frame);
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
                const CasterHooks = struct {
                    components: @TypeOf(components),
                    engine: *Engine,
                    level: *Level,

                    fn record(context: *const anyopaque, buffer: gpu.vk.CommandBuffer, pass: SunCasterPass) anyerror!void {
                        const hooks: *const @This() = @ptrCast(@alignCast(context));
                        try callHooks(hooks.components, "shadow", .{ hooks.engine, hooks.level, buffer, pass });
                    }
                };
                const caster_hooks: CasterHooks = .{ .components = components, .engine = self, .level = level };
                const has_shadow_hook = comptime hooks: {
                    for (@typeInfo(@TypeOf(components)).@"struct".field_types) |Pointer| {
                        if (@typeInfo(Pointer).pointer.child.hooks.shadow != null) break :hooks true;
                    }
                    break :hooks false;
                };
                self.renderer.?.recordShadowBake(commands, sun_bakes, frame_plan, if (has_shadow_hook) .{
                    .context = &caster_hooks,
                    .record = CasterHooks.record,
                } else null) catch |err| {
                    self.shadows.abandonSunBake();
                    return err;
                };
                // Every frame, for the renderer's first-frame transition; off, or
                // with nothing given a layer, it passes no layers and records
                // nothing after that, and the lookup reads nothing either.
                const local_on = look.local_shadow.strength > 0 and self.shadows.local_layer_count > 0;
                self.renderer.?.recordLocalShadowBake(
                    commands,
                    if (local_on) self.shadows.localBake(level.world.castersMove()) else .reuse,
                    if (local_on) self.shadows.localMatrices() else &.{},
                    frame_plan,
                );
                self.mark(commands, .shadow, .end);

                self.mark(commands, .depth, .begin);
                self.renderer.?.beginDepthPrepass(commands);
                self.renderer.?.recordDepthPrepass(commands, frame_plan);
                try callHooks(components, "prepass", .{ self, level, commands });
                self.renderer.?.endDepthPrepass(commands);
                self.mark(commands, .depth, .end);

                // Between the prepass and the shaded pass: the stored depth is
                // complete there and not yet loaded again.
                self.mark(commands, .screen_shadow, .begin);
                self.renderer.?.recordScreenShadow(commands, screen_shadow);
                self.mark(commands, .screen_shadow, .end);
                const occlusion = if (self.camera.projectionMatrix(ratio)) |projection|
                    look.occlusionFrame(projection, self.renderExtent().height, self.frame_jitter)
                else |_|
                    null;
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
                self.renderer.?.recordProbeLight(commands, self.frame_index, if (self.indirect.grid.enabled != 0) .{
                    .inverse_view_projection = gpu.mat4(zm.inverse(zmatOf(frame_camera.block.view_projection))),
                    .eye = eye,
                } else null, self.probe_inspection_requested);
                self.probe_inspection_requested = false;
                self.mark(commands, .probe_light, .end);

                // The cloud layer, for the background to read. With no last
                // frame to move from (the first, after a resize or a reset) the
                // pass drops its history, as the temporal resolve does.
                const clouds = look.cloudFrame(time.index, self.previous_cloud_offset, self.previous_view_projection == null);
                self.mark(commands, .cloud_shadow, .begin);
                self.renderer.?.recordCloudShadow(commands, self.frame_index, if (clouds != null) (if (self.shadows.sun) |sun| sun.index else null) else null);
                self.mark(commands, .cloud_shadow, .end);
                self.mark(commands, .clouds, .begin);
                self.renderer.?.recordCloudMarch(commands, self.frame_index, clouds);
                self.mark(commands, .clouds, .end);
                self.mark(commands, .cloud_resolve, .begin);
                self.renderer.?.recordCloudResolve(commands, clouds);
                self.mark(commands, .cloud_resolve, .end);
                self.previous_cloud_offset = look.clouds.offset;

                self.mark(commands, .main, .begin);
                self.renderer.?.holdDepth(commands);
                try callHooks(components, "prelight", .{ self, level, commands });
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
                // Charge the optional HDR overwrite to main, since it sets
                // the picture that the stages after main consume.
                if (look.debug_view == .motion)
                    self.renderer.?.recordMotionDebug(commands);
                self.mark(commands, .main, .end);

                // What the frame drew, as depth, for compute that reads it.
                self.mark(commands, .after_main, .begin);
                try callHooks(components, "depth", .{ self, level, commands });
                self.mark(commands, .after_main, .end);

                // After the application's depth readers and before the meter and
                // the chain, which read what it writes when it exists.
                self.mark(commands, .temporal, .begin);
                // The engine's own resolve takes any frame FSR does not.
                const upscaled = if (comptime upscaling.fsr_available)
                    try self.fsr_state.record(commands, &self.renderer.?, .{
                        .slot = @intCast(self.frame_index),
                        .jitter = self.frame_jitter,
                        .delta_seconds = time.delta,
                        .projection = self.camera.projection,
                        .look = look.fsr,
                    })
                else
                    false;
                if (!upscaled) self.renderer.?.recordTemporal(commands, .{
                    .jitter = self.frame_jitter,
                    .sky = gpu.temporal.skyFor(frame_camera),
                    .travel = gpu.temporal.travelFor(frame_camera, self.temporal_frame.previous_view_projection),
                    .gather = look.temporal_gather,
                });
                try callHooks(components, "picture", .{ self, level, commands });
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
                const present_target: gpu.post.Target = .{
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
            self.shadows.sun_frame += 1;
            if (indirect_finished) self.indirect.completion = self.frame_index;
            self.previous_view_projection = view_projection;
            self.previous_frame_jitter = self.frame_jitter;
            self.origin_shift = @splat(0);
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
        return self.glyph_atlas.handle;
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
    // places: the run from the shaper, the metrics from the face, the width
    // from the run and the atlas from the engine. A caller assembling them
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

    // One pass boundary, or nothing when no timer exists. Written from here
    // rather than from inside the renderer because which passes a frame is made
    // of is composition, and this loop is where that sequence is stated.
    fn mark(self: *const Engine, commands: gpu.vk.CommandBuffer, pass: gpu.timing.Pass, edge: gpu.timing.Edge) void {
        const timer = if (self.gpu_timer) |*value| value else return;
        timer.write(commands, &self.context, self.frame_index, pass, edge);
    }

    // A device matrix back into zmath's rows.
    fn zmatOf(m: gpu.Mat4) zm.Mat {
        return .{ zm.loadArr4(m[0]), zm.loadArr4(m[1]), zm.loadArr4(m[2]), zm.loadArr4(m[3]) };
    }

    // The framebuffer camera with this frame's sub-pixel offset applied to the
    // matrix the geometry is drawn through. The previous matrix stays as it
    // was, since motion is measured between unjittered positions, and the ray
    // basis stays too: the background is smooth at the scale of a pixel.
    // The presented image's extent, which the temporal resolve writes at.
    fn outputExtent(surface: anytype) gpu.vk.Extent2D {
        return .{ .width = surface.width, .height = surface.height };
    }

    fn upscalerDevice(self: *Engine) upscaling.Device {
        return .{
            .allocator = self.allocator,
            .context = &self.context,
            .memory = &self.memory,
            .frames = frames_in_flight,
            .profile = self.renderer_options.gpu_timing,
            .fp16 = self.renderer_options.fsr_fp16,
        };
    }

    fn jitterCamera(camera: gpu.uniforms.FramebufferCamera, offset: [2]f32) gpu.uniforms.FramebufferCamera {
        var moved = camera;
        moved.block.view_projection = gpu.uniforms.jitterClip(camera.block.view_projection, offset);
        moved.block.jitter = .{ offset[0], offset[1], 0, 0 };
        return moved;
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
        // The drain above covers the upscaler's images.
        if (comptime upscaling.fsr_available) {
            if (self.renderer) |*renderer| try self.fsr_state.rebuild(self.upscalerDevice(), renderer, self.look.fsr.tuning);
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
