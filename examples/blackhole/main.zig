const std = @import("std");
const gpu = @import("lenore-gpu");
const imui = @import("lenore-imui");
const lenore = @import("lenore");
const platform = @import("lenore-platform");
const zm = @import("zmath");

const log = std.log.scoped(.blackhole);

// A Schwarzschild black hole, integrated per pixel inside the engine's main
// pass.
//
// The whole picture comes out of one fullscreen draw the driver records, so
// this application loads no asset and its level is empty. What it does use is
// everything after the main pass: the disk's brightness spans orders of
// magnitude by construction, and the bloom chain and the tone operator are what
// turn that into a picture rather than a white disc.
//
// The shader reads no descriptor set, so recording it costs a pipeline bind, a
// push and three vertices, and nothing the scene bound can be disturbed.

const help =
    \\F1            settings
    \\F3            debug page
    \\left drag     orbit; release to throw
    \\mouse wheel   smooth optical zoom toward the centre
    \\escape        quit
;

// What the integration may spend: a budget of steps and the turn per step that
// spends it. The two are not independent, since a finer turn wants more steps
// to reach the same distance.
//
// Every step turns through at most `max_turn`, so winding once costs at least
// 2*pi/max_turn steps: 3.3 windings for this pair. That is a ceiling, not the
// reach: steps inside the disk are cut to a fraction of its thickness, turn
// through far less, and come out of the same budget. More steps change only
// the rays that run out of them, which the `ending` debug picture draws blue.
const max_steps: u32 = 160;
const max_turn: f32 = 0.131;
const windings: f32 = @as(f32, @floatFromInt(max_steps)) * max_turn / std.math.tau;

// The debug pictures, in the order the shader numbers them: the panel's names
// and what the debug page says each one answers.
const debug_names = [_][]const u8{ "render", "ending", "medium", "budget" };
const debug_meanings = [debug_names.len][]const u8{
    "the render",
    "ending: red captured, green escaped, blue out of budget",
    "samples taken inside the medium, against 64",
    "budget spent",
};

// Mirrors `PushConstants` in blackhole.slang.
//
// The offsets are the compiler's, read from the reflection JSON slangc emits
// beside the words: 0, 16, 32, 48 for the four vectors and then eleven scalars
// from 64 to 116, for 120 bytes. The asserts below hold this declaration to them,
// so a field inserted here fails the build instead of shifting every value the
// shader reads after it.
//
// `extern` so the field order is the declaration order.
const Push = extern struct {
    ray_right: [4]f32,
    ray_up: [4]f32,
    ray_front: [4]f32,
    eye: [4]f32,

    max_steps: u32,
    max_turn: f32,
    disk_inner: f32,
    disk_outer: f32,
    disk_temperature: f32,
    disk_spin: f32,
    doppler_colour: u32,
    exposure: f32,
    star_intensity: f32,
    time: f32,
    turbulence: f32,
    disk_thickness: f32,
    disk_opacity: f32,
    debug: u32,
};

comptime {
    std.debug.assert(@offsetOf(Push, "ray_right") == 0);
    std.debug.assert(@offsetOf(Push, "ray_up") == 16);
    std.debug.assert(@offsetOf(Push, "ray_front") == 32);
    std.debug.assert(@offsetOf(Push, "eye") == 48);
    std.debug.assert(@offsetOf(Push, "max_steps") == 64);
    std.debug.assert(@offsetOf(Push, "max_turn") == 68);
    std.debug.assert(@offsetOf(Push, "disk_inner") == 72);
    std.debug.assert(@offsetOf(Push, "disk_outer") == 76);
    std.debug.assert(@offsetOf(Push, "disk_temperature") == 80);
    std.debug.assert(@offsetOf(Push, "disk_spin") == 84);
    std.debug.assert(@offsetOf(Push, "doppler_colour") == 88);
    std.debug.assert(@offsetOf(Push, "exposure") == 92);
    std.debug.assert(@offsetOf(Push, "star_intensity") == 96);
    std.debug.assert(@offsetOf(Push, "time") == 100);
    std.debug.assert(@offsetOf(Push, "turbulence") == 104);
    std.debug.assert(@offsetOf(Push, "disk_thickness") == 108);
    std.debug.assert(@offsetOf(Push, "disk_opacity") == 112);
    std.debug.assert(@offsetOf(Push, "debug") == 116);
    std.debug.assert(@sizeOf(Push) == 120);
}

// Both stages read the block. The vertex stage builds the ray from the basis
// and the eye, and the fragment stage reads all of it, so a range naming one
// stage would leave the other reading a block it was not given.
const push_range: gpu.vk.PushConstantRange = .{
    .stage_flags = .{ .vertex_bit = true, .fragment_bit = true },
    .offset = 0,
    .size = @sizeOf(Push),
};

// The vertices the shader generates from `SV_VertexID`. It reads no buffer, so
// the pipeline declares no vertex input.
const vertex_count: u32 = 3;

// The one pipeline this application owns.
//
// Built against the main pass's formats, which are read from the renderer
// rather than named here: both are the first candidate the device's features
// carried, so neither is knowable before the device exists. A resize does not
// change them, so this outlives one.
//
// `.background` is the mode, and it is the correct one rather than a
// convenience. The draw sits at the far plane and tests depth without writing
// it, so it appears exactly where no opaque surface stands and a scene drawn
// alongside would occlude it.
// One module, one layout, one fullscreen pass. The table is the whole of what
// this example builds on the device.
const Spec = gpu.effect.Spec;
const LayoutConfig = gpu.pipeline.LayoutConfig;
const Shaders = gpu.effect.ShaderEffect(.{
    .modules = .{"blackhole"},
    .layouts = .{"blackhole"},
    .pipelines = .{
        .disk = Spec{ .module = "blackhole", .layout = "blackhole", .stage = .{ .graphics = .{
            .vertex = "vertexMain",
            .fragment = "fragmentMain",
            .mode = .background,
            .culling = .{ .fixed = .{} },
        } } },
    },
});

const Effect = struct {
    context: *const gpu.Context,
    shaders: Shaders,

    fn init(context: *const gpu.Context, formats: gpu.pipeline.Formats) !Effect {
        return .{
            .context = context,
            .shaders = try .init(context, .{
                .modules = .{ .blackhole = gpu.spirvWords(@embedFile("blackhole")) },
                .layouts = .{ .blackhole = LayoutConfig{ .push_constants = &.{push_range} } },
                .formats = formats,
            }),
        };
    }

    // Vulkan specification, vkDestroyPipeline and the rest: every submission
    // naming any of these must have completed. The caller drains the device.
    fn deinit(self: *Effect) void {
        self.shaders.deinit(self.context);
        self.* = undefined;
    }

    fn record(self: *const Effect, commands: gpu.vk.CommandBuffer, push: Push) void {
        const device = self.context.device;
        device.cmdBindPipeline(commands, .graphics, self.shaders.get(.disk));
        device.cmdPushConstants(
            commands,
            self.shaders.layoutFor(.disk),
            push_range.stage_flags,
            push_range.offset,
            push_range.size,
            @ptrCast(&push),
        );
        device.cmdDraw(commands, vertex_count, 1, 0, 0);
    }
};

// The disk, in the geometric units the shader works in: the hole's mass is one,
// so the horizon is at 2 and the innermost stable circular orbit at 6.
//
// The outer edge is a choice and the inner one is not.
//
// Fifty leaves a broad cool outer annulus around the hot centre. The emissive
// profile begins its final taper at r = 40 and reaches zero at this rim, so the
// boundary remains invisible while the disk itself extends across the frame.
const disk_inner: f32 = 6;
const disk_outer: f32 = 50;

// The half thickness as a fraction of the radius.
//
// Two things turn on it, and the second is not obvious. It is what makes this
// gas rather than a plane: at zero every ray meets the disk once and returns
// one sample, which is a textured surface however good the texture.
//
// It also decides whether the shadow stays dark. The eye sits at `default_pitch`
// above the plane, so a ray aimed at the hole travels at a constant
// tan(pitch) / thickness scale heights the whole way in. At 0.06 against a
// pitch of 0.14 that is 2.3 heights, where the Gaussian still leaves 0.066, and
// over the thirty-odd units of path it gathers a visible haze across the
// shadow. Halving the thickness doubles the height and the Gaussian answers
// exponentially.
const disk_thickness: f32 = 0.03;

// How opaque the fluid is along the path. Enough that a dense filament takes a
// visible bite out of what is behind it, which is where the dark lanes across a
// bright disk come from, and not so much that the far side stops showing
// through: an accretion disk is not a wall.
const disk_opacity: f32 = 0.9;

// The inner-edge parameter of the temperature profile. Not a temperature the
// disk reaches: the profile peaks at 0.488 of this, so the hottest annulus is
// near 10700 K. At r = 40, where the outer taper begins, it is about 4700 K.
// That range makes the outer disk warm and carries the centre into blue-white.
//
// A stellar-mass hole accreting near its limit peaks in soft X-rays, which has
// no visible colour. This scale is therefore an authored visible-light mapping,
// not a claim about the physical mass or accretion rate.
const disk_temperature: f32 = 22000;

// Outside the disk and far from the hole. The second is what the shader's own
// comment asks for, since the photon energy is taken as one and that is exact
// only for an eye at infinity, with an error of order 1/r here; the first is
// because an eye inside the annulus has the disk around it rather than in front
// of it.
//
// At this distance the disk spans about seventy degrees and the shadow about
// five, which is roughly the framing the published visualisations use.
const default_distance: f32 = 55;

// Just off the plane. Edge-on hides the disk behind its own inner edge and
// face-on removes the beaming asymmetry, which is the most physical thing in
// the picture.
const default_pitch: f32 = -0.14;

// Zoom changes the projection rather than moving the eye. The ray integrator
// assumes that the eye stays outside the disk, while narrowing the field of view
// can magnify the photon ring without violating that assumption. Multiplying
// tan(fov / 2) makes every wheel notch the same image-space magnification.
const zoom_step: f32 = 0.82;
const min_fov_y: f32 = 0.02;
const max_fov_y: f32 = std.math.pi / 2.0;
const zoom_response: f32 = 12;
const zoom_snap: f32 = 1e-4;

// Where the unshifted peak of the disk lands, in the units the tone operator
// renders one as white, before the panel's stops. Below the bloom threshold
// (`gpu.bloom.Settings`: one, full contribution at three), so what glows is
// the approaching edge, which the Doppler shift brightens, and not the disk
// as a whole.
const default_exposure: f32 = 0.55;

// The panel's ranges. Exposure is in stops around `default_exposure`, because
// what the eye compares is a ratio and a linear slider would spend its length
// on the bright end.
const exposure_range: imui.SliderRange = .{ .min = -4, .max = 4, .step = 0.1 };
const thickness_range: imui.SliderRange = .{ .min = 0.005, .max = 0.12, .step = 0.005 };
const opacity_range: imui.SliderRange = .{ .min = 0, .max = 6, .step = 0.05 };

const interface_font_points = 15;

const Driver = struct {
    pub const hooks: lenore.Hooks(Driver) = .{
        .ui_regions = onUiRegions,
        .event = onEvent,
        .update = onUpdate,
        .record = onRecord,
        .ui_draw = onUiDraw,
    };

    effect: *const Effect,
    orbit: lenore.OrbitCamera = .{},

    // Half-height of the requested projection at unit depth. Null means the
    // camera has reached it and no zoom work remains.
    zoom_target: ?f32 = null,

    exposure_stops: f32 = 0,
    star_intensity: f32 = 1.6,

    // How far the temperature swings. A fifth, because the band response is
    // exponential in the reciprocal temperature: this is already several times
    // in brightness, and more would be noise rather than structure.
    turbulence: f32 = 0.2,

    thickness: f32 = disk_thickness,
    opacity: f32 = disk_opacity,
    reversed: bool = false,

    // Whether the palette follows the shifted temperature. On, because the
    // colour split across the inner edge is the physical statement; off is the
    // authored look, kept on the panel because the two are worth comparing
    // side by side.
    doppler_colour: bool = true,

    // Accumulated from the frame deltas rather than read from the clock. The
    // hook that carries a time runs after the one that records, so this is the
    // previous frame's total, one frame stale and invisible at any rate the
    // disk turns at.
    elapsed: f32 = 0,

    // Which picture the fragment stage returns, an index into `debug_names`.
    debug: usize = 0,

    panel: lenore.debug.Panel,
    page_open: bool = false,
    // Null where the system's monospace face did not open; the page then uses
    // the interface font. Opened once at the starting output's scale, as the
    // interface font is: `Fonts` never reclaims a face, so reopening on every
    // scale change spends the face budget.
    debug_font: ?lenore.FontId,
    machine: lenore.debug.Machine,

    fn exposure(self: *const Driver) f32 {
        return default_exposure * std.math.exp2(self.exposure_stops);
    }

    fn spin(self: *const Driver) f32 {
        return if (self.reversed) -1 else 1;
    }

    pub fn onUiRegions(self: *Driver, engine: *lenore.Engine, _: *lenore.Level, ui: *imui.WidgetContext) !void {
        try self.panel.regions(engine, ui, settings, self);
    }

    pub fn onEvent(self: *Driver, engine: *lenore.Engine, event: platform.Event, ui_consumed: bool) !void {
        // After the UI's answer, so an escape that releases a focused control
        // does not also quit.
        if (ui_consumed) return;
        switch (event.payload) {
            .scroll => |scroll| if (scroll.line_delta[1] != 0)
                self.queueZoom(engine, scroll.line_delta[1]),
            .key => |key| if (key.action == .press) switch (key.physical) {
                .escape => engine.requestExit(),
                .f1 => self.panel.toggle(),
                .f3 => self.page_open = !self.page_open,
                else => {},
            },
            else => {},
        }
    }

    fn queueZoom(self: *Driver, engine: *lenore.Engine, wheel_delta: f32) void {
        if (!std.math.isFinite(wheel_delta)) return;

        switch (engine.camera.projection) {
            .perspective => |perspective| {
                const current = @tan(perspective.fov_y * 0.5);
                const requested = self.zoom_target orelse current;
                const factor = std.math.pow(f32, zoom_step, wheel_delta);
                self.zoom_target = std.math.clamp(
                    requested * factor,
                    @tan(min_fov_y * 0.5),
                    @tan(max_fov_y * 0.5),
                );
            },
            // This driver zooms by the field of view and never sets another
            // projection.
            .orthographic => {},
        }
    }

    fn advanceZoom(self: *Driver, engine: *lenore.Engine, delta: f32) void {
        const target = self.zoom_target orelse return;

        switch (engine.camera.projection) {
            .perspective => |*perspective| {
                const current = @tan(perspective.fov_y * 0.5);
                const response = 1.0 - @exp(-zoom_response * delta);
                var next = current + (target - current) * response;
                if (@abs(next - target) <= zoom_snap * target) {
                    next = target;
                    self.zoom_target = null;
                }
                perspective.fov_y = 2.0 * std.math.atan(next);
            },
            .orthographic => self.zoom_target = null,
        }
    }

    pub fn onRecord(
        self: *Driver,
        engine: *lenore.Engine,
        _: *lenore.Level,
        commands: gpu.vk.CommandBuffer,
    ) !void {
        const ratio = engine.aspect();
        const basis = try engine.camera.rayBasis(ratio);
        const eye = engine.camera.placement().position;

        // Through the same conversion the engine's own camera block goes
        // through, and not around it.
        //
        // The scene's basis is in world orientation, where the vertical axis
        // points up. A shader building `front + right * x + up * y` indexes it
        // by a device coordinate, and Vulkan's device y points down, so the two
        // disagree by a sign. `vulkanClipCamera` is where that sign lives; a
        // shader taking the basis directly draws the world inverted about the
        // horizon, which on this subject looks like the near half of the disk
        // being cut away and the shadow standing in front of it.
        const framebuffer = gpu.uniforms.vulkanClipCamera(.{
            .view_projection = gpu.mat4(zm.identity()),
            .position = .{ eye[0], eye[1], eye[2], 1 },
            .ray_right = lane(basis.right),
            .ray_up = lane(basis.up),
            .ray_front = lane(basis.front),
            .previous_view_projection = gpu.mat4(zm.identity()),
        }).block;

        self.effect.record(commands, .{
            .ray_right = framebuffer.ray_right,
            .ray_up = framebuffer.ray_up,
            .ray_front = framebuffer.ray_front,
            .eye = .{ eye[0], eye[1], eye[2], 1 },
            .max_steps = max_steps,
            .max_turn = max_turn,
            .disk_inner = disk_inner,
            .disk_outer = disk_outer,
            .disk_temperature = disk_temperature,
            .disk_spin = self.spin(),
            .doppler_colour = @intFromBool(self.doppler_colour),
            .exposure = self.exposure(),
            .star_intensity = self.star_intensity,
            .time = self.elapsed,
            .turbulence = self.turbulence,
            .disk_thickness = self.thickness,
            .disk_opacity = self.opacity,
            .debug = @intCast(self.debug),
        });
    }

    pub fn onUpdate(
        self: *Driver,
        engine: *lenore.Engine,
        _: *lenore.Level,
        time: lenore.FrameTime,
    ) !void {
        // The clamped delta and not the wall interval: the disk may not teleport
        // after a stall.
        self.elapsed += time.delta;
        self.advanceZoom(engine, time.delta);
    }

    pub fn onUiDraw(self: *Driver, engine: *lenore.Engine, _: *lenore.Level, ui: *imui.WidgetContext) !void {
        const font = self.debug_font orelse engine.interface_font;
        if (self.page_open and font != null) {
            var page: lenore.debug.Page = .begin(engine, ui, font.?, .{ .right_top = self.panel.bottom() });
            try page.engineSections(&self.machine);
            const renderer = try engine.referenceRenderer();
            const readout: Readout = .{
                .driver = self,
                .camera = &engine.camera,
                .bloom_chains = renderer.bloomChains(),
                .bloom_levels = renderer.bloomLevels(),
            };
            try page.show(.right, lenore.debug.colours.orange, diskSection, &readout);
        }
        try self.panel.draw(engine, ui, settings, self);
    }
};

// The panel's rows, written once and walked by each of its passes.
fn settings(rows: *lenore.debug.PanelRows, driver: *Driver) !void {
    try rows.heading("Disk");
    _ = try rows.slider("Half thickness, r", &driver.thickness, thickness_range, "{d:.3}");
    _ = try rows.slider("Opacity", &driver.opacity, opacity_range, "{d:.2}");
    _ = try rows.checkbox("Reversed", &driver.reversed);
    try rows.heading("Picture");
    _ = try rows.slider("Exposure, stops", &driver.exposure_stops, exposure_range, "{d:.1}");
    _ = try rows.checkbox("Doppler colour", &driver.doppler_colour);
    _ = try rows.choice("Debug", &debug_names, &driver.debug);
}

// What the debug page's disk section reads.
const Readout = struct {
    driver: *const Driver,
    camera: *const @FieldType(lenore.Engine, "camera"),
    // The chain's own counters, not the setting: what a look asked for and
    // what was recorded are two different things. A glow that is not there is
    // either a chain that never ran or a disk under the threshold, and these
    // two numbers separate them.
    bloom_chains: u64,
    bloom_levels: u32,
};

fn diskSection(section: *lenore.debug.Section, readout: *const Readout) void {
    const driver = readout.driver;
    section.line().point("Eye", readout.camera.placement().position);
    const view = section.line();
    switch (readout.camera.projection) {
        .perspective => |perspective| view.field("FOV", "{d:.2} deg", .{std.math.radiansToDegrees(perspective.fov_y)}),
        .orthographic => view.field("FOV", "orthographic", .{}),
    }
    section.line().field("Budget", "{d} steps at {d:.3} rad, {d:.1} windings", .{ max_steps, max_turn, windings });
    const disk = section.line();
    disk.field("Disk", "r {d}..{d}", .{ disk_inner, disk_outer });
    disk.field("Spin", "{d}", .{driver.spin()});
    const picture = section.line();
    picture.field("Exposure", "x{d:.2}", .{driver.exposure()});
    picture.field("Bloom", "{d} chains over {d} levels", .{ readout.bloom_chains, readout.bloom_levels });
    section.line().field("Picture", "{s}", .{debug_meanings[driver.debug]});
}

// A direction in the four lanes the shader's vector field has. The last one is
// the alignment's padding and is read by nothing.
fn lane(direction: [3]f32) [4]f32 {
    return .{ direction[0], direction[1], direction[2], 0 };
}

const checking = @import("builtin").mode.runtimeSafety();
var debug_allocator: std.heap.DebugAllocator(.{}) = .init;

pub fn main() !void {
    const gpa = if (checking) debug_allocator.allocator() else std.heap.smp_allocator;
    defer if (checking) {
        _ = debug_allocator.deinit();
    };

    var engine: lenore.Engine = undefined;
    try engine.init(gpa, .{
        .title = "Lenore: Schwarzschild",
        .extent = .{ .width = 1280, .height = 720 },
        // Nothing is drawn from an asset, and zero is how that is said.
        .frame_capacity = .{ .instances = 0, .joints = 0 },
        .morph_capacity = .{ .meshes = 0, .weights = 0 },
        .material_capacity = 0,
        .interface_font = .{ .points = interface_font_points },
        // 4096 quads, at four vertices and six indices each. The debug page
        // draws every glyph twice, its shadow and its ink, and with the panel
        // open the two do not fit in the pass's default of 2048.
        .ui_capacity = .{ .vertices = 4 * 4096, .indices = 6 * 4096 },
    });
    defer engine.deinit();

    engine.camera.anchor = .{ .orbit = .{ .target = .{ 0, 0, 0 }, .distance = default_distance } };
    engine.camera.pitch = default_pitch;

    // The disk carries its brightness in the target's own units and the chain
    // is what spreads it, so bloom is not decoration here: without it the
    // beamed edge is a hard white line rather than something that glows.
    engine.look.bloom = .{};

    var level: lenore.Level = .empty(gpa);
    defer level.deinit(&engine.textures);

    var effect = try Effect.init(&engine.context, engine.mainPassFormats());
    // Before the engine's own teardown, which destroys the device under it.
    // `run` has drained by the time this runs, however it returned.
    defer effect.deinit();

    var driver: Driver = .{
        .effect = &effect,
        .panel = .init(&engine, .right),
        .debug_font = try lenore.debug.openFont(&engine, engine.io, engine.fontPixels(lenore.debug.font_points)),
        .machine = .init(engine.context.properties),
    };
    log.info("{s}", .{help});

    // The orbit first, so a throw has moved the camera before the driver's own
    // update reads it.
    try engine.run(&level, .{ &driver.orbit, &driver });
}
