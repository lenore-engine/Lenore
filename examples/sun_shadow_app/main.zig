const std = @import("std");
const gpu = @import("lenore-gpu");
const imui = @import("lenore-imui");
const lenore = @import("lenore");
const platform = @import("lenore-platform");
const scene = @import("lenore-scene");
const res = @import("lenore-resources");

const shader = gpu.spirvWords(@embedFile("sun_shadow_app"));
const elevation = 10.0 * std.math.pi / 180.0;
const caster_box: res.Aabb = .{ .min = .{ -28, 0, -28 }, .max = .{ 28, 2, 28 } };
const vertex_count = 6 + 3 * 36;
const vertex_entry = "vertexMain";
const motion_entry = "fragmentMotion";
const shade_entry = "fragmentShade";

const Uniforms = extern struct {
    temporal: gpu.uniforms.TemporalFrame,
    toward: [4]f32,
};

comptime {
    std.debug.assert(@sizeOf(Uniforms) == 176);
    std.debug.assert(@offsetOf(Uniforms, "toward") == 160);
}

const UniformRing = gpu.per_frame.PerFrame(Uniforms);
const Sets = gpu.descriptors.Sets(&.{
    .{ .slot = 0, .name = "frame", .kind = .uniform_buffer, .stages = .{ .vertex_bit = true, .fragment_bit = true } },
    .{ .slot = 1, .name = "sun_shadow", .kind = .uniform_buffer, .stages = .{ .fragment_bit = true } },
});

const SunRing = gpu.per_frame.PerFrame(gpu.uniforms.SunShadow);
const caster_push: gpu.vk.PushConstantRange = .{
    .stage_flags = .{ .vertex_bit = true },
    .offset = 0,
    .size = @sizeOf(gpu.Mat4),
};

const Effect = struct {
    uniforms: UniformRing,
    sets: Sets,
    sun: SunRing,
    caster_layout: gpu.vk.PipelineLayout,
    caster: gpu.vk.Pipeline,
    layout: gpu.vk.PipelineLayout,
    prepass: gpu.vk.Pipeline,
    shade: gpu.vk.Pipeline,

    fn init(engine: *lenore.Engine) !Effect {
        // Checked when the example starts and not at compile time: the module
        // includes the whole sun lookup, and scanning it in the compiler's
        // comptime interpreter took minutes.
        const motion_outputs = try gpu.spirv.fragmentOutputs(shader, motion_entry);
        const shade_outputs = try gpu.spirv.fragmentOutputs(shader, shade_entry);
        if (motion_outputs != 0b001 or shade_outputs != 0b101) return error.UnexpectedFragmentOutputs;
        const context = &engine.context;
        const device = context.device;
        var uniforms = try UniformRing.init(context, &engine.memory, engine.frames.len, 1, .{ .uniform_buffer_bit = true });
        errdefer uniforms.deinit();
        var sets = try Sets.init(context, engine.allocator, engine.frames.len);
        errdefer sets.deinit(context, engine.allocator);
        var sun = try SunRing.init(context, &engine.memory, engine.frames.len, 1, .{ .uniform_buffer_bit = true });
        errdefer sun.deinit();
        const module = try gpu.pipeline.createModule(context, shader);
        defer device.destroyShaderModule(module, null);
        const layout = try gpu.pipeline.createLayout(context, .{ .descriptor_sets = &.{ sets.layout, try engine.sunShadowSetLayout() } });
        errdefer device.destroyPipelineLayout(layout, null);
        const prepass = try gpu.pipeline.create(context, .{
            .layout = layout,
            .formats = try engine.depthPrepassFormats(),
            .mode = .solid,
            .vertex_input = .none,
            .culling = .{ .fixed = .{} },
            .stages = .{ .vertex = .{ .module = module, .entry_point = vertex_entry }, .fragment = .{ .module = module, .entry_point = motion_entry } },
        });
        errdefer device.destroyPipeline(prepass, null);
        const shade = try gpu.pipeline.create(context, .{
            .layout = layout,
            .formats = engine.mainPassFormats(),
            .mode = .pretested,
            .vertex_input = .none,
            .culling = .{ .fixed = .{} },
            .stages = .{ .vertex = .{ .module = module, .entry_point = vertex_entry }, .fragment = .{ .module = module, .entry_point = shade_entry } },
        });
        errdefer device.destroyPipeline(shade, null);
        const caster_layout = try gpu.pipeline.createLayout(context, .{ .push_constants = &.{caster_push} });
        errdefer device.destroyPipelineLayout(caster_layout, null);
        const caster = try gpu.pipeline.create(context, .{
            .layout = caster_layout,
            .formats = try engine.sunShadowFormats(),
            .mode = .solid,
            .depth_direction = gpu.shadow.depth_direction,
            .depth_bias = gpu.shadow.depth_bias,
            .vertex_input = .none,
            .culling = .{ .fixed = .{} },
            .stages = .{ .vertex = .{ .module = module, .entry_point = "vertexCaster" } },
        });
        for (0..engine.frames.len) |slot| {
            sets.writeBuffers(context, slot, .{ .frame = uniforms.sourceAt(slot), .sun_shadow = sun.sourceAt(slot) });
        }
        return .{
            .uniforms = uniforms,
            .sets = sets,
            .sun = sun,
            .layout = layout,
            .prepass = prepass,
            .shade = shade,
            .caster_layout = caster_layout,
            .caster = caster,
        };
    }

    fn deinit(self: *Effect, engine: *lenore.Engine) void {
        const device = engine.context.device;
        device.destroyPipeline(self.shade, null);
        device.destroyPipeline(self.prepass, null);
        device.destroyPipelineLayout(self.layout, null);
        self.sets.deinit(&engine.context, engine.allocator);
        device.destroyPipeline(self.caster, null);
        device.destroyPipelineLayout(self.caster_layout, null);
        self.sun.deinit();
        self.uniforms.deinit();
    }

    fn draw(self: *const Effect, engine: *lenore.Engine, commands: gpu.vk.CommandBuffer, pipeline: gpu.vk.Pipeline) !void {
        const device = engine.context.device;
        device.cmdBindPipeline(commands, .graphics, pipeline);
        device.cmdBindDescriptorSets(commands, .graphics, self.layout, 0, &.{self.sets.set(engine.frame_index)}, &.{});
        if (pipeline == self.shade) {
            device.cmdBindDescriptorSets(commands, .graphics, self.layout, 1, &.{try engine.sunShadowSet()}, &.{});
        }
        device.cmdDraw(commands, vertex_count, 1, 0, 0);
    }
};

const Driver = struct {
    pub const hooks: lenore.Hooks(Driver) = .{
        .event = onEvent,
        .update = onUpdate,
        .shadow = onShadow,
        .ui_regions = onUiRegions,
        .ui_draw = onUiDraw,
        .prepass = onPrepass,
        .record = onRecord,
    };

    effect: *const Effect,
    panel: lenore.debug.Panel,
    light: [1]gpu.uniforms.Light = undefined,
    every_frame: bool = false,
    rotating: bool = false,
    azimuth: f32 = 0.65,
    log_ns: u64 = 0,
    log_bakes: u64 = 0,

    fn updateLight(self: *Driver, engine: *lenore.Engine) void {
        const direction = [3]f32{ @cos(elevation) * @cos(self.azimuth), -@sin(elevation), @cos(elevation) * @sin(self.azimuth) };
        self.light[0] = .directional(.{ 1, 1, 1 }, 2.5, direction);
        engine.look.lights = &self.light;
    }

    fn onEvent(self: *Driver, engine: *lenore.Engine, event: platform.Event, ui_consumed: bool) !void {
        if (ui_consumed) return;
        const key = switch (event.payload) {
            .key => |key| key,
            else => return,
        };
        if (key.action != .press) return;
        switch (key.physical) {
            .escape => engine.requestExit(),
            .f1 => self.every_frame = !self.every_frame,
            .f2 => self.rotating = !self.rotating,
            .f3 => self.panel.toggle(),
            else => {},
        }
    }

    fn rows(panel_rows: *lenore.debug.PanelRows, self: *Driver) !void {
        try panel_rows.heading("Sun cascades");
        _ = try panel_rows.checkbox("Near cascade every frame", &self.every_frame);
        _ = try panel_rows.checkbox("Rotate light", &self.rotating);
        try panel_rows.sunShadow(&panel_rows.engine.look.sun_shadow);
    }

    fn onUiRegions(self: *Driver, engine: *lenore.Engine, _: *lenore.Level, ui: *imui.WidgetContext) !void {
        try self.panel.regions(engine, ui, rows, self);
    }

    fn onUiDraw(self: *Driver, engine: *lenore.Engine, _: *lenore.Level, ui: *imui.WidgetContext) !void {
        try self.panel.draw(engine, ui, rows, self);
    }

    fn onUpdate(self: *Driver, engine: *lenore.Engine, _: *lenore.Level, time: lenore.FrameTime) !void {
        if (self.rotating) self.azimuth = @mod(self.azimuth + 0.12 * time.delta, 2 * std.math.pi);
        self.updateLight(engine);
        var modes: [scene.max_sun_cascades]scene.SunCascadeBakeMode = @splat(.cached);
        if (self.every_frame) modes[0] = .every_frame;
        engine.setSunCascadeBakeModes(modes);
        try engine.refitSun(caster_box, engine.camera.placement().position);

        self.log_ns += time.interval_ns;
        if (self.log_ns >= std.time.ns_per_s) {
            const bakes = (try engine.referenceRenderer()).shadowBakes();
            const elapsed = @as(f64, @floatFromInt(self.log_ns)) / std.time.ns_per_s;
            const rate = @as(f64, @floatFromInt(bakes - self.log_bakes)) / elapsed;
            std.log.info("Sun cascade bakes per second: {d:.1}", .{rate});
            self.log_ns = 0;
            self.log_bakes = bakes;
        }
    }

    fn onShadow(self: *Driver, engine: *lenore.Engine, _: *lenore.Level, commands: gpu.vk.CommandBuffer, pass: lenore.SunCasterPass) !void {
        const device = engine.context.device;
        device.cmdBindPipeline(commands, .graphics, self.effect.caster);
        device.cmdPushConstants(commands, self.effect.caster_layout, caster_push.stage_flags, caster_push.offset, caster_push.size, @ptrCast(&pass.view_projection));
        device.cmdDraw(commands, vertex_count, 1, 0, 0);
    }

    fn onPrepass(self: *Driver, engine: *lenore.Engine, _: *lenore.Level, commands: gpu.vk.CommandBuffer) !void {
        const direction = self.light[0].direction;
        self.effect.uniforms.slice(engine.frame_index)[0] = .{
            .temporal = engine.temporalFrame(),
            .toward = .{ -direction[0], -direction[1], -direction[2], 0 },
        };
        try self.effect.draw(engine, commands, self.effect.prepass);
    }

    fn onRecord(self: *Driver, engine: *lenore.Engine, _: *lenore.Level, commands: gpu.vk.CommandBuffer) !void {
        self.effect.sun.slice(engine.frame_index)[0] = try engine.sunShadowBlock();
        try self.effect.draw(engine, commands, self.effect.shade);
    }
};

const checking = @import("builtin").mode.runtimeSafety();
var debug_allocator: std.heap.DebugAllocator(.{}) = .init;

pub fn main() !void {
    defer if (checking) {
        _ = debug_allocator.deinit();
    };
    const allocator = if (checking) debug_allocator.allocator() else std.heap.smp_allocator;
    var engine: lenore.Engine = undefined;
    try engine.init(allocator, .{
        .title = "Lenore: Application sun shadows",
        .app_id = "sun_shadow_app",
        .temporal = true,
        .frame_capacity = .{ .instances = 0, .joints = 0 },
        .morph_capacity = .{ .meshes = 0, .weights = 0 },
        .material_capacity = 0,
        // The settings panel draws in it and never opens without one.
        .interface_font = .{ .points = 15 },
        // In quads of four vertices and six indices; the panel's rows overflow the default.
        .ui_capacity = .{ .vertices = 4 * 4096, .indices = 6 * 4096 },
    });
    defer engine.deinit();
    engine.camera.anchor = .{ .eye = .{ 0, 6, 12 } };
    engine.camera.pitch = -0.46;

    var level: lenore.Level = .empty(allocator);
    defer level.deinit(&engine.textures);
    var effect = try Effect.init(&engine);
    defer effect.deinit(&engine);

    var fly: lenore.FlyCamera = .{ .speed = 4 };
    var driver: Driver = .{ .effect = &effect, .panel = .init(&engine, .right) };
    engine.look.sun_shadow.enabled = true;
    std.log.info("F1 toggles near cascade baking, F2 toggles light rotation, and F3 opens settings. Left drag to look. WASD to move, E/Q to rise/descend, Escape to quit.", .{});
    try engine.run(&level, .{ &fly, &driver });
}
