const std = @import("std");
const gpu = @import("lenore-gpu");
const imui = @import("lenore-imui");
const lenore = @import("lenore");
const platform = @import("lenore-platform");

const shader = gpu.spirvWords(@embedFile("screen_shadow_app"));
const elevation = 10.0 * std.math.pi / 180.0;
const toward_light = [3]f32{ -@cos(elevation) * 0.8, @sin(elevation), -@cos(elevation) * 0.6 };
const vertex_count = 6 + 3 * 36;
const vertex_entry = "vertexMain";
const motion_entry = "fragmentMotion";
const shade_entry = "fragmentShade";

const Uniforms = extern struct {
    temporal: gpu.uniforms.TemporalFrame,
    toward: [3]f32,
    strength: f32,
};

comptime {
    std.debug.assert(@sizeOf(Uniforms) == 176);
    std.debug.assert(@offsetOf(Uniforms, "toward") == 160);
    std.debug.assert(@offsetOf(Uniforms, "strength") == 172);
    @setEvalBranchQuota(20_000);
    const motion_outputs = gpu.spirv.fragmentOutputs(shader, motion_entry) catch
        @compileError("Cannot read the application prepass outputs");
    const shade_outputs = gpu.spirv.fragmentOutputs(shader, shade_entry) catch
        @compileError("Cannot read the application shade outputs");
    if (motion_outputs != 0b001 or shade_outputs != 0b101) @compileError("Expected prepass motion at 0 and main colour and reactive outputs at 0 and 2");
}

const UniformRing = gpu.per_frame.PerFrame(Uniforms);
const Sets = gpu.descriptors.Sets(&.{
    .{ .slot = 0, .name = "frame", .kind = .uniform_buffer, .stages = .{ .vertex_bit = true, .fragment_bit = true } },
    .{ .slot = 1, .name = "screen_shadow", .kind = .combined_image_sampler, .stages = .{ .fragment_bit = true } },
});

const Effect = struct {
    uniforms: UniformRing,
    sets: Sets,
    sampler: gpu.vk.Sampler,
    layout: gpu.vk.PipelineLayout,
    prepass: gpu.vk.Pipeline,
    shade: gpu.vk.Pipeline,

    fn init(engine: *lenore.Engine) !Effect {
        const context = &engine.context;
        const device = context.device;
        var uniforms = try UniformRing.init(context, &engine.memory, engine.frames.len, 1, .{ .uniform_buffer_bit = true });
        errdefer uniforms.deinit();
        var sets = try Sets.init(context, engine.allocator, engine.frames.len);
        errdefer sets.deinit(context, engine.allocator);
        const sampler = try device.createSampler(&gpu.screen_shadow.sampler_info, null);
        errdefer device.destroySampler(sampler, null);
        const module = try gpu.pipeline.createModule(context, shader);
        defer device.destroyShaderModule(module, null);
        const layout = try gpu.pipeline.createLayout(context, .{ .descriptor_sets = &.{sets.layout} });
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
        for (0..engine.frames.len) |slot| sets.writeBuffers(context, slot, .{ .frame = uniforms.sourceAt(slot) });

        const effect: Effect = .{ .uniforms = uniforms, .sets = sets, .sampler = sampler, .layout = layout, .prepass = prepass, .shade = shade };
        try effect.bindShadowView(engine);
        return effect;
    }

    fn bindShadowView(self: *const Effect, engine: *const lenore.Engine) !void {
        const target = try engine.screenShadowView();
        const source: gpu.descriptors.ImageSource = .{ .view = target.view, .layout = target.layout, .sampler = self.sampler };
        for (0..engine.frames.len) |slot| self.sets.writeImages(&engine.context, slot, .{ .screen_shadow = source });
    }

    fn deinit(self: *Effect, engine: *lenore.Engine) void {
        const device = engine.context.device;
        device.destroyPipeline(self.shade, null);
        device.destroyPipeline(self.prepass, null);
        device.destroyPipelineLayout(self.layout, null);
        self.sets.deinit(&engine.context, engine.allocator);
        device.destroySampler(self.sampler, null);
        self.uniforms.deinit();
    }

    fn draw(self: *const Effect, engine: *lenore.Engine, commands: gpu.vk.CommandBuffer, pipeline: gpu.vk.Pipeline) void {
        const device = engine.context.device;
        device.cmdBindPipeline(commands, .graphics, pipeline);
        device.cmdBindDescriptorSets(commands, .graphics, self.layout, 0, &.{self.sets.set(engine.frame_index)}, &.{});
        device.cmdDraw(commands, vertex_count, 1, 0, 0);
    }
};

const Driver = struct {
    pub const hooks: lenore.Hooks(Driver) = .{
        .event = onEvent,
        .resize = onResize,
        .ui_regions = onUiRegions,
        .ui_draw = onUiDraw,
        .prepass = onPrepass,
        .record = onRecord,
    };

    effect: *const Effect,
    panel: lenore.debug.Panel,

    fn onEvent(self: *Driver, engine: *lenore.Engine, event: platform.Event, ui_consumed: bool) !void {
        if (ui_consumed) return;
        const key = switch (event.payload) {
            .key => |key| key,
            else => return,
        };
        if (key.action != .press) return;
        const settings = &engine.look.screen_shadows;
        switch (key.physical) {
            .escape => engine.requestExit(),
            .f1 => {
                settings.samples = switch (settings.samples) {
                    60 => 124,
                    124 => 252,
                    else => 60,
                };
                std.log.info("Screen shadow samples {d}", .{settings.samples});
            },
            .f2 => {
                settings.strength = if (settings.strength == 1) 0.5 else 1;
                std.log.info("Screen shadow strength {d}", .{settings.strength});
            },
            .f3 => self.panel.open = !self.panel.open,
            else => {},
        }
    }

    fn rows(panel_rows: *lenore.debug.PanelRows, engine: *lenore.Engine) !void {
        try panel_rows.screenShadows(&engine.look.screen_shadows);
    }

    fn onUiRegions(self: *Driver, engine: *lenore.Engine, _: *lenore.Level, ui: *imui.WidgetContext) !void {
        try self.panel.regions(engine, ui, rows, engine);
    }

    fn onUiDraw(self: *Driver, engine: *lenore.Engine, _: *lenore.Level, ui: *imui.WidgetContext) !void {
        try self.panel.draw(engine, ui, rows, engine);
    }

    fn onResize(self: *Driver, engine: *lenore.Engine, _: platform.Extent2D) !void {
        try self.effect.bindShadowView(engine);
    }

    fn onPrepass(self: *Driver, engine: *lenore.Engine, _: *lenore.Level, commands: gpu.vk.CommandBuffer) !void {
        const settings = engine.look.screen_shadows;
        const toward = settings.toward orelse toward_light;
        const direction: @Vector(3, f32) = toward;
        const length = @sqrt(@reduce(.Add, direction * direction));
        self.effect.uniforms.slice(engine.frame_index)[0] = .{
            .temporal = engine.temporalFrame(),
            .toward = if (length > 0) direction / @as(@Vector(3, f32), @splat(length)) else toward_light,
            .strength = settings.strength,
        };
        self.effect.draw(engine, commands, self.effect.prepass);
    }

    fn onRecord(self: *Driver, engine: *lenore.Engine, _: *lenore.Level, commands: gpu.vk.CommandBuffer) !void {
        self.effect.draw(engine, commands, self.effect.shade);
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
        .title = "Lenore: Application screen shadows",
        .app_id = "screen_shadow_app",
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
    engine.look.screen_shadows = .{ .enabled = true, .toward = toward_light, .ignore_edges = true };

    var level: lenore.Level = .empty(allocator);
    defer level.deinit(&engine.textures);
    var effect = try Effect.init(&engine);
    defer effect.deinit(&engine);

    var fly: lenore.FlyCamera = .{ .speed = 4 };
    var driver: Driver = .{ .effect = &effect, .panel = .init(&engine, .right) };
    std.log.info("F1 cycles samples, F2 toggles strength, and F3 opens settings. Left drag to look. WASD to move, E/Q to rise/descend, Escape to quit.", .{});
    try engine.run(&level, .{ &fly, &driver });
}
