const std = @import("std");
const gpu = @import("lenore-gpu");
const lenore = @import("lenore");
const platform = @import("lenore-platform");

const grid_cells = 128;
const vertices_per_cell = 6;
const vertex_entry = "vertexMain";
const motion_entry = "fragmentMotion";
const shade_entry = "fragmentShade";
const shader_words = gpu.spirvWords(@embedFile("procedural_surface"));

const FrameUniforms = extern struct {
    temporal: gpu.uniforms.TemporalFrame,
    current_time: f32,
    previous_time: f32,
    padding: [2]u32 = @splat(0),
};

comptime {
    std.debug.assert(@offsetOf(FrameUniforms, "current_time") == 160);
    std.debug.assert(@offsetOf(FrameUniforms, "previous_time") == 164);
    std.debug.assert(@sizeOf(FrameUniforms) == 176);

    @setEvalBranchQuota(20_000);
    const motion_outputs = gpu.spirv.fragmentOutputs(shader_words, motion_entry) catch
        @compileError("Cannot read the procedural motion fragment outputs");
    const shade_outputs = gpu.spirv.fragmentOutputs(shader_words, shade_entry) catch
        @compileError("Cannot read the procedural shade fragment outputs");
    if (motion_outputs != 0b110) @compileError("The procedural prepass must write motion at 1 and reactive coverage at 2");
    if (shade_outputs != 0b001) @compileError("The procedural shade pass must write colour at 0");
}

const UniformRing = gpu.per_frame.PerFrame(FrameUniforms);
const UniformSets = gpu.descriptors.Sets(&.{.{
    .slot = 0,
    .name = "frame",
    .kind = .uniform_buffer,
    .stages = .{ .vertex_bit = true, .fragment_bit = true },
}});

const Spec = gpu.effect.Spec;
const Shaders = gpu.effect.ShaderEffect(.{
    .modules = .{"surface"},
    .layouts = .{"surface"},
    .pipelines = .{
        .motion = Spec{ .stage = .{ .graphics = .{
            .vertex = vertex_entry,
            .fragment = motion_entry,
            .mode = .solid,
            .culling = .{ .fixed = .{} },
            .writes_extra = true,
        } } },
        .shade = Spec{ .stage = .{ .graphics = .{
            .vertex = vertex_entry,
            .fragment = shade_entry,
            .mode = .pretested,
            .culling = .{ .fixed = .{} },
        } } },
    },
});

const Effect = struct {
    const InitError = gpu.per_frame.InitError || gpu.per_frame.LayoutError ||
        gpu.descriptors.InitError || gpu.pipeline.CreateError;

    uniforms: UniformRing,
    sets: UniformSets,
    shaders: Shaders,

    fn init(engine: *lenore.Engine, allocator: std.mem.Allocator) InitError!Effect {
        const context = &engine.context;
        const frame_count = engine.frames.len;
        var uniforms = try UniformRing.init(context, &engine.memory, frame_count, 1, .{ .uniform_buffer_bit = true });
        errdefer uniforms.deinit();
        var sets = try UniformSets.init(context, allocator, frame_count);
        errdefer sets.deinit(context, allocator);
        for (0..frame_count) |slot| {
            sets.writeBuffers(context, slot, .{ .frame = uniforms.sourceAt(slot) });
        }

        return .{
            .uniforms = uniforms,
            .sets = sets,
            .shaders = try Shaders.init(context, .{
                .modules = .{ .surface = shader_words },
                .layouts = .{ .surface = gpu.pipeline.LayoutConfig{ .descriptor_sets = &.{sets.layout} } },
                .formats = engine.mainPassFormats(),
            }),
        };
    }

    fn deinit(self: *Effect, context: *const gpu.Context, allocator: std.mem.Allocator) void {
        self.shaders.deinit(context);
        self.sets.deinit(context, allocator);
        self.uniforms.deinit();
    }
};

const Driver = struct {
    pub const hooks: lenore.Hooks(Driver) = .{
        .event = onEvent,
        .update = onUpdate,
        .record = onRecord,
    };

    effect: *const Effect,
    current_time: f32 = 0,
    previous_time: f32 = 0,
    freeze_previous: bool = false,

    fn onEvent(self: *Driver, engine: *lenore.Engine, event: platform.Event, ui_consumed: bool) error{}!void {
        if (ui_consumed) return;
        const key = switch (event.payload) {
            .key => |key| key,
            else => return,
        };
        if (key.action != .press) return;
        switch (key.physical) {
            .escape => engine.requestExit(),
            .f1 => {
                self.freeze_previous = !self.freeze_previous;
                std.log.info("Wave motion vectors {s}", .{if (self.freeze_previous) "off" else "on"});
            },
            else => {},
        }
    }

    fn onUpdate(self: *Driver, _: *lenore.Engine, _: *lenore.Level, time: lenore.FrameTime) error{}!void {
        self.previous_time = self.current_time;
        self.current_time = time.shaderSeconds();
    }

    fn onRecord(self: *Driver, engine: *lenore.Engine, _: *lenore.Level, commands: gpu.vk.CommandBuffer) error{}!void {
        const slot = engine.frame_index;
        // The engine waited for this slot's fence before invoking the record hook.
        self.effect.uniforms.slice(slot)[0] = .{
            .temporal = engine.temporalFrame(),
            .current_time = self.current_time,
            .previous_time = if (self.freeze_previous) self.current_time else self.previous_time,
        };

        const device = engine.context.device;
        const shaders = &self.effect.shaders;
        device.cmdBindDescriptorSets(commands, .graphics, shaders.layoutFor(.motion), 0, &.{self.effect.sets.set(slot)}, &.{});
        inline for (.{ .motion, .shade }) |pass| {
            device.cmdBindPipeline(commands, .graphics, shaders.get(pass));
            device.cmdDraw(commands, vertices_per_cell * grid_cells, grid_cells, 0, 0);
        }
    }
};

const checking = @import("builtin").mode.runtimeSafety();
var debug_allocator: std.heap.DebugAllocator(.{}) = .init;

pub fn main() anyerror!void {
    defer if (checking) {
        _ = debug_allocator.deinit();
    };
    const allocator = if (checking) debug_allocator.allocator() else std.heap.smp_allocator;
    var engine: lenore.Engine = undefined;
    try engine.init(allocator, .{
        .title = "Lenore: Procedural surface",
        .app_id = "procedural_surface",
        .temporal = true,
        .frame_capacity = .{ .instances = 0, .joints = 0 },
        .morph_capacity = .{ .meshes = 0, .weights = 0 },
        .material_capacity = 0,
    });
    defer engine.deinit();
    engine.camera.anchor = .{ .eye = .{ 0, 6, 12 } };
    engine.camera.pitch = -0.46;

    var level: lenore.Level = .empty(allocator);
    defer level.deinit(&engine.textures);

    var effect = try Effect.init(&engine, allocator);
    defer effect.deinit(&engine.context, allocator);

    var fly: lenore.FlyCamera = .{ .speed = 4 };
    var driver: Driver = .{ .effect = &effect };
    std.log.info("F1 toggles wave motion vectors. Left drag to look. WASD to move, E/Q to rise/descend, Escape to quit.", .{});
    try engine.run(&level, .{ &fly, &driver });
}
