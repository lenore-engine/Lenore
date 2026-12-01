const std = @import("std");
const gpu = @import("lenore-gpu");
const gltf = @import("lenore-gltf");
const platform = @import("lenore-platform");
const res = @import("lenore-resources");
const scene = @import("lenore-scene");
const zm = @import("zmath");

const shaders = @import("../shaders.zig");

const log = std.log.scoped(.lenore);

// A model whose triangles the indirect light is traced against, placed in the
// world by `matrix` (the same row-vector matrix a prop copy is placed by).
pub const Source = struct {
    model: *const gltf.importer.Model,
    matrix: zm.Mat,
};

pub const Settings = struct {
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
    // measured on a Radeon 780M with 6438 probes, a frame's slices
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

    fn valid(self: Settings) bool {
        return self.iterations != 0 and self.warm_iterations != 0 and self.max_probes_per_frame != 0 and
            std.math.isFinite(self.hysteresis) and self.hysteresis >= 0 and self.hysteresis < 1 and
            std.math.isFinite(self.max_distance) and self.max_distance > 0 and
            !std.math.isNan(self.max_ray_radiance) and self.max_ray_radiance >= 0;
    }

    // The settings' ray limits applied to a key's lighting.
    fn key(self: Settings, lighting: gpu.probes.Lighting) gpu.probes.Lighting {
        var keyed = lighting;
        keyed.max_distance = self.max_distance;
        keyed.max_ray_radiance = self.max_ray_radiance;
        return keyed;
    }
};

// What the field is built and settled with. Every member outlives the field.
pub const Device = struct {
    allocator: std.mem.Allocator,
    context: *gpu.Context,
    memory: *gpu.MemoryAllocator,
    // Settles and inspections are one-shot submissions that wait.
    pool: gpu.vk.CommandPool,
    clock: platform.Clock,
};

// The indirect-light probe field, once `build` made one, and the grid the
// light block carries to the main pass while it exists.
pub const Indirect = struct {
    field: ?gpu.probes.ProbeField = null,
    grid: gpu.uniforms.ProbeGrid = .none,
    // Meaningful while `field` is not null.
    settings: Settings = undefined,
    // The slot that recorded the final slice; only its completed fence makes
    // promotion and reuse of the preparation light buffer safe.
    completion: ?usize = null,
    // How long the last `build` took on the host, waiting for the device
    // included: the acceleration structures and every settle update.
    build_ns: u64 = 0,
    // One sentinel after the last source also bounds primitive lookups.
    source_offsets: []usize = &.{},
    // The last key's lighting, its lights copied here because the caller's
    // slice is not kept. Inspection replays it.
    lights: [gpu.uniforms.max_lights]gpu.uniforms.Light = undefined,
    light_count: usize = 0,
    lighting: gpu.probes.Lighting = .{ .lights = &.{} },

    pub fn deinit(self: *Indirect, allocator: std.mem.Allocator) void {
        if (self.field) |*field| field.deinit();
        allocator.free(self.source_offsets);
        self.* = .{};
    }

    // Builds the field from `sources` and settles its first key, waiting for
    // both. Each source's triangles are placed by the mesh's placement
    // composed with the source's matrix, and lit by its material's base colour
    // factor: textures are not sampled by the update. Replaces a field that
    // exists, after draining the device for it.
    pub fn build(
        self: *Indirect,
        device: Device,
        renderer: *gpu.Renderer,
        sources: []const Source,
        settings: Settings,
        lighting: gpu.probes.Lighting,
    ) !void {
        if (!settings.valid()) return error.InvalidIndirectSettings;
        const started = device.clock.now();
        const grid_fit = try scene.probe_grid.ProbeGrid.fit(settings.bounds, settings.spacing);
        const grid: gpu.uniforms.ProbeGrid = .{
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
        const triangles = try device.allocator.alloc(gpu.probes.Triangle, triangle_count);
        defer device.allocator.free(triangles);
        const offsets = try device.allocator.alloc(usize, sources.len + 1);
        errdefer device.allocator.free(offsets);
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

        var field = try gpu.probes.ProbeField.init(
            device.context,
            device.memory,
            device.allocator,
            device.pool,
            grid,
            triangles[0..written],
            shaders.probes,
        );
        errdefer field.deinit();
        const keyed = settings.key(lighting);
        try field.settle(device.pool, keyed, settings.iterations, settings.hysteresis, .cold);
        field.shown_alone = true;

        // The previous field may still be read by a frame in flight.
        try device.context.waitIdle();
        self.drop(device.allocator, renderer);
        self.field = field;
        self.source_offsets = offsets;
        self.remember(keyed);
        renderer.setProbeField(&self.field.?);
        self.grid = grid;
        self.settings = settings;
        self.build_ns = device.clock.now() - started;
        log.info("indirect: {d} probes over {d} triangles, {d} updates, {d:.2} s", .{
            grid.probeCount(),
            written,
            settings.iterations,
            @as(f64, @floatFromInt(self.build_ns)) / std.time.ns_per_s,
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
    pub fn settle(self: *Indirect, device: Device, lighting: gpu.probes.Lighting, mode: gpu.probes.SettleMode) !void {
        const field = if (self.field) |*field| field else return error.NoIndirectField;
        try device.context.waitIdle();
        const keyed = self.settings.key(lighting);
        const updates = if (mode == .cold) self.settings.iterations else self.settings.warm_iterations;
        const started = device.clock.now();
        try field.settle(device.pool, keyed, updates, self.settings.hysteresis, mode);
        self.completion = null;
        self.remember(keyed);
        log.info("indirect settled ({t}): {d} updates, {d:.2} s", .{
            mode,
            updates,
            @as(f64, @floatFromInt(device.clock.now() - started)) / std.time.ns_per_s,
        });
    }

    // Begins a warm key under `lighting`, recorded over the frames that follow
    // as `look.indirect_progress` says is due. Refused while one is in progress
    // or not yet promoted.
    pub fn prepare(self: *Indirect, lighting: gpu.probes.Lighting) !void {
        const field = if (self.field) |*field| field else return error.NoIndirectField;
        const keyed = self.settings.key(lighting);
        try field.prepare(keyed, self.settings.warm_iterations, self.settings.hysteresis);
        self.remember(keyed);
    }

    // No frame in flight may still read the preparation's lights. The caller
    // must drain those readers before abandoning and preparing another key.
    pub fn abandon(self: *Indirect) void {
        if (self.field) |*field| field.abandon();
        self.completion = null;
    }

    // The prepared key is finished on the device and may be promoted.
    pub fn prepared(self: *const Indirect) bool {
        return if (self.field) |*field| field.prepared() else false;
    }

    // The prepared key becomes the newer, the newer the older. The
    // application starts `indirect_blend` again from where the new pair is.
    pub fn promote(self: *Indirect) !void {
        const field = if (self.field) |*field| field else return error.NoIndirectField;
        try field.promote();
    }

    pub fn inspectRays(self: *Indirect, pool: gpu.vk.CommandPool, probe: u32, out: []gpu.probes.ProbeRay) !usize {
        const field = if (self.field) |*field| field else return error.NoIndirectField;
        var lighting = self.lighting;
        lighting.lights = self.lights[0..self.light_count];
        return field.inspectRays(pool, probe, lighting, out);
    }

    pub fn inspectCoefficients(self: *Indirect, pool: gpu.vk.CommandPool, probe: u32) !gpu.probes.ProbeCoefficients {
        const field = if (self.field) |*field| field else return error.NoIndirectField;
        return field.inspectCoefficients(pool, probe);
    }

    // The source whose triangles hold `primitive`, a ray hit's index into the
    // field's triangles. Null with no field.
    pub fn sourceOf(self: *const Indirect, primitive: u32) ?usize {
        const offsets = self.source_offsets;
        if (offsets.len < 2 or primitive >= offsets[offsets.len - 1]) return null;
        for (offsets[1..], 0..) |end, i| {
            if (primitive < end) return i;
        }
        return null;
    }

    // No field: the main pass lights from the ambient again. Only when no
    // frame can be reading it.
    pub fn drop(self: *Indirect, allocator: std.mem.Allocator, renderer: ?*gpu.Renderer) void {
        if (self.field) |*field| {
            if (renderer) |r| r.setProbeField(null);
            field.deinit();
            self.field = null;
        }
        allocator.free(self.source_offsets);
        self.source_offsets = &.{};
        self.grid = .none;
        self.completion = null;
    }

    fn remember(self: *Indirect, lighting: gpu.probes.Lighting) void {
        @memcpy(self.lights[0..lighting.lights.len], lighting.lights);
        self.light_count = lighting.lights.len;
        self.lighting = lighting;
        self.lighting.lights = &.{};
    }
};
