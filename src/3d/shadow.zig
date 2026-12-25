const std = @import("std");
const gpu = @import("lenore-gpu");
const res = @import("lenore-resources");
const scene = @import("lenore-scene");

const log = std.log.scoped(.lenore);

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
    pub fn decide(self: ShadowBakeRequest) gpu.renderer.ShadowBake {
        if (!self.shadows_on) return .reuse;
        if (!self.were_on) return .rebake;
        if (self.map_stale) return .rebake;
        return if (self.casters_move) .rebake else .reuse;
    }
};

// Frame zero's sun map. Only a recorded bake is retained. A pending fit stays
// on the frame's stack until recordShadow has written its map before the main
// pass reads it.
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

// Every shadow map's fit and the state its bake is decided from, in both
// frames. The reference frame's sun cascades and local layers, and frame
// zero's sun and overhead maps; the frame records the bakes, this says which.
pub const Shadows = struct {
    // Initial configuration from `Options`.
    cascade_widths: [scene.max_sun_cascades - 1]f32,
    cascade_count: u32,
    // `SunCascadeSettings.last_width`.
    last_cascade_width: f32 = 0,
    cascade_bake: [scene.max_sun_cascades]scene.SunCascadeBakeMode,
    cascade_bake_intervals: [scene.max_sun_cascades]u32 = @splat(1),
    sun_frame: u64 = 0,
    app_casters_moved: bool = false,

    sun: ?Sun = null,
    // The last caster box and whether the caller supplied a fit since the
    // frame last chose its view. Automatic refits reuse the box.
    sun_box: ?res.Aabb = null,
    sun_refitted: bool = false,
    // Set on level reset, on a bias or normal offset edit, or when a shadow
    // hook aborts recording. Cached cascades bake again one per frame
    // and drop their fades. Every-frame cascades still bake in the next
    // frame with shadows enabled, with no fade and outside the cached budget.
    dirty: bool = true,
    bias_clamp_texels: f32 = (scene.SunShadowSettings{}).bias_clamp_texels,
    normal_offset_texels: f32 = (scene.SunShadowSettings{}).normal_offset_texels,
    // What the previous frame decided, so the off-to-on edge is detectable. A
    // level or a look can change between any two frames.
    were_on: bool = false,
    // Bakes of each sun cascade since init, nearest first, and of every
    // cascade by what made it wait. Diagnostic: a window's difference says
    // which cascade cost its bakes and why.
    cascade_bakes: [gpu.uniforms.max_sun_cascades]u64 = @splat(0),
    bake_reasons: std.EnumArray(scene.SunCascadeBakeReason, u64) = .initFill(0),

    // The local layers `refitLocal` gave out, in layer order, and how many.
    // The light block carries the same prefix and the bake draws through it,
    // so the two cannot be filled from different fits.
    local_matrices: [gpu.uniforms.max_shadow_layers]gpu.Mat4 = undefined,
    local_layer_count: usize = 0,
    // Set when the layers changed since the last local bake, as `dirty` is
    // for the sun's.
    local_dirty: bool = true,

    frame_zero: FrameZeroShadow = .{},
    overhead: FrameZeroOverhead = .{},

    pub fn init(cascade_widths: [scene.max_sun_cascades - 1]f32, cascade_count: u32, cascade_bake: [scene.max_sun_cascades]scene.SunCascadeBakeMode) Shadows {
        return .{ .cascade_widths = cascade_widths, .cascade_count = cascade_count, .cascade_bake = cascade_bake };
    }

    // A level was installed or released: every fit described that level's
    // casters and lights. The counters and the configuration stay.
    pub fn reset(self: *Shadows) void {
        self.sun = null;
        self.sun_box = null;
        self.sun_refitted = false;
        self.app_casters_moved = false;
        self.dirty = true;
        self.local_layer_count = 0;
        self.local_dirty = true;
        self.frame_zero = .{};
        self.overhead = .{};
    }

    // Fits the sun's cascades to the first directional light in `lights`,
    // around `box` and the camera's `view`. A light that changed from the one
    // fitted before starts with no maps to fade from. No directional light,
    // or a fit the scene refuses, leaves no sun.
    pub fn refitSun(
        self: *Shadows,
        renderer: *gpu.Renderer,
        lights: []const gpu.uniforms.Light,
        box: res.Aabb,
        view: scene.SunCascadeView,
    ) void {
        self.sun_box = box;
        // The first directional light, so the index carried to the device and
        // the direction the fits were built from name the same entry rather
        // than two that agree by order.
        for (lights, 0..) |light, index| {
            if (light.kind != .directional) continue;
            var sun: Sun = if (self.sun) |current| current else .{ .index = @intCast(index), .cascades = .{} };
            // Another light's maps are nothing to fade from.
            if (sun.index != index) sun = .{ .index = @intCast(index), .cascades = .{} };
            sun.cascades.refitView(box, towardLight(light), view, .{
                .widths = self.cascade_widths,
                .last_width = self.last_cascade_width,
                .count = self.cascade_count,
                .bake = self.cascade_bake,
                .bake_intervals = self.cascade_bake_intervals,
                .frame = self.sun_frame,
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

    // Consumes the caller's refit for this frame. Check both the fitted and
    // requested modes so a refit can switch into or out of every-frame baking.
    pub fn takeSunRefitBox(self: *Shadows) ?res.Aabb {
        const refitted = self.sun_refitted;
        self.sun_refitted = false;
        if (refitted) return null;
        const box = self.sun_box orelse return null;
        const count = if (self.sun) |*sun| count: {
            for (sun.cascades.active()) |*cascade| {
                if (cascade.bake == .every_frame) return box;
            }
            break :count sun.cascades.count;
        } else if (self.cascade_count == 0) scene.max_sun_cascades else self.cascade_count;
        for (self.cascade_bake[0..@min(count, scene.max_sun_cascades)]) |mode| {
            if (mode == .every_frame) return box;
        }
        return null;
    }

    // Recording was abandoned after planning named layers that may never
    // have been written. Keep the latest fits to bake, and withdraw every
    // published layer while the renderer clears the arrays again.
    pub fn abandonSunBake(self: *Shadows) void {
        self.dirty = true;
        if (self.sun == null) return;
        const sun = &self.sun.?;
        for (sun.cascades.cascades[0..sun.cascades.count]) |*cascade| {
            cascade.target = cascade.target orelse cascade.shown;
            cascade.shown = null;
            cascade.previous = null;
        }
    }

    // Toward the fitted sun, from its entry in `lights`; null with no sun.
    pub fn sunToward(self: *const Shadows, lights: []const gpu.uniforms.Light) ?res.Vec3 {
        const sun = self.sun orelse return null;
        return towardLight(lights[sun.index]);
    }

    // The sun block for this frame: every cascade baked so far, nearest
    // first, each with its newer and older map and their lookup shifts toward
    // the sun. Waiting cascades have no layer to sample; no sun is `.off`.
    pub fn sunBlock(self: *const Shadows, settings: scene.SunShadowSettings, lights: []const gpu.uniforms.Light, frame: u64) gpu.uniforms.SunShadow {
        const sun = if (self.sun) |*sun| sun else return .off;
        const toward = towardLight(lights[sun.index]);
        var block = gpu.uniforms.SunShadow.off;
        block.strength = settings.clampedStrength();
        block.source_tangent = settings.sourceTangent();
        block.least_filter_texels = settings.clampedLeastFilterTexels();
        block.least_filter_taps = settings.clampedLeastFilterTaps();
        block.temporal_spin = @intFromBool(settings.temporal_spin);
        block.revector_texels = settings.clampedRevectorTexels();
        block.frame = @truncate(frame);
        block.light = sun.index;
        for (sun.cascades.active()) |*cascade| {
            const shown = cascade.shown orelse continue;
            const index = block.count;
            const previous = cascade.previous orelse shown;
            const newer: [2]f32 = if (cascade.bake == .every_frame and cascade.bake_interval == 1) .{ 0, 0 } else shown.parallax(toward);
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
            block.count += 1;
        }
        return block;
    }

    // The sun bakes the frame records. The frame chooses the cached candidate
    // before ordering its caster runs; this decides whether it needs a bake
    // and serves at most that one. Due every-frame cascades bake with all
    // casters, outside the cached budget. The caller
    // passes the frame's settings rather than a stored look, so the decision
    // and the block the shader tests come from the same reading. Counts each
    // bake it serves in either mode.
    pub fn sunBakes(
        self: *Shadows,
        settings: scene.SunShadowSettings,
        casters_move: bool,
        candidate: ?u32,
        bakes: *[scene.max_sun_cascades]gpu.renderer.SunBake,
    ) []const gpu.renderer.SunBake {
        const bias = settings.clampedBiasTexels();
        if (self.bias_clamp_texels != bias or
            @as(u32, @bitCast(self.normal_offset_texels)) != @as(u32, @bitCast(settings.normal_offset_texels)))
        {
            self.dirty = true;
            self.bias_clamp_texels = bias;
            self.normal_offset_texels = settings.normal_offset_texels;
        }
        const request: ShadowBakeRequest = .{
            .shadows_on = settings.enabled and self.sun != null,
            .were_on = self.were_on,
            .map_stale = self.dirty,
            .casters_move = casters_move or self.app_casters_moved,
        };
        self.app_casters_moved = false;
        self.were_on = request.shadows_on;
        if (!request.shadows_on) return bakes[0..0];
        const sun = &self.sun.?;
        if (request.decide() == .rebake) sun.cascades.invalidate();
        self.dirty = false;

        var count: usize = 0;
        for (0..sun.cascades.count) |i| {
            const index: u32 = @intCast(i);
            const cascade = &sun.cascades.cascades[index];
            const every_frame = cascade.bake == .every_frame;
            if (!every_frame and candidate != index) continue;
            const fit = cascade.target orelse (if (every_frame and cascade.bake_interval == 1) cascade.shown else null) orelse continue;
            bakes[count] = .{
                .image = switch (cascade.image) {
                    .fine => .fine,
                    .coarse => .coarse,
                },
                .layer = cascade.bakeLayer(),
                .pass = .{
                    .cascade = @intCast(index),
                    .view_projection = gpu.mat4(fit.view_proj),
                    .bias_clamp = settings.biasClampDepth(&fit),
                },
                .all_casters = every_frame,
            };
            const reason = cascade.reason;
            if (every_frame) sun.cascades.baked(index) else _ = sun.cascades.serve(index);
            self.cascade_bakes[index] += 1;
            self.bake_reasons.getPtr(reason).* += 1;
            count += 1;
        }
        return bakes[0..count];
    }

    // Gives local shadow layers to the lights at `casting`, which index
    // `lights`, in priority order, and takes them from every other light.
    //
    // The layer each light reads is written into its own entry of `lights`,
    // so the block the shader reads and the fits the bake draws through come
    // from one call. A light whose shadow did not change keeps its layer and
    // costs no bake.
    //
    // A light that cannot cast (a kind with no local map, or one the fit
    // refuses) is logged and passed over, and so is one past the layers the
    // renderer was built with: one lamp less of a shadow is still a frame.
    pub fn refitLocal(self: *Shadows, renderer: *gpu.Renderer, lights: []gpu.uniforms.Light, casting: []const usize) void {
        for (lights) |*light| {
            light.shadow_layer = gpu.uniforms.no_shadow_layer;
            light.shadow_texel_slope = 0;
        }
        const map_size = renderer.localShadowMapSize();
        const capacity = renderer.localShadowLayers();
        var matrices: [gpu.uniforms.max_shadow_layers]gpu.Mat4 = undefined;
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
            self.local_dirty = true;
        }
        @memcpy(self.local_matrices[0..used], matrices[0..used]);
        self.local_layer_count = used;
    }

    pub fn localMatrices(self: *const Shadows) []const gpu.Mat4 {
        return self.local_matrices[0..self.local_layer_count];
    }

    // Whether the local layers are recorded again this frame. Simpler than the
    // sun's: the renderer bakes on its own account when the layers to be read
    // were never written, which covers the first frame and the switch back on.
    pub fn localBake(self: *Shadows, casters_move: bool) gpu.renderer.ShadowBake {
        if (self.local_dirty or casters_move) {
            self.local_dirty = false;
            return .rebake;
        }
        return .reuse;
    }
};

// Toward the sun from a directional light's entry: its direction is the way
// the light travels.
fn towardLight(light: gpu.uniforms.Light) res.Vec3 {
    return .{ -light.direction[0], -light.direction[1], -light.direction[2] };
}

// A block light as the fit takes it: position, axis, range and cone, which is
// all a fit reads. Null for a kind with no local map.
fn sceneLightOf(light: gpu.uniforms.Light) ?scene.Light {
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
