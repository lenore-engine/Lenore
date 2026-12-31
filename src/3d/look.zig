const std = @import("std");
const gpu = @import("lenore-gpu");
const res = @import("lenore-resources");
const scene = @import("lenore-scene");
const zm = @import("zmath");

const upscaling = @import("upscaler.zig");
const rows = @import("rows.zig");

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
    application: [gpu.frame3d.application_rows][4]f32 = @splat(@splat(0)),
    // Rows for a game's own composition (`compose.slang`), which the engine
    // hands the output as they are and never reads.
    compose: [gpu.frame3d.compose_rows][4]f32 = @splat(@splat(0)),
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

    comptime {
        if (rows.capacity != gpu.frame3d.application_rows)
            @compileError("rows.zig's capacity is not the light block's application rows");
    }

    pub fn pack(self: FrameZeroLook, shadow_matrix: gpu.Mat4, shadow_fit: ?scene.SunShadowFit, shadow_ready: bool) gpu.frame3d.Light {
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

// What every frame is drawn with.
//
// The frame copies it below the last hook that can write it and reads nothing
// but the copy afterwards. That is what gives the struct one deadline instead
// of one per field: the lights and the shadow settings are wanted where the
// rings are filled, the background, the bloom and the post operator where the
// frame is planned, and the shadow decision later still.
pub const Look = struct {
    frame_zero: FrameZeroLook = .{},
    // The block the shader reads. Whose lights these are is the application's
    // decision: an asset's own, or one diagnostic sun over every model.
    lights: []const gpu.uniforms.Light = &.{},
    // How far the shown indirect light has gone from the older key toward the
    // newer, in [0, 1].
    indirect_blend: f32 = 0,
    // The share of the preparation in progress that should be recorded by the
    // end of this frame, in [0, 1]. The application paces it by its own clock.
    indirect_progress: f32 = 0,
    sun_shadow: scene.SunShadowSettings = .{},
    // How the local lights' shadows are read. Off at the default strength of
    // zero; which lights cast, and through what, is `refitLocalShadows`.
    local_shadow: gpu.uniforms.LocalShadow = .{},
    // Light from everywhere, added to the environment's; none by default.
    ambient: gpu.uniforms.Ambient = .{},
    // The glow the background draws around each directional light; none by
    // default.
    halo: gpu.uniforms.Halo = .{},
    // The low cloud layer the background draws over the sky and the surfaces
    // take shadow from, in the textures `setClouds` installed; none by
    // default (a zero period). The engine writes its `frame`.
    clouds: gpu.uniforms.Clouds = .{},
    high_clouds: gpu.uniforms.HighClouds = .{},
    stars: gpu.uniforms.Stars = .{},
    moon: gpu.uniforms.Moon = .{},
    // One term of the main pass alone, for looking at it; the shaded frame
    // by default.
    debug_view: gpu.uniforms.DebugView = .shaded,
    // Temporary: `gpu.uniforms.Debug.probe_test`.
    probe_test: u32 = 0,
    // How much of that ambient reaches each pixel, estimated from the depth.
    // Off by default.
    ambient_occlusion: scene.AmbientOcclusionSettings = .{},
    screen_shadows: scene.ScreenShadowSettings = .{},
    box_occlusion: gpu.uniforms.BoxOcclusion = .{},
    background: gpu.sky.Background = .clear,
    // Null runs no chain and composites none. Not a look with everything at
    // zero: that would still cost the chain.
    bloom: ?gpu.bloom.Settings = null,
    post: gpu.post.Settings = .{},
    // How many frames the sub-pixel jitter cycles through (`scene.jitter`), or
    // zero for none. Off by default: without a temporal pass that gathers the
    // frames together, a jittered picture only shimmers.
    jitter_phases: u32 = 0,
    // Read by the engine's own resolve only.
    temporal_gather: gpu.temporal.Gather = .soft,
    // Read only when `Options.upscaler` is `.fsr`.
    fsr: upscaling.FsrLook = .{},

    // The ambient the main pass adds. An installed sky's cube holds the
    // reflected share, so it is zeroed there.
    pub fn frameAmbient(self: *const Look, sky_installed: bool) gpu.uniforms.Ambient {
        var ambient = self.ambient;
        if (sky_installed) ambient.reflected = 0;
        return ambient;
    }

    // The cloud block with this frame's index stamped in.
    pub fn frameClouds(self: *const Look, index: u64) gpu.uniforms.Clouds {
        var stamped = self.clouds;
        stamped.frame = @truncate(index);
        return stamped;
    }

    // The cloud pass's values for this frame, or null with no layer.
    // `previous_offset` is the offset the history was drawn at, and `reset`
    // discards that history.
    pub fn cloudFrame(self: *const Look, index: u64, previous_offset: [2]f32, reset: bool) ?gpu.clouds.Frame {
        if (self.clouds.period <= 0) return null;
        return .{
            .frame = index,
            .shift = .{
                self.clouds.offset[0] - previous_offset[0],
                self.clouds.offset[1] - previous_offset[1],
            },
            .reset = reset,
        };
    }

    // Screen-space light visibility from the prepass camera, or null when no
    // usable light direction or settings are present. `view_projection` is the
    // prepass's device matrix, jitter included, and `depth_size` the depth
    // target it wrote.
    pub fn screenShadowFrame(self: *const Look, toward_sun: ?res.Vec3, view_projection: zm.Mat, depth_size: [2]i32) ?gpu.screen_shadow.Frame {
        const settings = self.screen_shadows;
        if (!settings.enabled or !settings.valid()) return null;
        const toward = if (settings.toward) |direction| override: {
            if (!std.math.isFinite(direction[0]) or !std.math.isFinite(direction[1]) or
                !std.math.isFinite(direction[2])) return null;
            const largest = @max(@abs(direction[0]), @abs(direction[1]), @abs(direction[2]));
            if (largest == 0) return null;
            const scaled = [3]f32{ direction[0] / largest, direction[1] / largest, direction[2] / largest };
            const length = @sqrt(scaled[0] * scaled[0] + scaled[1] * scaled[1] + scaled[2] * scaled[2]);
            break :override [3]f32{ scaled[0] / length, scaled[1] / length, scaled[2] / length };
        } else toward_sun orelse return null;
        const projected = zm.mul(zm.f32x4(toward[0], toward[1], toward[2], 0), view_projection);
        // Bend takes clip Y up, so undo only the Vulkan Y flip, after the
        // projection.
        const light = [4]f32{ projected[0], -projected[1], projected[2], projected[3] };
        const list = scene.screen_shadow.buildDispatchList(light, depth_size, .{ 0, 0 }, depth_size);
        var frame: gpu.screen_shadow.Frame = .{
            .samples = .{ .march = settings.samples, .hard = settings.hard_samples, .fade = settings.fade_samples },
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
    // its settings cannot describe one. `projection` is the frame's own, so
    // the reconstruction inverts the matrix the depth was written through.
    pub fn occlusionFrame(self: *const Look, projection: zm.Mat, render_height: u32, jitter: [2]f32) ?gpu.ao.Frame {
        const settings = self.ambient_occlusion;
        const intensity = settings.clampedIntensity();
        if (intensity == 0) return null;
        const radius = settings.usableRadius() orelse return null;
        const reconstruction = scene.AmbientOcclusionReconstruction.compute(projection) catch return null;
        return .{
            .half_width = reconstruction.half_width,
            .half_height = reconstruction.half_height,
            .depth_scale = reconstruction.depth_scale,
            .depth_offset = reconstruction.depth_offset,
            .pixels_per_unit = reconstruction.pixelsPerUnit(render_height),
            .radius = radius,
            .intensity = intensity,
            .jitter = jitter,
        };
    }
};

// A direction in the four lanes a uniform block's vector field has. The last one
// is the alignment's padding and is read by nothing.
pub fn lane(direction: res.Vec3) [4]f32 {
    return .{ direction[0], direction[1], direction[2], 0 };
}
