const std = @import("std");
const gpu = @import("lenore-gpu");
const scene = @import("lenore-scene");

const Banked = @import("banked.zig").Banked;

const log = std.log.scoped(.lenore);

// What `Engine.setClouds` takes: the four textures' bytes and their sides.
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

// What a sky texture is uploaded with. Every member outlives the sky.
pub const Device = struct {
    allocator: std.mem.Allocator,
    context: *gpu.Context,
    memory: *gpu.MemoryAllocator,
    staging: *gpu.StagingPool,
    // Uploads are one-shot submissions that wait.
    pool: gpu.vk.CommandPool,
    textures: *gpu.TextureCache,

    fn transfer(self: Device) !gpu.Transfer {
        return .begin(self.context, self.pool, self.staging);
    }
};

// The frame a moon map is drawn by: the reference renderer's background or
// frame zero's sky.
pub const MoonTarget = union(enum) {
    reference: *gpu.Renderer,
    frame_zero: *const gpu.frame3d.Sky,
};

// The sky's installed textures, in both frames. Every upload is a load-time
// call that drains the device first: the descriptors it replaces may be read
// by a frame in flight.
pub const Sky = struct {
    // The transmittance and multiple-scattering tables of the physical sky.
    tables: Banked(2) = .init(.{
        .{ "lenore.sky.transmittance.0", "lenore.sky.multiple.0" },
        .{ "lenore.sky.transmittance.1", "lenore.sky.multiple.1" },
    }),
    // The split-sum table, built the first time a sky is installed and kept.
    brdf: ?gpu.texture_cache.Bound = null,
    clouds: Banked(4) = .init(.{
        .{ "lenore.clouds.map.0", "lenore.clouds.shape.0", "lenore.clouds.detail.0", "lenore.clouds.flow.0" },
        .{ "lenore.clouds.map.1", "lenore.clouds.shape.1", "lenore.clouds.detail.1", "lenore.clouds.flow.1" },
    }),
    high_clouds: Banked(2) = .init(.{
        .{ "lenore.clouds.high.0", "lenore.clouds.high.fibres.0" },
        .{ "lenore.clouds.high.1", "lenore.clouds.high.fibres.1" },
    }),
    // The reference background's star map, or frame zero's baked star cube.
    stars: Banked(1) = .init(.{ .{"lenore.stars.0"}, .{"lenore.stars.1"} }),
    // The reference background's catalogue, beside its map.
    star_field: ?gpu.star_field.Field = null,
    moon: Banked(1) = .init(.{ .{"lenore.moon.0"}, .{"lenore.moon.1"} }),
    moon_glow: Banked(1) = .init(.{ .{"lenore.moon_glow.0"}, .{"lenore.moon_glow.1"} }),

    const brdf_key = "lenore.sky.split_sum";

    // After the frames that read these have been destroyed.
    pub fn deinit(self: *Sky, textures: *gpu.TextureCache) void {
        if (self.star_field) |*field| field.deinit();
        self.tables.release(textures);
        if (self.brdf != null) textures.release(brdf_key);
        self.clouds.release(textures);
        self.high_clouds.release(textures);
        self.stars.release(textures);
        self.moon.release(textures);
        self.moon_glow.release(textures);
        self.* = .{};
    }

    // Installs the physical sky in the reference renderer. The host's
    // transport tables are uploaded as they are (one source for the light the
    // application computes and the sky the device draws), the split-sum table
    // is built the first time, and the scene's environment becomes a black
    // diffuse cube, the cube the atmosphere is drawn into, and that table.
    //
    // RGBA32F for the tables, which keeps the host's f32 values whole; the
    // alpha is unused. The cube is RGBA16F and the split-sum table RG16F.
    //
    // `viewer_km` is the altitude the sky is seen from, above the atmosphere
    // too, where the cube shows it from outside.
    pub fn setAtmosphere(self: *Sky, device: Device, renderer: *gpu.Renderer, atmosphere: scene.Atmosphere, tables: *const scene.Tables, viewer_km: f32) !void {
        if (renderer.atmosphere_shader == null) return error.AtmosphereDisabled;
        try atmosphere.validate();
        if (!std.math.isFinite(viewer_km) or viewer_km < 0) return error.InvalidAltitude;
        try device.context.waitIdle();
        const bank = self.tables.next();
        const keys = self.tables.keys[bank];

        // Staging for the larger table; the smaller is written into its front.
        const pixels = try device.allocator.alloc([4]f32, 256 * 64);
        defer device.allocator.free(pixels);
        var transfer = try device.transfer();
        defer transfer.deinit();

        try rgba(pixels, &tables.transmittance_lut);
        const transmittance = try device.textures.acquireRaw(keys[0], .{
            .width = 256,
            .height = 64,
            .bytes = std.mem.sliceAsBytes(pixels),
        }, .r32g32b32a32_sfloat, gpu.environment.sampler_config, &transfer);
        errdefer if (!transfer.abandoned()) device.textures.release(keys[0]);

        try rgba(pixels[0 .. 32 * 32], &tables.multiple_scattering_lut);
        const multiple = try device.textures.acquireRaw(keys[1], .{
            .width = 32,
            .height = 32,
            .bytes = std.mem.sliceAsBytes(pixels[0 .. 32 * 32]),
        }, .r32g32b32a32_sfloat, gpu.environment.sampler_config, &transfer);
        errdefer if (!transfer.abandoned()) device.textures.release(keys[1]);

        var brdf = self.brdf;
        if (brdf == null) {
            const table = try device.allocator.create(scene.split_sum.Table);
            defer device.allocator.destroy(table);
            scene.split_sum.build(table);
            brdf = try device.textures.acquireRaw(brdf_key, .{
                .width = scene.split_sum.size,
                .height = scene.split_sum.size,
                .bytes = std.mem.asBytes(table),
            }, .r16g16_sfloat, gpu.environment.sampler_config, &transfer);
        }
        errdefer if (self.brdf == null and !transfer.abandoned()) device.textures.release(brdf_key);
        try transfer.finish();

        var environment = try gpu.environment.Environment.neutral(device.textures);
        environment.lut = brdf.?;
        try renderer.setAtmosphere(atmosphereParameters(atmosphere, viewer_km), transmittance, multiple, environment);

        self.tables.commit(device.textures, bank);
        self.brdf = brdf;
    }

    // The low cloud layer's textures: the weather map `map_side` texels
    // square, the shape, detail and flow volumes their sides cubed, all RGBA8
    // with x fastest (`lenore-scene`'s `clouds` bakes them).
    pub fn setClouds(self: *Sky, device: Device, renderer: *gpu.Renderer, textures: CloudTextures) !void {
        const sides = [4]u32{ textures.map_side, textures.shape_side, textures.detail_side, textures.flow_side };
        const depths = [4]u32{ 1, textures.shape_side, textures.detail_side, textures.flow_side };
        const bytes = [4][]const [4]u8{ textures.map, textures.shape, textures.detail, textures.flow };
        for (sides, depths, bytes) |side, depth, texels| {
            if (side == 0 or texels.len != @as(usize, side) * side * depth) return error.InvalidCloudTextures;
        }
        try device.context.waitIdle();
        const bank = self.clouds.next();
        var transfer = try device.transfer();
        defer transfer.deinit();
        var bound: [4]gpu.texture_cache.Bound = undefined;
        var acquired: usize = 0;
        errdefer if (!transfer.abandoned()) for (self.clouds.keys[bank][0..acquired]) |key| device.textures.release(key);
        for (&bound, self.clouds.keys[bank], sides, depths, bytes) |*b, key, side, depth, texels| {
            b.* = try device.textures.acquireRaw(key, .{
                .width = side,
                .height = side,
                .depth = depth,
                .bytes = std.mem.sliceAsBytes(texels),
            }, .r8g8b8a8_unorm, gpu.cloud_map.sampler_config, &transfer);
            acquired += 1;
        }
        try transfer.finish();

        renderer.setClouds(.{ .map = bound[0], .shape = bound[1], .detail = bound[2], .flow = bound[3] });
        self.clouds.commit(device.textures, bank);
    }

    // Producer-filtered high strands and fibres.
    pub fn setHighClouds(self: *Sky, device: Device, renderer: *gpu.Renderer, texture: HighCloudTexture) !void {
        const sources = [2]gpu.Raw{ .{
            .width = texture.side,
            .height = texture.side,
            .levels = texture.levels,
            .bytes = std.mem.sliceAsBytes(texture.texels),
        }, .{
            .width = texture.fibre_side,
            .height = texture.fibre_side,
            .levels = texture.fibre_levels,
            .bytes = std.mem.sliceAsBytes(texture.fibres),
        } };
        for (sources) |source| try gpu.TextureCache.validateRaw(source, .r8g8b8a8_unorm);
        try device.context.waitIdle();
        const bank = self.high_clouds.next();
        const keys = self.high_clouds.keys[bank];
        var transfer = try device.transfer();
        defer transfer.deinit();
        const strands = try device.textures.acquireRaw(keys[0], sources[0], .r8g8b8a8_unorm, gpu.cloud_map.high_sampler_config, &transfer);
        errdefer if (!transfer.abandoned()) device.textures.release(keys[0]);
        const fibres = try device.textures.acquireRaw(keys[1], sources[1], .r8g8b8a8_unorm, gpu.cloud_map.high_sampler_config, &transfer);
        errdefer if (!transfer.abandoned()) device.textures.release(keys[1]);
        try transfer.finish();
        renderer.setHighClouds(strands, fibres);
        self.high_clouds.commit(device.textures, bank);
    }

    // The reference background's catalogue and diffuse map, which share a
    // frame. Answers the catalogue's cells per cube face, which the look
    // carries to the shader.
    pub fn setStars(self: *Sky, device: Device, renderer: *gpu.Renderer, stars: []const scene.Star, map: StarMap) !u32 {
        const source: gpu.Raw = .{ .width = map.width, .height = map.height, .bytes = std.mem.sliceAsBytes(map.texels) };
        try gpu.TextureCache.validateRaw(source, .r16g16b16a16_sfloat);
        for (map.texels) |texel| for (texel) |c| {
            if (!std.math.isFinite(c) or c < 0) return error.InvalidStarMap;
        };
        var field = try scene.stars.build(device.allocator, stars, 128, std.math.degreesToRadians(0.5));
        defer field.deinit(device.allocator);
        var densest: u32 = 0;
        for (field.offsets[0 .. field.offsets.len - 1], field.offsets[1..]) |first, end| densest = @max(densest, end - first);
        log.info("star field: {d} stars, densest cell {d} records (shader cap 160)", .{ stars.len, densest });
        try device.context.waitIdle();
        var uploaded = try gpu.star_field.Field.init(device.context, device.memory, std.mem.sliceAsBytes(field.offsets), std.mem.sliceAsBytes(field.stars));
        errdefer uploaded.deinit();
        const bank = self.stars.next();
        const key = self.stars.keys[bank][0];
        var transfer = try device.transfer();
        defer transfer.deinit();
        const bound = try device.textures.acquireRaw(key, source, .r16g16b16a16_sfloat, gpu.star_field.sampler_config, &transfer);
        errdefer if (!transfer.abandoned()) device.textures.release(key);
        try transfer.finish();
        renderer.setStars(&uploaded, bound);
        if (self.star_field) |*old| old.deinit();
        self.star_field = uploaded;
        self.stars.commit(device.textures, bank);
        return field.cells_per_face;
    }

    // Frame zero's stars and diffuse map, baked into one cube of `extent`
    // texels a side in the catalogue's frame; the look's `star_rotation`
    // turns it with the clock. 2048 puts a texel at about a pixel at 1600
    // rows and 70 degrees, 96 MiB as E5B9G9R9.
    pub fn setStarSky(
        self: *Sky,
        device: Device,
        sky: *const gpu.frame3d.Sky,
        stars: []const scene.Star,
        map: StarMap,
        extent: u32,
        gains: scene.star_sky.Gains,
    ) !void {
        const faces = try device.allocator.alloc(u32, 6 * @as(usize, extent) * extent);
        defer device.allocator.free(faces);
        try scene.star_sky.bake(device.allocator, faces, extent, stars, .{ .texels = map.texels, .width = map.width, .height = map.height }, gains);
        try device.context.waitIdle();
        const bank = self.stars.next();
        const key = self.stars.keys[bank][0];
        var transfer = try device.transfer();
        defer transfer.deinit();
        const bound = try device.textures.acquireCube(key, std.mem.sliceAsBytes(faces), extent, 4, .e5b9g9r9_ufloat_pack32, gpu.frame3d.star_sky_sampler, &transfer);
        errdefer if (!transfer.abandoned()) device.textures.release(key);
        try transfer.finish();
        sky.setStarSky(bound);
        self.stars.commit(device.textures, bank);
    }

    // RGBA8 sRGB albedo, longitude zero at the centre column and north up.
    pub fn setMoonMap(self: *Sky, device: Device, target: MoonTarget, width: u32, height: u32, texels: []const u8) !void {
        const source: gpu.Raw = .{ .width = width, .height = height, .bytes = texels };
        try gpu.TextureCache.validateRaw(source, .r8g8b8a8_srgb);
        try device.context.waitIdle();
        const bank = self.moon.next();
        const key = self.moon.keys[bank][0];
        var transfer = try device.transfer();
        defer transfer.deinit();
        const bound = try device.textures.acquireRaw(key, source, .r8g8b8a8_srgb, gpu.star_field.sampler_config, &transfer);
        errdefer if (!transfer.abandoned()) device.textures.release(key);
        try transfer.finish();
        switch (target) {
            .reference => |renderer| renderer.setMoonMap(bound),
            .frame_zero => |sky| sky.setMoonMap(bound),
        }
        self.moon.commit(device.textures, bank);
    }

    // Frame zero's moon glow for a disc drawn at this sine of its angular
    // radius, the value the frame's look draws it at.
    pub fn setMoonGlow(self: *Sky, device: Device, sky: *const gpu.frame3d.Sky, sin_radius: f32) !void {
        const G = scene.moon_glow;
        const texels = try device.allocator.alloc([4]f16, G.angles * G.azimuths * G.phases);
        defer device.allocator.free(texels);
        try G.bake(texels, sin_radius);
        const source: gpu.Raw = .{ .width = G.angles, .height = G.azimuths, .depth = G.phases, .bytes = std.mem.sliceAsBytes(texels) };
        try device.context.waitIdle();
        const bank = self.moon_glow.next();
        const key = self.moon_glow.keys[bank][0];
        var transfer = try device.transfer();
        defer transfer.deinit();
        const bound = try device.textures.acquireRaw(key, source, .r16g16b16a16_sfloat, gpu.frame3d.moon_glow_sampler, &transfer);
        errdefer if (!transfer.abandoned()) device.textures.release(key);
        try transfer.finish();
        sky.setMoonGlow(bound);
        self.moon_glow.commit(device.textures, bank);
    }
};

// The reference sky cube's level zero, read back for comparing against the
// host's model. A cold diagnostic that waits for the device. `output` holds
// the six faces one after another, each 128 texels square, row major.
pub fn readCube(device: Device, renderer: *gpu.Renderer, output: [][4]f16) !void {
    if (output.len != 6 * 128 * 128) return error.InvalidSkyReadback;
    try device.context.waitIdle();
    var buffer = try gpu.Buffer.init(device.context, device.memory, output.len * 8, .{ .transfer_dst_bit = true }, .readback);
    var release_buffer = true;
    defer if (release_buffer) buffer.deinit();
    var transfer = try device.transfer();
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

// `gpu.atmosphere.Parameters`' rows, in the order its comment lists them.
// The viewer's altitude is taken as the f32 difference of the two radii,
// which is the altitude the host's march starts from too.
pub fn atmosphereParameters(a: scene.Atmosphere, viewer_km: f32) gpu.atmosphere.Parameters {
    return .{ .rows = .{
        .{ a.bottom_radius, a.top_radius, a.rayleigh_scale_height, a.mie_scale_height },
        .{ a.rayleigh_scattering[0], a.rayleigh_scattering[1], a.rayleigh_scattering[2], 0 },
        .{ a.mie_scattering[0], a.mie_scattering[1], a.mie_scattering[2], a.mie_g_spread },
        .{ a.mie_extinction[0], a.mie_extinction[1], a.mie_extinction[2], a.mie_even },
        .{ a.ozone_absorption[0], a.ozone_absorption[1], a.ozone_absorption[2], 0 },
        .{ a.ozone_layer_width, a.ozone_linear_0, a.ozone_constant_0, a.ozone_linear_1 },
        .{ a.ozone_constant_1, a.aerosol, a.ozone, a.mie_g },
        .{ a.sky_samples_min, a.sky_samples_max, (a.bottom_radius + viewer_km) - a.bottom_radius, 0 },
        .{ a.ground_albedo[0], a.ground_albedo[1], a.ground_albedo[2], 0 },
        .{ a.bottom_radius + a.airglow_bottom, a.bottom_radius + a.airglow_top, a.airglow_field, 0 },
    } };
}

// A host table's RGB texels as RGBA, row by row, refusing anything a transport
// table cannot hold.
fn rgba(out: [][4]f32, table: anytype) error{InvalidAtmosphereTables}!void {
    var index: usize = 0;
    for (table) |row| for (row) |texel| {
        for (texel) |c| if (!std.math.isFinite(c) or c < 0) return error.InvalidAtmosphereTables;
        out[index] = .{ texel[0], texel[1], texel[2], 1 };
        index += 1;
    };
}
