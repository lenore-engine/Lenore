const std = @import("std");
const platform = @import("lenore-platform");
const gpu = @import("lenore-gpu");
const res = @import("lenore-resources");

const checking = @import("builtin").mode.runtimeSafety();
var debug_allocator: std.heap.DebugAllocator(.{}) = .init;

// The example's own numbers, not engine policy and not measured. A consumer has
// to choose block sizes, and this is what choosing looks like.
const memory_config: gpu.memory.Config = .{
    .device_buffer_block_size = 64 << 20,
    .device_image_block_size = 64 << 20,
    .upload_buffer_block_size = 16 << 20,
    .readback_buffer_block_size = 8 << 20,
};

// Deliberately far below the module's default of 256 KiB blocks and 32 MiB.
// Growing the pool, exhausting it, stalling and reclaiming it are the paths that
// only a load bigger than the ceiling reaches, and a small ceiling is how this
// example reaches them without a large asset.
const staging_config: gpu.staging.Config = .{
    .block_capacity = 64 << 10,
    .max_blocks = 4,
};

// Four times the whole staging pool, so the copy below cannot be anything but a
// sequence of chunks with stalls between them.
const segmented_bytes: u64 = 1 << 20;

// What the host round trip below writes, copies to device memory, copies back
// and reads.
const round_trip_bytes: u64 = 256;

pub fn main(process: std.process.Init.Minimal) !void {
    const gpa = if (checking) debug_allocator.allocator() else std.heap.smp_allocator;
    defer if (checking) {
        if (debug_allocator.deinit() == .leak) std.log.err("memory leaked", .{});
    };

    var threaded: std.Io.Threaded = .init(gpa, .{});
    defer threaded.deinit();
    const io = threaded.io();

    var host: platform.Platform = try .init();
    defer host.deinit();

    var window = try host.createWindow(.{
        .preferred = .{ .width = 1280, .height = 720 },
        .title = "lenore-gpu core",
        .app_id = "lenore",
    });
    defer window.deinit();

    var context: gpu.Context = try .init(gpa, "lenore-gpu core", host.nativeDisplay());
    defer context.deinit();

    const surface: gpu.Surface = try .init(&context, window.nativeHandles());
    defer surface.deinit(&context);
    // What the device selector actually chose. Compilation cannot show any of
    // it, and a run that only prints the device name leaves the families and the
    // optional capabilities unconfirmed.
    std.log.info("device: {s}", .{context.deviceName()});
    std.log.info("queue families: graphics {d}, present {d}", .{
        context.graphics_queue.family,
        context.present_queue.family,
    });
    std.log.info("optional capabilities: memory budget {}, pipeline statistics {}", .{
        context.memory_budget_enabled,
        context.pipeline_statistics_enabled,
    });
    std.log.info("limits: max buffer size {d} MiB, max sampler anisotropy {d:.1}", .{
        context.max_buffer_size >> 20,
        context.max_sampler_anisotropy,
    });
    // The mip cap in image.zig and ktx2.zig is a chosen 16 levels, which
    // describes extents up to 32768. This prints what the device would actually
    // allow, so the relationship between the two is measured rather than
    // assumed. Vulkan specification, Limits, Required Limits table:
    // maxImageDimension2D is at least 4096 on any conformant implementation,
    // which is 13 levels.
    const image_limit = context.properties.limits.max_image_dimension_2d;
    std.log.info("limits: max 2D image {d}, so {d} mip levels", .{
        image_limit,
        std.math.log2_int(u32, image_limit) + 1,
    });
    // What a per-frame ring costs here and how many of them one descriptor set
    // can carry. The ring pads each frame up to the offset alignment and binds
    // one descriptor for every frame, so the first pair is the padding and the
    // second is the budget that decides how many rings can work that way.
    const limits = context.properties.limits;
    std.log.info("limits: dynamic offset alignment, uniform {d}, storage {d}", .{
        limits.min_uniform_buffer_offset_alignment,
        limits.min_storage_buffer_offset_alignment,
    });
    std.log.info("limits: dynamic bindings per set, uniform {d}, storage {d}", .{
        limits.max_descriptor_set_uniform_buffers_dynamic,
        limits.max_descriptor_set_storage_buffers_dynamic,
    });

    var allocator: gpu.MemoryAllocator = try .init(&context, gpa, io, memory_config);
    defer if (allocator.deinit() == .leak) std.log.err("gpu memory leaked", .{});

    // A per-frame ring on the device. Two frames, because one shows no stride
    // at all, and the whole point of the single-buffer form is that the frames
    // are separated by an offset rather than by being different buffers.
    const ring_frames = 2;
    const CameraUbo = extern struct {
        view_projection: [16]f32 align(16),
        position: [4]f32 align(16),
    };
    var camera_ring: gpu.per_frame.PerFrame(CameraUbo) = try .init(
        &context,
        &allocator,
        ring_frames,
        1,
        .{ .uniform_buffer_bit = true },
    );
    defer camera_ring.deinit();

    for (0..ring_frames) |index|
        camera_ring.slice(index)[0].position = .{ @floatFromInt(index), 0, 0, 1 };

    // Read back through the same mapping. Slots that overlap would return the
    // last value written for both, and nothing else reports that: a validation
    // layer sees a legal buffer and a legal offset either way.
    var separated = true;
    for (0..ring_frames) |index|
        separated = separated and
            camera_ring.slice(index)[0].position[0] == @as(f32, @floatFromInt(index));

    std.log.info("per-frame ring: payload {d} B, stride {d} B, offsets {d} and {d}, separated {}", .{
        @sizeOf(CameraUbo),
        camera_ring.stride,
        camera_ring.dynamicOffset(0),
        camera_ring.dynamicOffset(ring_frames - 1),
        separated,
    });

    // Upload memory is persistently mapped and coherent, so the writes below need
    // no flush. Ordering against the GPU read is what the submit provides: the
    // host write completes before vkQueueSubmit2, and Vulkan specification,
    // Host Write Ordering Guarantees, makes that write visible to the copy
    // without a barrier.
    var staging: gpu.StagingPool = try .init(&context, &allocator, gpa, staging_config);
    defer staging.deinit();

    var vertices: gpu.Buffer = try .init(
        &context,
        &allocator,
        1024,
        // A transfer source as well, so the round trip below can read it back.
        // A vertex buffer needs no such bit to be drawn from; this one earns it
        // by being copied out of.
        .{ .transfer_dst_bit = true, .transfer_src_bit = true, .vertex_buffer_bit = true },
        .device,
    );
    defer vertices.deinit();

    // A transfer larger than the whole pool, so every branch of the placement
    // policy runs: a fresh block, a full one, the ceiling, and the stall that
    // reclaims them all.
    var segmented: gpu.Buffer = try .init(
        &context,
        &allocator,
        segmented_bytes,
        .{ .transfer_dst_bit = true },
        .device,
    );
    defer segmented.deinit();

    // Cold setup: copies recorded into one transfer, which submits and waits as
    // often as reclaiming the pool requires. A frame loop would not idle the
    // queue like this.
    var setup_pool: gpu.commands.OneShotPool = try .init(&context);
    defer setup_pool.deinit(&context);

    var setup: gpu.Transfer = try .begin(&context, setup_pool.handle, &staging);
    {
        errdefer setup.deinit();

        // Two reservations, so the second one's offset is what makes the copy
        // region explicit rather than incidental.
        const filler = try setup.reserve(.{ .size = 64, .alignment = 4 });
        @memset(filler.bytes, 0x5A);
        const vertex_bytes = try setup.reserve(.{ .size = round_trip_bytes, .alignment = 4 });
        @memset(vertex_bytes.bytes, 0xA5);
        try vertices.recordCopyFrom(vertex_bytes.source, setup.commandBuffer(), .{
            .source_offset = vertex_bytes.offset,
            .size = vertex_bytes.bytes.len,
        });

        // A reservation returns what fits rather than refusing what does not, so
        // the loop is the caller's whole share of the work. The command buffer
        // is read inside it, because a stall retires the one read before.
        var written: u64 = 0;
        var chunks: u32 = 0;
        while (written < segmented_bytes) {
            const chunk = try setup.reserve(.{
                .size = segmented_bytes - written,
                .alignment = 4,
            });
            @memset(chunk.bytes, 0x33);
            try segmented.recordCopyFrom(chunk.source, setup.commandBuffer(), .{
                .source_offset = chunk.offset,
                .destination_offset = written,
                .size = chunk.bytes.len,
            });
            written += chunk.bytes.len;
            chunks += 1;
        }

        try setup.finish();
        std.log.info(
            "staging: {d} bytes in {d} chunks of at most {d}, {d} block(s) and {d} stall(s)",
            .{ segmented_bytes, chunks, staging.blockCapacity(), staging.blockCount(), setup.flushes },
        );
    }
    setup.deinit();

    // The round trip: host write into mapped upload memory, copy to device-local
    // memory, copy back into mapped readback memory, host read. It verifies the
    // bytes, which a validation layer does not: that reports misuse of the API,
    // not what the API moved.
    var readback: gpu.Buffer = try .init(
        &context,
        &allocator,
        1024,
        .{ .transfer_dst_bit = true },
        .readback,
    );
    defer readback.deinit();

    const verify = try gpu.commands.beginOneShot(&context, setup_pool.handle);
    try readback.recordCopyFrom(&vertices, verify, .{ .size = round_trip_bytes });
    try gpu.commands.submitOneShotAndWait(&context, setup_pool.handle, verify);

    const returned = readback.mapped().?[0..round_trip_bytes];
    var intact = true;
    for (returned) |byte| intact = intact and byte == 0xA5;
    std.log.info("readback: {d} bytes, contents intact {}", .{ returned.len, intact });

    var swapchain: gpu.Swapchain = try .init(&context, surface, gpa, .{ .width = 1280, .height = 720 }, .fifo, .ignored);
    defer swapchain.deinit();

    var frame: gpu.Frame = try .init(&context);
    defer frame.deinit(&context);

    // Where a released texture waits out the frames that could still be
    // sampling it. One slot here, because this example drives a single frame.
    var retirement: gpu.retirement.ResourceRetirement = try .init(gpa, 1);
    defer retirement.deinit(gpa);

    // The texture cache records one upload per fallback, so it needs a transfer
    // of its own to finish before anything can bind them.
    var cache_setup: gpu.Transfer = try .begin(&context, setup_pool.handle, &staging);
    var textures: gpu.TextureCache = try .init(&context, &allocator, gpa, &cache_setup, &retirement);
    defer if (textures.deinit() == .leak) std.log.err("texture references outstanding", .{});
    try cache_setup.finish();
    cache_setup.deinit();

    var storage: gpu.resources.ResourceStorage = .empty;
    defer storage.deinit(gpa);

    // A KTX2 file to load, if one was named. Without it every slot binds its
    // neutral fallback, which is the path a material without textures takes.
    // initAllocator because on Windows there is no other: the iterator owns the
    // buffer its arguments are decoded into, and `texture_path` points into it.
    var arguments: std.process.Args.Iterator = try .initAllocator(process.args, gpa);
    defer arguments.deinit();
    _ = arguments.skip();
    const texture_path = arguments.next();
    const ktx2_bytes: ?[]u8 = if (texture_path) |path|
        try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(64 << 20))
    else
        null;
    defer if (ktx2_bytes) |owned| gpa.free(owned);

    // A quad carrying every optional stream, so one batch exercises the
    // skinning, colour, second-UV and morph paths as well as the mandatory one.
    const quad = [_]res.Vertex3D{
        .{ .position = .{ -1, -1, 0 }, .normal = .{ 0, 0, 1 }, .uv = .{ 0, 0 }, .tangent = .{ 1, 0, 0, 1 } },
        .{ .position = .{ 1, -1, 0 }, .normal = .{ 0, 0, 1 }, .uv = .{ 1, 0 }, .tangent = .{ 1, 0, 0, 1 } },
        .{ .position = .{ 1, 1, 0 }, .normal = .{ 0, 0, 1 }, .uv = .{ 1, 1 }, .tangent = .{ 1, 0, 0, 1 } },
        .{ .position = .{ -1, 1, 0 }, .normal = .{ 0, 0, 1 }, .uv = .{ 0, 1 }, .tangent = .{ 1, 0, 0, 1 } },
    };
    const quad_indices = [_]u16{ 0, 1, 2, 2, 3, 0 };
    const morph_positions: [quad.len * 2 * 3]f32 = @splat(0.0);

    // The transaction: every copy through one transfer, and a failure anywhere
    // below rolls the whole thing back, the transfer first.
    var batch = try gpu.upload.Batch.begin(
        gpa,
        &context,
        &allocator,
        &storage,
        &textures,
        &staging,
        setup_pool.handle,
    );
    var uploaded: gpu.upload.Uploaded = uploaded: {
        errdefer batch.deinit();

        const mesh_handle = try batch.addMesh(u16, .{
            .vertices = &quad,
            .indices = &quad_indices,
            .streams = .{ .skinned = true, .colour = true, .uv1 = true },
            .morph = .{ .positions = &morph_positions, .target_count = 2 },
        });

        const set_handle = try batch.addTextureSet(.{
            .base_colour = if (ktx2_bytes) |bytes| .{ .request = .{
                .key = texture_path.?,
                .source = .{ .ktx2 = bytes },
            } } else null,
        });

        const mesh = storage.mesh(mesh_handle).?;
        std.log.info("mesh: {d} vertices, {d} indices, {d} morph targets, radius {d:.3}", .{
            mesh.vertex_count,
            mesh.index_count,
            mesh.morph_target_count,
            mesh.bounds.sphere.radius,
        });

        const set = storage.textureSet(set_handle).?;
        std.log.info("texture set: base colour {d}x{d} with {d} mips, normal {d}x{d}", .{
            set.base_colour.width,
            set.base_colour.height,
            set.base_colour.mip_levels,
            set.normal.width,
            set.normal.height,
        });

        break :uploaded try batch.finish();
    };
    defer uploaded.deinit(gpa, &storage, &textures);

    std.log.info("uploaded: {d} meshes, {d} texture sets, {d} textures cached", .{
        storage.meshCount(),
        storage.textureSetCount(),
        textures.count(),
    });

    // A batch dropped without finishing, which is the path the transaction exists
    // for. It retires its transfer before destroying what it registered, because
    // the command buffer holds commands naming those resources.
    {
        var rolled_back = try gpu.upload.Batch.begin(
            gpa,
            &context,
            &allocator,
            &storage,
            &textures,
            &staging,
            setup_pool.handle,
        );
        _ = try rolled_back.addMesh(u16, .{
            .vertices = &quad,
            .indices = &quad_indices,
        });
        _ = try rolled_back.addTextureSet(.{});
        std.log.info("rollback: {d} meshes and {d} sets registered", .{
            storage.meshCount(),
            storage.textureSetCount(),
        });
        rolled_back.deinit();
    }
    std.log.info("rollback: {d} meshes and {d} sets after it", .{
        storage.meshCount(),
        storage.textureSetCount(),
    });

    // Trimming returns blocks that no allocation is left in. A block still
    // holding the surviving mesh's buffers stays, so freeing nothing here is the
    // correct outcome rather than a failure.
    const blocks_before = allocator.liveBlockCount();
    allocator.trim();
    std.log.info("memory: {d} blocks, {d} after trim", .{
        blocks_before,
        allocator.liveBlockCount(),
    });

    // Binding is state, valid outside a render pass. Drawing is not, so
    // Mesh.draw stays uncompiled until there is one.
    const binding = try gpu.commands.beginOneShot(&context, setup_pool.handle);
    storage.mesh(uploaded.meshes.items[0]).?.bind(&context, binding, null);
    try gpu.commands.submitOneShotAndWait(&context, setup_pool.handle, binding);

    // Every transfer above finished, and finishing is what reclaims the blocks,
    // so what is left is the memory the pool grew to rather than anything still
    // held.
    std.log.info("staging: {d} block(s) resident, {d} bytes", .{
        staging.blockCount(),
        staging.residentBytes(),
    });

    // Samplers are cached by value, so the same configuration asked for twice is
    // created once.
    var samplers: gpu.sampler.SamplerCache = .init(&context);
    defer samplers.deinit(gpa);
    const repeat = try samplers.get(gpa, .{});
    const clamped = try samplers.get(gpa, .{ .address_mode_u = .clamp_to_edge });
    const repeat_again = try samplers.get(gpa, .{});
    std.log.info("samplers: {d} distinct, repeat reused {}", .{
        samplers.count(),
        repeat == repeat_again and repeat != clamped,
    });

    // Materials are packed on the host and uploaded once. The buffer is a single
    // copy shared by every frame, so this is configure-time work, not per-frame.
    var materials: gpu.materials.MaterialStorage = try .init(&context, &allocator, 64);
    defer materials.deinit();

    var info: res.MaterialInfo = .{
        .name = "example",
        .textures = .{},
        .factors = .{ .metallic = 0.0, .roughness = 0.4 },
        .rendering = .{ .alpha_mode = .mask },
    };
    info.textures.base_colour.path = "example.ktx2";
    try materials.upload(&.{gpu.materials.MaterialData.fromInfo(&info)});
    std.log.info("materials: {d} of {d} packed, {d} bytes", .{
        materials.count,
        materials.capacity,
        materials.byteSize(),
    });

    // This example composes and tears down; it does not present. The frame loop
    // belongs to the engine, and a module's example demonstrates the module.
    std.log.info("core composed and torn down", .{});
}
