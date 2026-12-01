const std = @import("std");
const gpu = @import("lenore-gpu");
const res = @import("lenore-resources");

const fonts_module = @import("fonts.zig");

// The image every face's coverage is packed into, on the device, and the way
// the host's coverage reaches it.
//
// One image for all of them, because a draw command names an image: a second
// one is a second command, and a label in two weights would cost two draws
// instead of one. It holds four channels of coverage per texel, which is what
// lets one pipeline draw a solid fill, a grayscale glyph and a glyph measured
// per colour stripe with no branch between them.
pub const GlyphAtlas = struct {
    image: gpu.Image,
    // One copy of the atlas per frame slot. Sized to the whole of it so that a
    // dirty region always fits and there is no second upload path for the case
    // where it does not: loading a face dirties most of the atlas at once, and
    // splitting that across frames would be a mechanism serving one event.
    staging: gpu.per_frame.PerFrame(u32),
    // The image as the overlay's draws name it.
    handle: res.ImageHandle,

    pub const Device = struct {
        allocator: std.mem.Allocator,
        context: *gpu.Context,
        memory: *gpu.MemoryAllocator,
        staging: *gpu.StagingPool,
        // The layout transition at creation is a one-shot submission that
        // waits.
        pool: gpu.vk.CommandPool,
        samplers: *gpu.sampler.SamplerCache,
        frames: u32,
    };

    // Creates the image at `size` texels square, registers it with
    // `registry`, and leaves it in the layout the frame path expects.
    pub fn init(device: Device, registry: *gpu.ui.Registry, size: u32) !GlyphAtlas {
        var image: gpu.Image = try .init(device.context, device.memory, .{
            .width = size,
            .height = size,
            .format = .r8g8b8a8_unorm,
            .usage = .{ .sampled_bit = true, .transfer_dst_bit = true },
            // No swizzle. A glyph measured per colour stripe stores three
            // different numbers and a fourth for the pixel as a whole, so the
            // channels are read as they are; the atlas writes one coverage into
            // all four when there is only one.
        });
        errdefer image.deinit();

        // A quarter of the atlas's bytes, because a copy names a byte offset
        // and `vkCmdCopyBufferToImage` requires a multiple of four: a ring of
        // `u32` carries that alignment in the type rather than in arithmetic
        // this file would have to keep true. Four channels to a texel makes the
        // division exact.
        var staging: gpu.per_frame.PerFrame(u32) = try .init(
            device.context,
            device.memory,
            device.frames,
            @as(usize, size) * size * fonts_module.atlas_channels / 4,
            .{ .transfer_src_bit = true },
        );
        errdefer staging.deinit();

        const sampler = try device.samplers.get(device.allocator, .{
            // A glyph quad is snapped to whole pixels and sized in whole
            // texels, so the filter reads texel centres and linear returns what
            // nearest would. Clamping matters more: the atlas has one texel of
            // unwritten padding around every glyph, and a repeat mode would
            // wrap the far edge into it.
            .address_mode_u = .clamp_to_edge,
            .address_mode_v = .clamp_to_edge,
            .mipmap_mode = .nearest,
            .anisotropic = false,
        });
        const handle = try registry.add(device.context, device.allocator, image.view, sampler, .coverage);

        // Into the layout the frame path expects to find it in. Nothing has
        // been copied, so what the image holds is undefined; that is sound
        // because a texel is only ever sampled through a placement, and a
        // placement exists only for a glyph whose rows have been uploaded.
        var setup: gpu.Transfer = try .begin(device.context, device.pool, device.staging);
        defer setup.deinit();
        image.recordLayoutTransition(setup.commandBuffer(), .to_transfer_destination);
        image.recordLayoutTransition(setup.commandBuffer(), .toShaderRead(.{ .fragment_shader_bit = true }));
        try setup.finish();

        return .{ .image = image, .staging = staging, .handle = handle };
    }

    // After the registry that names the image, and once no frame samples it.
    pub fn deinit(self: *GlyphAtlas) void {
        self.staging.deinit();
        self.image.deinit();
        self.* = undefined;
    }

    // Carries whatever `fonts` has gained to the image, as whole rows, through
    // the staging copy of frame slot `slot`.
    //
    // Rows and not the dirty rectangle's columns: the coverage is stored row by
    // row at the atlas's full width, so a run of rows is one contiguous copy
    // while a rectangle is one copy per row of it. What that costs is the
    // texels either side of a new glyph, on the frames a new glyph appears.
    //
    // Two barriers around it, and the first is what the image being sampled
    // every frame makes necessary: the copy has to wait for the fragment reads
    // of frames still in flight, and the sampling below has to wait for the
    // copy. Nothing is recorded at all on a frame that rasterised nothing,
    // which after a face is loaded is every frame a Latin interface draws.
    pub fn upload(self: *GlyphAtlas, commands: gpu.vk.CommandBuffer, fonts: *fonts_module.Fonts, slot: usize) !void {
        const box = fonts.takeDirty() orelse return;

        // In bytes, which is four to a texel. The row is the unit of the copy
        // and the atlas is the unit of the ring, so both are that many times
        // what the texel count says.
        const row_bytes = @as(usize, fonts.atlasSize()) * fonts_module.atlas_channels;
        const first = @as(usize, box.y) * row_bytes;
        const length = @as(usize, box.height) * row_bytes;
        const bytes = std.mem.sliceAsBytes(self.staging.slice(slot));
        @memcpy(bytes[0..length], fonts.coverage()[first..][0..length]);

        self.image.recordLayoutTransition(commands, .fromShaderRead(.{ .fragment_shader_bit = true }));
        try self.image.recordCopyFrom(self.staging.storageBuffer(), commands, .{
            .buffer_offset = self.staging.dynamicOffset(slot),
            .mip_level = 0,
            .first_row = box.y,
            .row_count = box.height,
        });
        self.image.recordLayoutTransition(commands, .toShaderRead(.{ .fragment_shader_bit = true }));
    }
};
