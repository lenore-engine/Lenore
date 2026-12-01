const std = @import("std");
const zignal = @import("zignal");

const Allocator = std.mem.Allocator;

// Still pictures from files, as RGBA8 with straight alpha.
//
// What a file holds comes from its signature, never its name. PNG, JPEG, BMP
// and GIF are decoded in Zig. WebP and JPEG XL go through the system's libwebp
// and libjxl, which the decoders load the first time one is asked for and
// remember the outcome of (zignal, src/dynlib.zig, `Library.get`), so a host
// without them refuses those two formats and nothing else.
//
// A GIF is its first frame, composed.

pub const Pixel = zignal.Rgba(u8);
pub const Picture = zignal.Image(Pixel);

comptime {
    if (@sizeOf(Pixel) != 4 or
        @bitOffsetOf(Pixel, "r") != 0 or
        @bitOffsetOf(Pixel, "g") != 8 or
        @bitOffsetOf(Pixel, "b") != 16 or
        @bitOffsetOf(Pixel, "a") != 24)
    {
        @compileError("zignal RGBA8 no longer has byte-packed RGBA order");
    }
}

// What a decode may produce before it is refused. Checked by the decoders
// while they read, so a refused file costs its header and not its pixels,
// except where a decoder takes only a pixel count: there the sides are checked
// after decoding.
pub const Limits = struct {
    // Either side, in pixels.
    max_side: u32 = 16384,
    // 8K UHD: 33 megapixels, 133 MB decoded.
    max_pixels: usize = 7680 * 4320,
};

// Decodes the picture at `path`, absolute or relative to the working
// directory.
pub fn decodeFile(io: std.Io, gpa: Allocator, path: []const u8, limits: Limits) !Picture {
    const file = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer file.close(io);
    var buffer: [16 * 1024]u8 = undefined;
    var file_reader = file.reader(io, &buffer);
    // A failed read reaches the decoder as `ReadFailed`, and what failed is
    // kept on the file reader.
    return decode(io, gpa, &file_reader.interface, limits) catch |err| return file_reader.err orelse err;
}

pub fn decode(io: std.Io, gpa: Allocator, reader: *std.Io.Reader, limits: Limits) !Picture {
    const side: std.Io.Limit = .limited(limits.max_side);
    const pixels: std.Io.Limit = .limited(limits.max_pixels);

    var picture = switch (try zignal.image.Format.peek(reader)) {
        .png => try zignal.png.read(Pixel, io, gpa, reader, .{
            .max_width = side,
            .max_height = side,
            .max_pixels = pixels,
        }),
        .jpeg => try zignal.jpeg.read(Pixel, io, gpa, reader, .{
            .max_width = side,
            .max_height = side,
            .max_pixels = pixels,
        }),
        .bmp => try zignal.bmp.read(Pixel, io, gpa, reader, .{
            .max_width = side,
            .max_height = side,
            .max_pixels = pixels,
        }),
        .gif => try zignal.gif.read(Pixel, io, gpa, reader, .{
            .max_width = side,
            .max_height = side,
            .max_pixels = pixels,
        }),
        .webp => try zignal.webp.read(Pixel, io, gpa, reader, .{ .max_pixels = pixels }),
        .jxl => try zignal.jxl.read(Pixel, io, gpa, reader, .{ .max_pixels = pixels }),
    };
    errdefer picture.deinit(gpa);

    if (picture.rows == 0 or picture.cols == 0) return error.EmptyPicture;
    if (picture.rows > limits.max_side or picture.cols > limits.max_side) return error.PictureTooLarge;
    return picture;
}

// Scales every colour by its alpha, in place: the form a colour image is
// composited in.
pub fn premultiply(picture: Picture) void {
    for (0..picture.rows) |row| {
        for (picture.data[row * picture.stride ..][0..picture.cols]) |*pixel| {
            if (pixel.a == 255) continue;
            pixel.r = scaled(pixel.r, pixel.a);
            pixel.g = scaled(pixel.g, pixel.a);
            pixel.b = scaled(pixel.b, pixel.a);
        }
    }
}

// `colour * alpha / 255`, rounded to nearest, without a divide. Exact for
// every pair of bytes, which the tests check exhaustively.
pub fn scaled(colour: u8, alpha: u8) u8 {
    const product = @as(u32, colour) * alpha + 128;
    return @intCast((product + (product >> 8)) >> 8);
}

pub const Size = struct { width: u32, height: u32 };

// Premultiplied RGBA8 pictures to another size: a separable triangle filter
// whose support widens with the ratio, so it averages the pixels a target
// pixel covers when shrinking and interpolates between neighbours when
// enlarging. Weights that fall outside the source are dropped and the rest
// renormalised, which keeps an edge from darkening.
//
// It allocates nothing and runs on the calling thread: the caller holds the
// one pass's scratch, so a reader with no allocator (a bus property, a fixed
// buffer) can resize too. Larger pictures that want a sharper kernel and
// threads have zignal's `Image.resize`.
//
// `source` is `from.width * from.height * 4` bytes, `target`
// `to.width * to.height * 4`, `scratch` at least `resizeScratchLen(from, to)`.
// No side is zero.
pub fn resize(source: []const u8, from: Size, target: []u8, to: Size, scratch: []u8) void {
    std.debug.assert(from.width > 0 and from.height > 0 and to.width > 0 and to.height > 0);
    std.debug.assert(source.len == @as(usize, from.width) * from.height * 4);
    std.debug.assert(target.len == @as(usize, to.width) * to.height * 4);
    const middle = scratch[0..resizeScratchLen(from, to)];
    // Rows first, into `to.width` by `from.height`, then columns.
    for (0..from.height) |row| {
        resizeLine(source[row * from.width * 4 ..][0 .. from.width * 4], 4, from.width, middle[row * to.width * 4 ..][0 .. to.width * 4], 4, to.width);
    }
    for (0..to.width) |column| {
        resizeLine(middle[column * 4 ..], to.width * 4, from.height, target[column * 4 ..], to.width * 4, to.height);
    }
}

// The scratch `resize` needs from `from` to `to`: the row pass's result.
pub fn resizeScratchLen(from: Size, to: Size) usize {
    return @as(usize, to.width) * from.height * 4;
}

// The largest size with `from`'s proportions that fits in `side` by `side`,
// rounded to nearest, no side below one pixel.
pub fn contained(from: Size, side: u32) Size {
    if (from.width >= from.height) {
        const height = @max(1, (@as(u64, from.height) * side + from.width / 2) / from.width);
        return .{ .width = side, .height = @intCast(height) };
    }
    const width = @max(1, (@as(u64, from.width) * side + from.height / 2) / from.height);
    return .{ .width = @intCast(width), .height = side };
}

// One line of `count` pixels `stride` bytes apart to `out_count` pixels.
fn resizeLine(line: []const u8, stride: usize, count: u32, out: []u8, out_stride: usize, out_count: u32) void {
    const ratio = @as(f32, @floatFromInt(count)) / @as(f32, @floatFromInt(out_count));
    const support = @max(ratio, 1);
    for (0..out_count) |each| {
        const centre = (@as(f32, @floatFromInt(each)) + 0.5) * ratio - 0.5;
        const first: i64 = @intFromFloat(@floor(centre - support));
        const last: i64 = @intFromFloat(@ceil(centre + support));
        var sum: [4]f32 = @splat(0);
        var total: f32 = 0;
        var at = @max(first, 0);
        while (at <= @min(last, count - 1)) : (at += 1) {
            const weight = 1 - @abs(@as(f32, @floatFromInt(at)) - centre) / support;
            if (weight <= 0) continue;
            const pixel = line[@as(usize, @intCast(at)) * stride ..][0..4];
            for (0..4) |c| sum[c] += weight * @as(f32, @floatFromInt(pixel[c]));
            total += weight;
        }
        const pixel = out[each * out_stride ..][0..4];
        for (0..4) |c| pixel[c] = if (total > 0) @intFromFloat(@round(std.math.clamp(sum[c] / total, 0, 255))) else 0;
    }
}
