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
