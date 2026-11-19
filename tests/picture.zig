const std = @import("std");
const lenore = @import("lenore");
const zignal = @import("zignal");

const testing = std.testing;

test "scaling a colour by its alpha rounds to nearest for every pair of bytes" {
    for (0..256) |colour| {
        for (0..256) |alpha| {
            const exact = (colour * alpha * 2 + 255) / 510;
            try testing.expectEqual(exact, lenore.premultiplyChannel(@intCast(colour), @intCast(alpha)));
        }
    }
}

test "premultiplying leaves opaque pixels and scales the rest, through a stride" {
    // Two rows of two pixels, each row followed by a pixel outside the
    // picture that must not change.
    var data = [_]lenore.PicturePixel{
        .{ .r = 200, .g = 100, .b = 50, .a = 255 }, .{ .r = 255, .g = 255, .b = 255, .a = 128 }, .{ .r = 9, .g = 9, .b = 9, .a = 0 },
        .{ .r = 10, .g = 20, .b = 30, .a = 0 },     .{ .r = 255, .g = 0, .b = 128, .a = 51 },    .{ .r = 9, .g = 9, .b = 9, .a = 0 },
    };
    const picture: lenore.Picture = .{ .rows = 2, .cols = 2, .data = &data, .stride = 3 };
    lenore.premultiply(picture);

    try testing.expectEqual(lenore.PicturePixel{ .r = 200, .g = 100, .b = 50, .a = 255 }, data[0]);
    try testing.expectEqual(lenore.PicturePixel{ .r = 128, .g = 128, .b = 128, .a = 128 }, data[1]);
    try testing.expectEqual(lenore.PicturePixel{ .r = 9, .g = 9, .b = 9, .a = 0 }, data[2]);
    try testing.expectEqual(lenore.PicturePixel{ .r = 0, .g = 0, .b = 0, .a = 0 }, data[3]);
    try testing.expectEqual(lenore.PicturePixel{ .r = 51, .g = 0, .b = 26, .a = 51 }, data[4]);
    try testing.expectEqual(lenore.PicturePixel{ .r = 9, .g = 9, .b = 9, .a = 0 }, data[5]);
}

test "a file with no signature a decoder knows is refused" {
    var reader: std.Io.Reader = .fixed("not a picture at all");
    try testing.expectError(
        error.UnsupportedImageFormat,
        lenore.decodePicture(testing.io, testing.allocator, &reader, .{}),
    );
}

fn encodedPng(allocator: std.mem.Allocator, data: []lenore.PicturePixel, rows: u32, cols: u32) ![]u8 {
    const source: lenore.Picture = .initFromSlice(rows, cols, data);
    return zignal.png.encode(lenore.PicturePixel, testing.io, allocator, source, .{});
}

test "a PNG decodes to the pixels it was written from" {
    var data = [_]lenore.PicturePixel{
        .{ .r = 255, .g = 0, .b = 0, .a = 255 }, .{ .r = 0, .g = 255, .b = 0, .a = 128 }, .{ .r = 0, .g = 0, .b = 255, .a = 0 },
        .{ .r = 1, .g = 2, .b = 3, .a = 4 },     .{ .r = 5, .g = 6, .b = 7, .a = 8 },     .{ .r = 9, .g = 10, .b = 11, .a = 12 },
    };
    const bytes = try encodedPng(testing.allocator, &data, 2, 3);
    defer testing.allocator.free(bytes);

    var reader: std.Io.Reader = .fixed(bytes);
    var decoded = try lenore.decodePicture(testing.io, testing.allocator, &reader, .{});
    defer decoded.deinit(testing.allocator);

    try testing.expectEqual(@as(u32, 2), decoded.rows);
    try testing.expectEqual(@as(u32, 3), decoded.cols);
    for (0..2) |row| {
        try testing.expectEqualSlices(
            lenore.PicturePixel,
            data[row * 3 ..][0..3],
            decoded.data[row * decoded.stride ..][0..3],
        );
    }
}

test "a side past the limit is refused before the pixels are decoded" {
    var data: [3]lenore.PicturePixel = @splat(.{ .r = 0, .g = 0, .b = 0, .a = 255 });
    const bytes = try encodedPng(testing.allocator, &data, 1, 3);
    defer testing.allocator.free(bytes);

    var reader: std.Io.Reader = .fixed(bytes);
    const refused = lenore.decodePicture(testing.io, testing.allocator, &reader, .{ .max_side = 2 });
    try testing.expectError(error.ImageTooLarge, refused);
}
