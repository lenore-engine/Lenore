const std = @import("std");
const lenore = @import("lenore");
const zignal = @import("zignal");

const testing = std.testing;

test "scaling a colour by its alpha rounds to nearest for every pair of bytes" {
    for (0..256) |colour| {
        for (0..256) |alpha| {
            const exact = (colour * alpha * 2 + 255) / 510;
            try testing.expectEqual(exact, lenore.picture.scaled(@intCast(colour), @intCast(alpha)));
        }
    }
}

test "premultiplying leaves opaque pixels and scales the rest, through a stride" {
    // Two rows of two pixels, each row followed by a pixel outside the
    // picture that must not change.
    var data = [_]lenore.picture.Pixel{
        .{ .r = 200, .g = 100, .b = 50, .a = 255 }, .{ .r = 255, .g = 255, .b = 255, .a = 128 }, .{ .r = 9, .g = 9, .b = 9, .a = 0 },
        .{ .r = 10, .g = 20, .b = 30, .a = 0 },     .{ .r = 255, .g = 0, .b = 128, .a = 51 },    .{ .r = 9, .g = 9, .b = 9, .a = 0 },
    };
    const picture: lenore.picture.Picture = .{ .rows = 2, .cols = 2, .data = &data, .stride = 3 };
    lenore.picture.premultiply(picture);

    try testing.expectEqual(lenore.picture.Pixel{ .r = 200, .g = 100, .b = 50, .a = 255 }, data[0]);
    try testing.expectEqual(lenore.picture.Pixel{ .r = 128, .g = 128, .b = 128, .a = 128 }, data[1]);
    try testing.expectEqual(lenore.picture.Pixel{ .r = 9, .g = 9, .b = 9, .a = 0 }, data[2]);
    try testing.expectEqual(lenore.picture.Pixel{ .r = 0, .g = 0, .b = 0, .a = 0 }, data[3]);
    try testing.expectEqual(lenore.picture.Pixel{ .r = 51, .g = 0, .b = 26, .a = 51 }, data[4]);
    try testing.expectEqual(lenore.picture.Pixel{ .r = 9, .g = 9, .b = 9, .a = 0 }, data[5]);
}

test "a file with no signature a decoder knows is refused" {
    var reader: std.Io.Reader = .fixed("not a picture at all");
    try testing.expectError(
        error.UnsupportedImageFormat,
        lenore.picture.decode(testing.io, testing.allocator, &reader, .{}),
    );
}

fn encodedPng(allocator: std.mem.Allocator, data: []lenore.picture.Pixel, rows: u32, cols: u32) ![]u8 {
    const source: lenore.picture.Picture = .initFromSlice(rows, cols, data);
    return zignal.png.encode(lenore.picture.Pixel, testing.io, allocator, source, .{});
}

test "a PNG decodes to the pixels it was written from" {
    var data = [_]lenore.picture.Pixel{
        .{ .r = 255, .g = 0, .b = 0, .a = 255 }, .{ .r = 0, .g = 255, .b = 0, .a = 128 }, .{ .r = 0, .g = 0, .b = 255, .a = 0 },
        .{ .r = 1, .g = 2, .b = 3, .a = 4 },     .{ .r = 5, .g = 6, .b = 7, .a = 8 },     .{ .r = 9, .g = 10, .b = 11, .a = 12 },
    };
    const bytes = try encodedPng(testing.allocator, &data, 2, 3);
    defer testing.allocator.free(bytes);

    var reader: std.Io.Reader = .fixed(bytes);
    var decoded = try lenore.picture.decode(testing.io, testing.allocator, &reader, .{});
    defer decoded.deinit(testing.allocator);

    try testing.expectEqual(@as(u32, 2), decoded.rows);
    try testing.expectEqual(@as(u32, 3), decoded.cols);
    for (0..2) |row| {
        try testing.expectEqualSlices(
            lenore.picture.Pixel,
            data[row * 3 ..][0..3],
            decoded.data[row * decoded.stride ..][0..3],
        );
    }
}

test "a side past the limit is refused before the pixels are decoded" {
    var data: [3]lenore.picture.Pixel = @splat(.{ .r = 0, .g = 0, .b = 0, .a = 255 });
    const bytes = try encodedPng(testing.allocator, &data, 1, 3);
    defer testing.allocator.free(bytes);

    var reader: std.Io.Reader = .fixed(bytes);
    const refused = lenore.picture.decode(testing.io, testing.allocator, &reader, .{ .max_side = 2 });
    try testing.expectError(error.ImageTooLarge, refused);
}

test "a resize keeps a flat colour, averages what it shrinks and copies the nearest edge when it enlarges" {
    var scratch: [64]u8 = undefined;

    // A flat colour stays flat at the edges: weights past the source are
    // dropped, not counted as black.
    const flat: [24]u8 = @bitCast(@as([6][4]u8, @splat(.{ 10, 20, 30, 40 })));
    var out: [4 * 4]u8 = undefined;
    lenore.picture.resize(&flat, .{ .width = 3, .height = 2 }, &out, .{ .width = 2, .height = 2 }, &scratch);
    for (0..4) |at| try testing.expectEqualSlices(u8, &.{ 10, 20, 30, 40 }, out[at * 4 ..][0..4]);

    const pair = [_]u8{ 200, 0, 0, 200, 0, 0, 0, 0 };
    var one: [4]u8 = undefined;
    lenore.picture.resize(&pair, .{ .width = 2, .height = 1 }, &one, .{ .width = 1, .height = 1 }, &scratch);
    try testing.expectEqualSlices(u8, &.{ 100, 0, 0, 100 }, &one);

    var grown: [4 * 4]u8 = undefined;
    lenore.picture.resize(&pair, .{ .width = 2, .height = 1 }, &grown, .{ .width = 4, .height = 1 }, &scratch);
    try testing.expectEqualSlices(u8, &.{ 200, 0, 0, 200 }, grown[0..4]);
    try testing.expectEqualSlices(u8, &.{ 0, 0, 0, 0 }, grown[12..16]);
}

test "a contained size keeps the proportions and never drops a side to zero" {
    try testing.expectEqual(lenore.picture.Size{ .width = 64, .height = 2 }, lenore.picture.contained(.{ .width = 70, .height = 2 }, 64));
    try testing.expectEqual(lenore.picture.Size{ .width = 1, .height = 24 }, lenore.picture.contained(.{ .width = 1, .height = 100 }, 24));
    try testing.expectEqual(lenore.picture.Size{ .width = 48, .height = 27 }, lenore.picture.contained(.{ .width = 1920, .height = 1080 }, 48));
}
