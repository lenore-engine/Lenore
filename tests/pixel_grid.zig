const std = @import("std");
const lenore = @import("lenore");

const testing = std.testing;

test "the grid divides the surface by the largest scale that keeps the rows asked for" {
    const cases = [_]struct { surface: [2]u32, scale: u32, extent: [2]u32 }{
        // 1600 / 270 is 5.9: five keeps 320 rows, six would leave 267.
        .{ .surface = .{ 2560, 1600 }, .scale = 5, .extent = .{ 514, 322 } },
        .{ .surface = .{ 1920, 1080 }, .scale = 4, .extent = .{ 482, 272 } },
        // A side that does not divide is rounded up, so the target covers it.
        .{ .surface = .{ 1366, 768 }, .scale = 2, .extent = .{ 685, 386 } },
        // Fewer rows than asked for still draws, at one pixel per texel.
        .{ .surface = .{ 300, 200 }, .scale = 1, .extent = .{ 302, 202 } },
    };
    for (cases) |case| {
        const grid = lenore.engine.pixelGrid(.{ .width = case.surface[0], .height = case.surface[1] }, .{});
        try testing.expectEqual(case.scale, grid.scale);
        try testing.expectEqual(case.extent[0], grid.extent.width);
        try testing.expectEqual(case.extent[1], grid.extent.height);
    }
}

test "the target's inner part covers the surface whole at the grid's scale" {
    for ([_][2]u32{ .{ 2560, 1600 }, .{ 1366, 768 }, .{ 1001, 999 }, .{ 0, 0 } }) |side| {
        const grid = lenore.engine.pixelGrid(.{ .width = side[0], .height = side[1] }, .{ .min_height = 180 });
        const inner_width = grid.extent.width - 2 * lenore.engine.pixel_margin;
        const inner_height = grid.extent.height - 2 * lenore.engine.pixel_margin;
        try testing.expect(inner_width * grid.scale >= side[0]);
        try testing.expect(inner_height * grid.scale >= side[1]);
        try testing.expect(inner_width * grid.scale < side[0] + grid.scale);
        try testing.expect(inner_height * grid.scale < side[1] + grid.scale);
    }
}
