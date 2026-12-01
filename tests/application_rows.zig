const std = @import("std");
const gpu = @import("lenore-gpu");
const lenore = @import("lenore");

const Row = [4]f32;

test "application row ranges are laid in order from row 0" {
    const Rows = lenore.ApplicationRows(.{ .shafts = 1, .water = 6, .lamps = 3 });
    try std.testing.expectEqual(0, Rows.first(.shafts));
    try std.testing.expectEqual(1, Rows.first(.water));
    try std.testing.expectEqual(7, Rows.first(.lamps));
    try std.testing.expectEqual(3, Rows.count(.lamps));
    try std.testing.expectEqual(10, Rows.used);

    var rows: [gpu.frame3d.application_rows]Row = @splat(@splat(0));
    Rows.of(&rows, .lamps)[0] = .{ 1, 2, 3, 4 };
    try std.testing.expectEqual(Row{ 1, 2, 3, 4 }, rows[7]);
}

test "application row ranges reach the shaders as constants" {
    const Rows = lenore.ApplicationRows(.{ .shafts = 1, .lamps = 3 });
    try std.testing.expectEqualStrings(
        "// Generated from the game's ApplicationRows declaration. Do not edit.\n#pragma once\n" ++
            "static const uint shafts_row = 0;\nstatic const uint shafts_rows = 1;\n" ++
            "static const uint lamps_row = 1;\nstatic const uint lamps_rows = 3;\n",
        Rows.slang,
    );
}
