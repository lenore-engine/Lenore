const std = @import("std");

// The light block's application rows: four floats each, which the engine's own
// shaders never read. `look.zig` holds this equal to
// `gpu.frame3d.application_rows`. The number is here rather than read from
// there because this file is also imported by `build.zig`, which has no
// module to read it from.
pub const capacity = 16;

pub const Row = [4]f32;

// A game's division of the application rows into named ranges, declared once
// and read by both sides: Zig through `first`, `count` and `of`, the game's
// shaders through `slang`, which the build writes to
// `application_rows.slang` (`-Dapplication-rows`). An index typed twice, once
// in a writer and once in the shader reading it, is the drift this removes.
//
// `ranges` is a struct of row counts, laid from row 0 in declaration order:
// `.{ .shafts = 1, .lamps = 6 }` puts the shafts in row 0 and the lamps in
// rows 1 to 6. Rows past the last range are unused.
pub fn ApplicationRows(comptime ranges: anytype) type {
    const Ranges = @TypeOf(ranges);
    const names = @typeInfo(Ranges).@"struct".field_names;

    const firsts: [names.len]usize, const counts: [names.len]usize, const total: usize = comptime layout: {
        var firsts: [names.len]usize = undefined;
        var counts: [names.len]usize = undefined;
        var next: usize = 0;
        for (names, 0..) |name, index| {
            const rows: usize = @field(ranges, name);
            if (rows == 0) @compileError("application row range `" ++ name ++ "` is empty");
            firsts[index] = next;
            counts[index] = rows;
            next += rows;
        }
        if (next > capacity) @compileError(std.fmt.comptimePrint(
            "the application row ranges take {d} rows, and the light block has {d}",
            .{ next, capacity },
        ));
        break :layout .{ firsts, counts, next };
    };

    return struct {
        pub const Name = std.meta.FieldEnum(Ranges);

        // How many rows the ranges take, from row 0.
        pub const used = total;

        pub fn first(comptime name: Name) usize {
            return firsts[@backingInt(name)];
        }

        pub fn count(comptime name: Name) usize {
            return counts[@backingInt(name)];
        }

        pub fn of(rows: *[capacity]Row, comptime name: Name) *[count(name)]Row {
            return rows[comptime first(name)..][0..comptime count(name)];
        }

        // `static const uint <name>_row` for the first row of each range and
        // `<name>_rows` for its length, one pair per range. Once-only, since a
        // style file and the shader including it may both include it.
        pub const slang: []const u8 = source: {
            var text: []const u8 = "// Generated from the game's ApplicationRows declaration. Do not edit.\n#pragma once\n";
            for (names, 0..) |name, index| text = text ++ std.fmt.comptimePrint(
                "static const uint {s}_row = {d};\nstatic const uint {s}_rows = {d};\n",
                .{ name, firsts[index], name, counts[index] },
            );
            break :source text;
        };
    };
}
