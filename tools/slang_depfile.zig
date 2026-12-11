const std = @import("std");

// Runs slangc and rewrites the dependency list it wrote into one Zig's build
// system can read.
//
// Tooling for the build, used on a Windows host only. There slangc 2026.20
// escapes the paths it lists as `D\:\\dir\\file`, and the tokenizer in
// std.Build.Cache.DepTokenizer (0.17.1) resolves neither `\:` nor a doubled
// backslash in a prerequisite, so the step fails opening a path that does not
// exist. Both are rewritten here, the separators to `/`. An escaped space is
// left as it is, which the tokenizer does resolve.
//
// It wraps the compiler rather than following it in a step of its own, because
// the dependency list has to belong to the step whose cache it decides.
//
// Usage: slang_depfile <slangc> [<argument>]..., with -depfile <path> among them

pub fn main(init: std.process.Init) !u8 {
    const arena = init.arena.allocator();
    const io = init.io;

    var argv = try std.process.Args.Iterator.initAllocator(init.minimal.args, arena);
    defer argv.deinit();
    _ = argv.skip();

    var command: std.ArrayList([]const u8) = .empty;
    var depfile: ?[]const u8 = null;
    while (argv.next()) |arg| {
        if (command.items.len != 0 and std.mem.eql(u8, command.items[command.items.len - 1], "-depfile")) depfile = arg;
        try command.append(arena, arg);
    }
    const path = depfile orelse {
        std.debug.print("usage: slang_depfile <slangc> ... -depfile <path>\n", .{});
        return error.InvalidUsage;
    };

    var child = std.process.spawn(io, .{ .argv = command.items }) catch |err| {
        std.debug.print("cannot run {s}: {t}\n", .{ command.items[0], err });
        return err;
    };
    switch (try child.wait(io)) {
        .exited => |code| if (code != 0) return code,
        else => |term| {
            std.debug.print("{s} ended abnormally: {t}\n", .{ command.items[0], term });
            return 1;
        },
    }

    const cwd: std.Io.Dir = .cwd();
    const text = try cwd.readFileAlloc(io, path, arena, .limited(1 << 20));
    // Never longer than the input: every rewrite drops one byte.
    const rewritten = try arena.alloc(u8, text.len);
    var length: usize = 0;
    var index: usize = 0;
    while (index < text.len) : (index += 1) {
        var byte = text[index];
        if (byte == '\\' and index + 1 < text.len) switch (text[index + 1]) {
            '\\' => {
                byte = '/';
                index += 1;
            },
            ':' => {
                byte = ':';
                index += 1;
            },
            else => {},
        };
        rewritten[length] = byte;
        length += 1;
    }
    try cwd.writeFile(io, .{ .sub_path = path, .data = rewritten[0..length] });
    return 0;
}
