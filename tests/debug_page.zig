const std = @import("std");
const gpu = @import("lenore-gpu");
const lenore = @import("lenore");

const testing = std.testing;

// vk.xml, VK_MAKE_API_VERSION(0, 1, 3, 280).
const vulkan_1_3_280: u32 = (1 << 22) | (3 << 12) | 280;

test "an API version decodes as vk.xml packs it" {
    const version = lenore.decodeApiVersion(vulkan_1_3_280);
    try testing.expectEqual(@as(u32, 1), version.major);
    try testing.expectEqual(@as(u32, 3), version.minor);
    try testing.expectEqual(@as(?u32, 280), version.patch);
    try testing.expectEqual(@as(?u32, null), version.build);
}

test "a driver without a vendor packing reads as an API version" {
    const amd = lenore.decodeDriverVersion(0x1002, .linux, vulkan_1_3_280);
    try testing.expectEqual(lenore.decodeApiVersion(vulkan_1_3_280), amd);
    // Intel packs its own way only on Windows.
    const intel = lenore.decodeDriverVersion(0x8086, .linux, vulkan_1_3_280);
    try testing.expectEqual(lenore.decodeApiVersion(vulkan_1_3_280), intel);
}

test "the machine lists the device as its properties give it" {
    var properties = std.mem.zeroes(gpu.vk.PhysicalDeviceProperties);
    properties.api_version = vulkan_1_3_280;
    properties.driver_version = (25 << 22) | (1 << 12) | 4;
    properties.vendor_id = 0x1002;
    properties.device_type = .integrated_gpu;
    const name = "Test GPU";
    @memcpy(properties.device_name[0..name.len], name);

    const machine: lenore.DebugMachine = .init(properties);
    const rows = machine.rows();
    try testing.expectEqual(@as(usize, 7), rows.len);
    const expected = [_][2][]const u8{
        .{ "GPU", "Test GPU (0x1002, integrated)" },
        .{ "Driver", "25.1.4" },
        .{ "Vulkan", "1.3.280" },
    };
    for (expected) |pair| {
        const row = for (rows) |*row| {
            if (std.mem.eql(u8, row.key, pair[0])) break row;
        } else return error.TestMissingRow;
        try testing.expectEqualStrings(pair[1], row.value());
    }
}

test "a debug line is cut at a character, not inside one" {
    var line: lenore.DebugLine = .{ .key_color = lenore.debug_colours.cyan };
    // Two-byte characters past the line's capacity.
    var long: [800]u8 = undefined;
    for (0..400) |index| @memcpy(long[2 * index ..][0..2], "ж");
    line.text(lenore.debug_colours.bright, "{s}", .{&long});
    const span = line.spans[0];
    const written = line.buffer[span.start..span.end];
    try testing.expect(std.unicode.utf8ValidateSlice(written));
    // The capacity is even, so whole two-byte characters fill it exactly.
    try testing.expectEqual(line.buffer.len, written.len);
    // Full: what follows is dropped rather than overwriting.
    line.text(lenore.debug_colours.bright, "more", .{});
    try testing.expectEqual(@as(usize, 1), line.count);
}

test "a section keeps its first lines and drops the rest" {
    var section: lenore.DebugSection = .{};
    for (0..section.lines.len + 5) |index| section.line().field("Row", "{d}", .{index});
    try testing.expectEqual(section.lines.len, section.count);
}
