const std = @import("std");
const gpu = @import("lenore-gpu");
const lenore = @import("lenore");

const testing = std.testing;
const shaders = lenore.shaders;

// `gpu.spirv.fragmentOutputs` against modules slangc actually produced. Here
// rather than in `lenore-gpu` because these are the only real modules in reach.

test "the resolve declares its picture, its history and their depth and nothing past them" {
    try testing.expectEqual(@as(u32, 0b111), try gpu.spirv.fragmentOutputs(shaders.temporal.spirv, std.mem.span(shaders.temporal.fragment_entry)));
}

test "the shaded scene keeps the prepass's motion by declaring only the picture" {
    // The main pass's motion sits at location 1. The engine's shaded pipeline
    // leaves it to the prepass, which is what declaring no output there means.
    try testing.expectEqual(@as(u32, 0b1), try gpu.spirv.fragmentOutputs(shaders.scene.spirv, std.mem.span(shaders.scene.fragment_entry)));
}

test "the prepass's motion entry writes the motion at its own pass's first location" {
    try testing.expectEqual(@as(u32, 0b1), try gpu.spirv.fragmentOutputs(shaders.scene.spirv, std.mem.span(shaders.scene.motion_fragment_entry)));
}

test "a vertex entry point is not a fragment one" {
    try testing.expectError(error.MissingEntryPoint, gpu.spirv.fragmentOutputs(shaders.scene.spirv, std.mem.span(shaders.scene.vertex_entry[0])));
    try testing.expectError(error.MissingEntryPoint, gpu.spirv.fragmentOutputs(shaders.scene.spirv, "fragmentMai"));
}

test "a module that is not SPIR-V or that runs past its end is refused" {
    try testing.expectError(error.InvalidModule, gpu.spirv.fragmentOutputs(&.{ 0, 0, 0, 0, 0 }, "fragmentMain"));
    // An instruction claiming three words where one remains.
    try testing.expectError(error.InvalidModule, gpu.spirv.fragmentOutputs(&.{ 0x07230203, 0x00010300, 0, 1, 0, (3 << 16) | 15 }, "fragmentMain"));
    // A word count of zero would never advance.
    try testing.expectError(error.InvalidModule, gpu.spirv.fragmentOutputs(&.{ 0x07230203, 0x00010300, 0, 1, 0, 0 }, "fragmentMain"));
}
