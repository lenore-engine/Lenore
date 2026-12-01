const gpu = @import("lenore-gpu");

// Texture-cache keys in two banks, so a texture installed again uploads under
// the bank not in use and the textures a frame may still read stay acquired
// until their replacements are in place. `count` keys a bank, released and
// replaced together.
//
// The order a replacement follows: `next` names the bank, the caller acquires
// its keys and points the descriptors at them, and `commit` releases the old
// bank. An upload that fails releases what it acquired itself and leaves the
// installed bank as it was.
pub fn Banked(comptime count: usize) type {
    return struct {
        const Self = @This();

        keys: [2][count][]const u8,
        // Null while nothing is installed and the descriptors hold fallbacks.
        current: ?u1 = null,

        pub fn init(keys: [2][count][]const u8) Self {
            return .{ .keys = keys };
        }

        pub fn next(self: *const Self) u1 {
            return if (self.current) |current| current ^ 1 else 0;
        }

        pub fn commit(self: *Self, textures: *gpu.TextureCache, bank: u1) void {
            self.release(textures);
            self.current = bank;
        }

        pub fn release(self: *Self, textures: *gpu.TextureCache) void {
            const current = self.current orelse return;
            for (self.keys[current]) |key| textures.release(key);
            self.current = null;
        }
    };
}
