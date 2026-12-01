// The machine a run is on, read once at start and listed by the debug page:
// CPU, memory, GPU, driver, Vulkan, OS and the build.
const std = @import("std");
const builtin = @import("builtin");
const gpu = @import("lenore-gpu");

pub const Entry = struct {
    key: []const u8,
    buffer: [320]u8 = undefined,
    len: usize = 0,

    pub fn value(self: *const Entry) []const u8 {
        return self.buffer[0..self.len];
    }
};

pub const Machine = struct {
    // One per key `init` adds.
    entries: [7]Entry = undefined,
    count: usize = 0,

    pub fn rows(self: *const Machine) []const Entry {
        return self.entries[0..self.count];
    }

    // An entry whose text does not fit reads "Unavailable".
    fn add(self: *Machine, key: []const u8, comptime format: []const u8, args: anytype) void {
        if (self.count == self.entries.len) return;
        const entry = &self.entries[self.count];
        self.count += 1;
        entry.* = .{ .key = key };
        var writer: std.Io.Writer = .fixed(&entry.buffer);
        writer.print(format, args) catch {
            const fallback = "Unavailable";
            @memcpy(entry.buffer[0..fallback.len], fallback);
            entry.len = fallback.len;
            return;
        };
        entry.len = writer.buffered().len;
    }

    // `properties` is the device's, as `Context.properties` holds them.
    pub fn init(properties: gpu.vk.PhysicalDeviceProperties) Machine {
        var self: Machine = .{};
        var brand_buffer: [48]u8 = undefined;
        const brand = cpuBrand(&brand_buffer);
        if (std.Thread.getCpuCount()) |cores|
            self.add("CPU", "{s} ({d} logical cores)", .{ brand, cores })
        else |_|
            self.add("CPU", "{s} (logical cores unavailable)", .{brand});

        if (std.process.totalSystemMemory()) |bytes|
            self.add("Memory", "{d:.2} GiB", .{@as(f64, @floatFromInt(bytes)) / (1024 * 1024 * 1024)})
        else |_|
            self.add("Memory", "Unavailable", .{});

        const device_type: []const u8 = switch (properties.device_type) {
            .integrated_gpu => "integrated",
            .discrete_gpu => "discrete",
            .virtual_gpu => "virtual",
            .cpu => "CPU",
            else => "other",
        };
        self.add("GPU", "{s} (0x{x:0>4}, {s})", .{ std.mem.sliceTo(&properties.device_name, 0), properties.vendor_id, device_type });

        const driver = decodeDriver(properties.vendor_id, builtin.target.os.tag, properties.driver_version);
        if (driver.build) |build|
            self.add("Driver", "{d}.{d}.{d}.{d}", .{ driver.major, driver.minor, driver.patch.?, build })
        else if (driver.patch) |patch|
            self.add("Driver", "{d}.{d}.{d}", .{ driver.major, driver.minor, patch })
        else
            self.add("Driver", "{d}.{d}", .{ driver.major, driver.minor });

        const api = decodeApi(properties.api_version);
        self.add("Vulkan", "{d}.{d}.{d}", .{ api.major, api.minor, api.patch.? });

        switch (builtin.target.os.tag) {
            .linux => {
                const uts = std.posix.uname();
                self.add("OS", "Linux {s}", .{std.mem.sliceTo(&uts.release, 0)});
            },
            .windows => {
                var version: std.os.windows.RTL_OSVERSIONINFOW = undefined;
                version.dwOSVersionInfoSize = @sizeOf(@TypeOf(version));
                if (std.os.windows.ntdll.RtlGetVersion(&version) == .SUCCESS)
                    self.add("OS", "Windows {d}.{d}.{d}", .{ version.dwMajorVersion, version.dwMinorVersion, version.dwBuildNumber })
                else
                    self.add("OS", "Windows (version unavailable)", .{});
            },
            else => self.add("OS", "{t}", .{builtin.target.os.tag}),
        }

        self.add("Build", "Zig {f}, {t}, {t}-{t}-{t}", .{ builtin.zig_version, builtin.mode, builtin.target.cpu.arch, builtin.target.os.tag, builtin.target.abi });
        return self;
    }
};

pub const Version = struct {
    major: u32,
    minor: u32,
    patch: ?u32 = null,
    build: ?u32 = null,
};

// vk.xml, VK_API_VERSION_MAJOR/MINOR/PATCH. The variant bits above the major
// are dropped.
pub fn decodeApi(raw: u32) Version {
    return .{ .major = (raw >> 22) & 0x7f, .minor = (raw >> 12) & 0x3ff, .patch = raw & 0xfff };
}

// vk.xml gives `driverVersion` no encoding: it is the vendor's. NVIDIA's and
// Intel's on Windows are packed their own way; every other driver is read as
// an API version.
pub fn decodeDriver(vendor: u32, os: std.Target.Os.Tag, raw: u32) Version {
    if (vendor == 0x10de) return .{
        .major = raw >> 22,
        .minor = (raw >> 14) & 0xff,
        .patch = (raw >> 6) & 0xff,
        .build = raw & 0x3f,
    };
    if (vendor == 0x8086 and os == .windows) return .{
        .major = raw >> 14,
        .minor = raw & 0x3fff,
    };
    return decodeApi(raw);
}

fn cpuBrand(buffer: *[48]u8) []const u8 {
    const arch = builtin.target.cpu.arch;
    if (arch == .x86 or arch == .x86_64) {
        if (cpuid(0x80000000)[0] >= 0x80000004) {
            for (0..3) |leaf| {
                const registers = cpuid(0x80000002 + @as(u32, @intCast(leaf)));
                const bytes: [16]u8 = @bitCast(registers);
                @memcpy(buffer[leaf * 16 ..][0..16], &bytes);
            }
            const brand = std.mem.trim(u8, std.mem.sliceTo(buffer, 0), " ");
            if (brand.len > 0) return brand;
        }
    }
    return @tagName(arch);
}

fn cpuid(leaf: u32) [4]u32 {
    var eax: u32 = undefined;
    var ebx: u32 = undefined;
    var ecx: u32 = undefined;
    var edx: u32 = undefined;
    asm volatile ("cpuid"
        : [_] "={eax}" (eax),
          [_] "={ebx}" (ebx),
          [_] "={ecx}" (ecx),
          [_] "={edx}" (edx),
        : [_] "{eax}" (leaf),
          [_] "{ecx}" (@as(u32, 0)),
    );
    return .{ eax, ebx, ecx, edx };
}
