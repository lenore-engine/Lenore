// The engine: the one place that consumes every lenore-* module at once.
//
// That is a structural position and not a convenience. A module names no
// sibling, so nothing else may hold a value from two of them, and every
// translation between them is therefore written here or written again by
// whoever declines to use this. The same rule places composition and policy:
// the frame loop, lifetimes, the world, and time.
//
// The modules remain usable without this. Each builds and tests from its own
// directory, and an application that wants its own composition imports them
// directly. What it inherits in exchange is the translation layer above.
//
// Every file below is a namespace named after it, and a caller names what it
// uses through that namespace: `lenore.picture.decode`, not a flattened alias.
// The names at the top are the few that nearly every application spells, kept
// there as well. A type that belongs to `lenore-gpu` is spelled through
// `lenore-gpu`, never re-exported here.

// What nearly every application spells.
pub const Engine = engine.Engine;
pub const EngineOptions = engine.Options;
pub const Hooks = engine.Hooks;
pub const SunCasterPass = engine.SunCasterPass;
pub const Level = level.Level;
pub const World = world.World;
pub const Look = look.Look;
pub const ApplicationRows = rows.ApplicationRows;
pub const FrameTime = time.FrameTime;
pub const FixedTick = time.FixedTick;
pub const FlyCamera = camera.FlyCamera;
pub const OrbitCamera = camera.OrbitCamera;
pub const MouseLook = camera.MouseLook;
pub const MoveKeys = camera.MoveKeys;
pub const FrameLog = debug.FrameLog;
pub const Console = debug.Console;
pub const packLight = translate.packLight;
pub const FontId = fonts.FontId;
pub const Device2D = surface.Device;
pub const Surface2D = surface.Surface;
pub const Audio = audio.Audio;

// The loop, its options and its hooks; whole-pixel enlargement.
pub const engine = @import("engine.zig");
// The frame clock, the fixed tick, frame timing and phases.
pub const time = @import("time.zig");

// The world, what is loaded into it, and the cameras that move through it.
pub const world = @import("world/state.zig");
pub const level = @import("world/level.zig");
pub const camera = @import("world/camera.zig");
pub const images = @import("3d/images.zig");
pub const environment = @import("3d/environment.zig");

// The 3D frame's look and the systems behind it.
pub const look = @import("3d/look.zig");
pub const rows = @import("3d/rows.zig");
pub const shadow = @import("3d/shadow.zig");
pub const sky = @import("3d/sky.zig");
pub const indirect = @import("3d/indirect.zig");
pub const upscaler = @import("3d/upscaler.zig");
// The shading the engine ships, whole and by pass.
pub const shaders = @import("shaders.zig");

// Translation between the modules: lights, vertex sources, batches, UI events.
pub const translate = @import("translate.zig");

// Two-dimensional pictures and the surface that draws them.
pub const picture = @import("2d/picture.zig");
pub const surface = @import("2d/surface.zig");

// Text and the interface.
pub const fonts = @import("text/fonts.zig");
pub const ui = @import("ui.zig");

// Debug tools an application drives from its own UI hooks.
pub const debug = @import("debug/root.zig");

// A host and a client in one process, and the record that replays a run.
pub const link = @import("link.zig");
pub const journal = @import("journal.zig");

// Device lifetime and clip playback composed by the engine.
pub const audio = @import("audio.zig");
