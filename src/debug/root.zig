// Debug tools an application drives from its own UI hooks: the console, the
// overlay and its frame graph, the debug page, the settings panel, the
// machine report and the per-frame log.

const console = @import("console.zig");
const frame_log = @import("frame_log.zig");
const machine = @import("machine.zig");
const overlay = @import("overlay.zig");
const page = @import("page.zig");
const panel = @import("panel.zig");

pub const Console = console.Console;
pub const FrameLog = frame_log.FrameLog;

pub const Overlay = overlay.DebugOverlay;
pub const OverlayLines = overlay.Lines;
pub const OverlaySide = overlay.Side;
pub const FrameGraph = overlay.FrameGraph;
pub const graph_frames = overlay.graph_frames;

pub const Page = page.Page;
pub const Section = page.Section;
pub const Line = page.Line;
pub const Place = page.Place;
pub const colours = page.colours;
pub const font_points = page.font_points;
pub const openFont = page.openFont;

pub const Panel = panel.Panel;
pub const PanelRows = panel.Rows;
pub const PanelLayout = panel.Layout;
pub const PanelSide = panel.Side;

pub const Machine = machine.Machine;
pub const decodeApi = machine.decodeApi;
pub const decodeDriver = machine.decodeDriver;
