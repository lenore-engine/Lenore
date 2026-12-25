const std = @import("std");
const lenore = @import("lenore");
const platform = @import("lenore-platform");

const testing = std.testing;

// Drives the clock by hand. Same shape as lenore-platform's own clock suite:
// std.Io.failing with the two entry points the clock uses replaced.
const FakeIo = struct {
    now_ns: i96,
    vtable: std.Io.VTable,

    fn init(now_ns: i96) FakeIo {
        return .{ .now_ns = now_ns, .vtable = std.Io.failing.vtable.* };
    }

    fn io(self: *FakeIo) std.Io {
        self.vtable.now = now;
        return .{ .userdata = self, .vtable = &self.vtable };
    }

    fn now(userdata: ?*anyopaque, _: std.Io.Clock) std.Io.Timestamp {
        const self: *FakeIo = @ptrCast(@alignCast(userdata.?));
        return .{ .nanoseconds = self.now_ns };
    }

    fn advance(self: *FakeIo, nanoseconds: i96) void {
        self.now_ns += nanoseconds;
    }
};

const ms = std.time.ns_per_ms;

test "a frame's delta is the interval, and the index counts from zero" {
    var fake: FakeIo = .init(5_000);
    var frame_clock: lenore.time.FrameClock = .start(.init(fake.io()));

    // Three different intervals. Equal ones would let an accumulator that
    // reused the previous frame's value pass.
    const intervals = [_]u64{ 16 * ms, 33 * ms, 8 * ms };
    var expected_elapsed: u64 = 0;
    for (intervals, 0..) |interval, index| {
        fake.advance(@intCast(interval));
        expected_elapsed += interval;

        const time = frame_clock.tick();
        try testing.expectEqual(index, time.index);
        try testing.expectEqual(interval, time.interval_ns);
        try testing.expectEqual(expected_elapsed, time.elapsed_ns);
        try testing.expectEqual(false, time.stalled());
        try testing.expectApproxEqAbs(
            @as(f32, @floatCast(lenore.time.seconds(interval))),
            time.delta,
            1e-9,
        );
    }
}

test "a stalled frame is clamped for the world and reported in full" {
    var fake: FakeIo = .init(0);
    var frame_clock: lenore.time.FrameClock = .start(.init(fake.io()));

    // Well past the bound, and not a multiple of it, so a clamp that returned
    // the interval or a fraction of it is visible.
    const stall = 2_500 * ms;
    fake.advance(stall);
    const time = frame_clock.tick();

    try testing.expect(time.stalled());
    try testing.expectEqual(@as(u64, stall), time.interval_ns);
    try testing.expectApproxEqAbs(@as(f32, 0.1), time.delta, 1e-9);
    // The clamp shortens the step, never the clock: the next frame is still
    // placed where the wall clock puts it.
    try testing.expectEqual(@as(u64, stall), time.elapsed_ns);
}

test "the exact bound is not a stall, and one nanosecond past it is" {
    var fake: FakeIo = .init(0);
    var frame_clock: lenore.time.FrameClock = .start(.init(fake.io()));

    fake.advance(@intCast(lenore.time.max_frame_delta_ns));
    const at_bound = frame_clock.tick();
    try testing.expectEqual(false, at_bound.stalled());
    try testing.expectApproxEqAbs(@as(f32, 0.1), at_bound.delta, 1e-9);

    fake.advance(@intCast(lenore.time.max_frame_delta_ns + 1));
    try testing.expect(frame_clock.tick().stalled());
}

// The reason `tick` subtracts nanoseconds rather than two elapsed seconds.
// Measured with numpy: at ten hours of uptime the f32 spacing is 3.906 ms, so
// differencing f32 elapsed there turns a 60 Hz frame into 16.602 ms or worse.
test "a frame late in a long run keeps its interval exactly" {
    const ten_hours: i96 = 10 * 3600 * std.time.ns_per_s;
    var fake: FakeIo = .init(0);
    var frame_clock: lenore.time.FrameClock = .start(.init(fake.io()));

    fake.advance(ten_hours);
    _ = frame_clock.tick();

    const interval: u64 = 16_666_667;
    fake.advance(@intCast(interval));
    const time = frame_clock.tick();

    try testing.expectEqual(interval, time.interval_ns);
    // Tighter than the 3.906 ms an f32 elapsed could resolve there, and tighter
    // than the 0.065 ms error that differencing would produce.
    try testing.expectApproxEqAbs(@as(f32, 0.016666667), time.delta, 1e-6);
}

test "the fps window closes on time and separates the worst frame from the mean" {
    var counter: lenore.time.FpsCounter = .init(150 * ms);

    // Nine frames of 10 ms and one of 60: the window fills at exactly 150 ms
    // with a mean of 15 and a worst of 60. Equal frames would let a counter
    // that reported the mean as the worst pass, and the 60 is not the frame
    // that closes the window, so neither can stand in for the other.
    var frame: lenore.FrameTime = .{
        .elapsed_ns = 0,
        .interval_ns = 10 * ms,
        .delta = 0.01,
        .index = 0,
    };
    for (0..8) |_| try testing.expectEqual(null, counter.record(frame));

    frame.interval_ns = 60 * ms;
    try testing.expectEqual(null, counter.record(frame));

    frame.interval_ns = 10 * ms;
    const report = counter.record(frame).?;
    try testing.expectEqual(@as(u32, 10), report.frames);
    try testing.expectEqual(@as(u64, 150 * ms), report.elapsed_ns);
    try testing.expectApproxEqAbs(@as(f32, 15), report.mean_ms, 1e-4);
    try testing.expectApproxEqAbs(@as(f32, 60), report.worst_ms, 1e-4);
    try testing.expectApproxEqAbs(@as(f32, 10.0 / 0.15), report.fps, 1e-3);
}

test "a closed window carries nothing into the next one" {
    var counter: lenore.time.FpsCounter = .init(10 * ms);
    const slow: lenore.FrameTime = .{
        .elapsed_ns = 0,
        .interval_ns = 40 * ms,
        .delta = 0.04,
        .index = 0,
    };
    const quick: lenore.FrameTime = .{
        .elapsed_ns = 0,
        .interval_ns = 12 * ms,
        .delta = 0.012,
        .index = 1,
    };

    const first = counter.record(slow).?;
    try testing.expectApproxEqAbs(@as(f32, 40), first.worst_ms, 1e-4);

    // The 40 ms frame must not survive into this window as either the worst or
    // a summand.
    const second = counter.record(quick).?;
    try testing.expectEqual(@as(u32, 1), second.frames);
    try testing.expectEqual(@as(u64, 12 * ms), second.elapsed_ns);
    try testing.expectApproxEqAbs(@as(f32, 12), second.worst_ms, 1e-4);
}

test "phase splits partition the total" {
    var fake: FakeIo = .init(1_000);
    var timer: lenore.time.PhaseTimer = .begin(.init(fake.io()));

    fake.advance(3 * ms);
    const first = timer.split();
    fake.advance(7 * ms);
    const second = timer.split();
    fake.advance(11 * ms);
    // Dropped on purpose: a phase nobody keeps is lost time, and the total
    // still spans it.
    _ = timer.split();

    try testing.expectEqual(@as(u64, 3 * ms), first);
    try testing.expectEqual(@as(u64, 7 * ms), second);
    try testing.expectEqual(@as(u64, 21 * ms), timer.total());
}

test "the total excludes a phase that is still running" {
    var fake: FakeIo = .init(0);
    var timer: lenore.time.PhaseTimer = .begin(.init(fake.io()));

    fake.advance(5 * ms);
    _ = timer.split();
    fake.advance(9 * ms);

    try testing.expectEqual(@as(u64, 5 * ms), timer.total());
}

test "the phase window averages over the frames it summed" {
    var window: lenore.time.FramePhases = .{};
    // Three frames of different shapes, so a mean taken over the wrong count or
    // a field summed into its neighbour is visible.
    for ([_]lenore.time.FramePhases{
        .{ .wait_ns = 100, .world_ns = 20, .record_ns = 6 },
        .{ .wait_ns = 200, .world_ns = 40, .record_ns = 9 },
        .{ .wait_ns = 300, .world_ns = 60, .record_ns = 15 },
    }) |frame| window.add(frame);

    const mean = window.mean(3);
    try testing.expectEqual(@as(u64, 200), mean.wait_ns);
    try testing.expectEqual(@as(u64, 40), mean.world_ns);
    try testing.expectEqual(@as(u64, 10), mean.record_ns);
    // A phase nothing spent time in stays zero rather than picking up a
    // neighbour's total.
    try testing.expectEqual(@as(u64, 0), mean.acquire_ns);
    try testing.expectEqual(@as(u64, 250), mean.total());
}

test "a window of no frames divides nothing" {
    const window: lenore.time.FramePhases = .{ .wait_ns = 7 };
    try testing.expectEqual(@as(u64, 0), window.mean(0).wait_ns);
}

// One whole frame: every phase closed in order, then the frame ended. The value
// a phase gets is a function of its position, so a split written into its
// neighbour's field moves a number the assertions name.
fn wholeFrame(metrics: *lenore.time.FrameMetrics, weight: u64, interval_ns: u64) void {
    metrics.beginFrame();
    inline for (@typeInfo(lenore.time.Phase).@"enum".field_values) |field_value| {
        metrics.record(@fromBackingInt(@intCast(field_value)), weight * (field_value + 1));
    }
    metrics.endFrame(.{
        .elapsed_ns = 0,
        .interval_ns = interval_ns,
        .delta = 0,
        .index = 0,
    });
}

test "every phase closes its own field" {
    var metrics: lenore.time.FrameMetrics = .init(std.time.ns_per_s);
    metrics.beginFrame();
    inline for (@typeInfo(lenore.time.Phase).@"enum".field_values) |field_value| {
        metrics.record(@fromBackingInt(@intCast(field_value)), field_value + 1);
    }

    try testing.expectEqual(@as(u64, 1), metrics.phases.events_ns);
    try testing.expectEqual(@as(u64, 2), metrics.phases.ui_ns);
    try testing.expectEqual(@as(u64, 3), metrics.phases.wait_ns);
    try testing.expectEqual(@as(u64, 4), metrics.phases.acquire_ns);
    try testing.expectEqual(@as(u64, 5), metrics.phases.update_ns);
    try testing.expectEqual(@as(u64, 6), metrics.phases.world_ns);
    try testing.expectEqual(@as(u64, 7), metrics.phases.rings_ns);
    try testing.expectEqual(@as(u64, 8), metrics.phases.record_ns);
    try testing.expectEqual(@as(u64, 9), metrics.phases.submit_ns);
    try testing.expectEqual(@as(u64, 10), metrics.phases.present_ns);
    // Ten phases numbered one to ten.
    try testing.expectEqual(@as(u64, 55), metrics.phases.total());
}

test "a window reports the phases of exactly the frames it counted" {
    var metrics: lenore.time.FrameMetrics = .init(100 * ms);

    // Three frames of different weights, so a mean taken over the wrong count
    // is visible rather than cancelling.
    wholeFrame(&metrics, 1, 30 * ms);
    try testing.expectEqual(@as(?lenore.time.FpsCounter.Report, null), metrics.last_fps);
    wholeFrame(&metrics, 2, 30 * ms);
    try testing.expectEqual(@as(u64, 0), metrics.closed_windows);

    wholeFrame(&metrics, 3, 40 * ms);
    const report = metrics.last_fps.?;
    try testing.expectEqual(@as(u32, 3), report.frames);
    try testing.expectEqual(@as(u64, 1), metrics.closed_windows);

    // Weights 1, 2 and 3 sum to 6 per unit of position, so the mean is 2.
    try testing.expectEqual(@as(u64, 2), metrics.last_phases.events_ns);
    try testing.expectEqual(@as(u64, 10), metrics.last_phases.update_ns);
    // The last phase of the frame, which is the one a window closed too early
    // reports as nothing.
    try testing.expectEqual(@as(u64, 20), metrics.last_phases.present_ns);
    try testing.expectEqual(@as(u64, 110), metrics.last_phases.total());
}

test "a window keeps its longest frame whole and starts the next without it" {
    var metrics: lenore.time.FrameMetrics = .init(100 * ms);
    wholeFrame(&metrics, 1, 30 * ms);
    wholeFrame(&metrics, 5, 30 * ms);
    wholeFrame(&metrics, 2, 40 * ms);
    try testing.expectEqual(@as(u64, 1), metrics.closed_windows);
    try testing.expectEqual(@as(u64, 2 * 55), metrics.last_frame.total());
    try testing.expectEqual(@as(u64, 5 * 55), metrics.last_longest.total());
    try testing.expectEqual(@as(u64, 5 * 5), metrics.last_longest.update_ns);

    wholeFrame(&metrics, 1, 50 * ms);
    wholeFrame(&metrics, 1, 50 * ms);
    try testing.expectEqual(@as(u64, 2), metrics.closed_windows);
    try testing.expectEqual(@as(u64, 55), metrics.last_longest.total());
}

test "a frame the loop abandoned is in no window" {
    var metrics: lenore.time.FrameMetrics = .init(ms);

    // Opened, four phases closed, and then dropped where the loop takes an
    // early exit. Its numbers are large enough to be unmistakable in the answer.
    metrics.beginFrame();
    metrics.record(.events, 1000);
    metrics.record(.ui, 1000);
    metrics.record(.wait, 1000);
    metrics.record(.acquire, 1000);

    wholeFrame(&metrics, 1, 2 * ms);
    try testing.expectEqual(@as(u64, 1), metrics.closed_windows);
    try testing.expectEqual(@as(u32, 1), metrics.last_fps.?.frames);
    try testing.expectEqual(@as(u64, 1), metrics.last_phases.events_ns);
    try testing.expectEqual(@as(u64, 55), metrics.last_phases.total());
}

test "a closed window carries no phases into the next one" {
    var metrics: lenore.time.FrameMetrics = .init(ms);

    wholeFrame(&metrics, 4, 2 * ms);
    try testing.expectEqual(@as(u64, 4 * 55), metrics.last_phases.total());

    wholeFrame(&metrics, 1, 2 * ms);
    try testing.expectEqual(@as(u64, 2), metrics.closed_windows);
    try testing.expectEqual(@as(u64, 55), metrics.last_phases.total());
}

test "the shader clock folds into its period and keeps its resolution" {
    // Inside the period it is the elapsed time itself.
    const early: lenore.FrameTime = .{
        .elapsed_ns = 90 * std.time.ns_per_s,
        .interval_ns = 0,
        .delta = 0.0,
        .index = 0,
    };
    try std.testing.expectApproxEqAbs(@as(f32, 90.0), early.shaderSeconds(), 1.0e-4);

    // Past it, it starts again rather than growing without bound. Ten hours in,
    // an unfolded f32 would space its values 3.9 ms apart and a surface
    // animated on it would visibly step.
    const late: lenore.FrameTime = .{
        .elapsed_ns = 10 * 3600 * std.time.ns_per_s + 12 * std.time.ns_per_s,
        .interval_ns = 0,
        .delta = 0.0,
        .index = 0,
    };
    try std.testing.expectApproxEqAbs(@as(f32, 12.0), late.shaderSeconds(), 1.0e-4);

    // And what it hands a shader is always small enough for f32 to resolve
    // finely. The worst case is the end of the period, and two things hold
    // there: the value never leaves the period, and the spacing between
    // representable values stays a fifth of a millisecond, which is under the
    // shortest frame anything here will draw.
    //
    // The bound is inclusive because the last nanoseconds of the period round
    // up to the period itself in f32. That is the same instant as zero for
    // anything periodic in it, which is what everything reading this clock has
    // to be anyway.
    const worst: lenore.FrameTime = .{
        .elapsed_ns = lenore.time.shader_clock_period_ns - 1,
        .interval_ns = 0,
        .delta = 0.0,
        .index = 0,
    };
    const value = worst.shaderSeconds();
    try std.testing.expect(value <= 3600.0);
    try std.testing.expect(std.math.floatEps(f32) * value < 1.0e-3);
}

test "a fixed tick is due at its start and then once a period" {
    var ticks: lenore.FixedTick = .start(10 * ms, 4, 1_000);

    try testing.expect(ticks.take(1_000));
    try testing.expect(!ticks.take(1_000));
    try testing.expectEqual(@as(?u64, 1_000 + 10 * ms), ticks.deadline(1_000));
    try testing.expect(!ticks.take(1_000 + 10 * ms - 1));
    try testing.expect(ticks.take(1_000 + 10 * ms));
}

test "a late tick does not push back the ones after it" {
    var ticks: lenore.FixedTick = .start(10, 4, 0);

    try testing.expect(ticks.take(0));
    // Seven late. The next is still due at twenty, not at twenty-seven.
    try testing.expect(ticks.take(17));
    try testing.expectEqual(@as(?u64, 20), ticks.deadline(19));
    try testing.expect(ticks.take(20));
}

test "a schedule past its backlog starts over at the present and counts what it gave up" {
    // Due at ten. Four periods behind that is fifty, which is still a backlog
    // to catch up rather than one to drop.
    var at_bound: lenore.FixedTick = .start(10, 4, 0);
    try testing.expect(at_bound.take(0));
    try testing.expectEqual(@as(?u64, null), at_bound.deadline(50));
    try testing.expectEqual(@as(u64, 0), at_bound.dropped);
    try testing.expectEqual(@as(u64, 10), at_bound.next_ns);

    // One nanosecond past it. Ticks were due at 10 through 50; one runs now and
    // the four before it are dropped.
    var past: lenore.FixedTick = .start(10, 4, 0);
    try testing.expect(past.take(0));
    try testing.expectEqual(@as(?u64, null), past.deadline(51));
    try testing.expectEqual(@as(u64, 4), past.dropped);
    try testing.expect(past.take(51));
    try testing.expectEqual(@as(?u64, 61), past.deadline(51));
}

test "a restarted schedule is due at once and drops nothing for the pause" {
    var ticks: lenore.FixedTick = .start(10, 4, 0);
    try testing.expect(ticks.take(0));

    // A thread that slept a second: the gap is a pause, not a backlog.
    ticks.restart(1_000);
    try testing.expect(ticks.take(1_000));
    try testing.expectEqual(@as(?u64, 1_010), ticks.deadline(1_000));
    try testing.expectEqual(@as(u64, 0), ticks.dropped);
}
