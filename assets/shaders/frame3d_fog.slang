// The fog pass's shader (`lenore-gpu/src/3d/fog.zig`): the whole of it is a
// style file, since what the medium is and how it looks is a game's style,
// while the pass, its targets and the way the output lays it over are the
// engine's. A game's own `fog.slang` is found ahead of the engine's
// (`style/fog.slang`, `build.zig`'s `style`); it takes the engine's sets and
// push constants (`gpu.Frame3D.Fog`), the overhead map's set among them, and
// the entry points `vertexMain` and `fragmentMain`, and reads its own settings
// from the light block's `application` rows.

#include "fog.slang"
