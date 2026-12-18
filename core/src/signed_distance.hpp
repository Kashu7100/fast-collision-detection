#pragma once

namespace fcd {
namespace projection {

// Keep the two expressions visible to the compiler in the four-label
// loop. No target-specific vector types or instruction extensions.
#if defined(__GNUC__)
#define FCD_SIGNED_INLINE [[gnu::always_inline]] inline
#else
#define FCD_SIGNED_INLINE inline
#endif

// All differences use binary64, including differences between float inputs.
struct Vec {
    double x, y, z;
};

inline Vec operator-(Vec a, Vec b) {
    return Vec{a.x - b.x, a.y - b.y, a.z - b.z};
}
inline Vec operator*(double x, Vec v) {
    return Vec{x * v.x, x * v.y, x * v.z};
}
inline double dot(Vec a, Vec b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
inline Vec cross(Vec a, Vec b) {
    return Vec{a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline Vec choose(bool useA, Vec a, Vec b) {
    return Vec{useA ? a.x : b.x, useA ? a.y : b.y, useA ? a.z : b.z};
}

// Select a single line or the unrestricted plane, then divide once.
// A zero-length edge gives the point distance.
inline double residual(bool plane, Vec normal, Vec offset, Vec direction) {
    const Vec axis = choose(plane, normal, direction);
    const double h = dot(offset, axis);
    const double length = dot(axis, axis);
    const double clipped = h < 0. ? 0. : (h > length ? length : h);
    const double t = (plane ? h : clipped) / (length > 0. ? length : 1.);
    const Vec d = choose(plane, Vec{}, offset) - t * axis;
    return dot(d, d);
}

// A convex quadratic restricted by a violated inequality attains its
// new minimum on the cut. Impose t >= 0, s >= 0, then s + t <= 1
// for a + s*(b-a) + t*(c-a). The three signs are anchored at the
// corresponding edges to preserve a common zero at a shared vertex.
FCD_SIGNED_INLINE double vertexTriangle(Vec p, Vec a, Vec b, Vec c) {
    const Vec u = b - a, v = c - a, w = p - a;
    const Vec n = cross(u, v);
    const double s = dot(cross(a - c, p - c), n);
    const double t = dot(cross(u, w), n);
    const double r = dot(cross(c - b, p - b), n);
    const double x = dot(w, u), y = dot(w, v);
    const double area = dot(n, n);
    const bool ab = static_cast<bool>((t < 0.) | (area == 0.));
    const bool ca = ab ? x <= 0. : s < 0.;
    const bool bc = ca ? y > dot(v, v) : (ab ? x > dot(u, u) : r < 0.);
    const Vec axis = choose(bc, c - b, choose(ca, a - c, u));
    const Vec offset = choose(bc, p - b, choose(ca, p - c, w));
    return residual(!(ab | ca | bc), n, offset, axis);
}

// Minimize |w + t*v - s*u|, first restricting t, then s. When the
// directions are parallel t = 0 attains the free first-line minimum.
// If the first edge vanishes project its point onto [c,d].
FCD_SIGNED_INLINE double edgeEdge(Vec a, Vec b, Vec c, Vec d) {
    const Vec u = b - a, v = d - c, w = c - a;
    const Vec n = cross(u, v);
    const double area = dot(n, n);
    const double s = dot(cross(w, v), n), t = dot(cross(w, u), n);
    const bool high = t > area;
    const bool clipped = static_cast<bool>((t < 0.) | high | (area == 0.));
    const Vec fromA = choose(high, d - a, w);
    const double value = clipped ? dot(fromA, u) : s;
    const double limit = clipped ? dot(u, u) : area;
    const bool right = value > limit;
    const bool endpoint = static_cast<bool>((value < 0.) | right | (limit == 0.));
    const Vec offset = choose(endpoint, choose(right, b - c, a - c), fromA);
    return residual(!(clipped | endpoint), n, offset, choose(endpoint, v, u));
}

#undef FCD_SIGNED_INLINE
} // namespace projection
} // namespace fcd
