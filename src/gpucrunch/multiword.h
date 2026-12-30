// Extended-precision reals for CUDA, from Polartrace (https://github.com/lolamartini/polartrace:
// crates/pt-gpu/src/wgsl/{eft,df64,qf128,pol}.wgsl,
// crates/pt-core/src/hprec.rs). License: MIT OR Apache-2.0.
//
//   df64   2 floats, ~48 bits (unit roundoff ~4e-15)
//   qf128  4 floats, ~96 bits (unit roundoff ~1.3e-29)
//
// The algorithms are Dekker's, Knuth's, and Hida-Li-Bailey's. They are only right when every
// operation is rounded as written: compile with -fmad=false (gpucrunch does). The one change from the
// WGSL is two_prod, which uses an explicit fused multiply-add: the same exact result, faster.
// Exponents are those of a float: magnitudes from ~1e-38 to ~3e38, and the low words lose bits once
// a value is below ~1e-16 (qf128: they fall under the smallest float).
#pragma once
typedef unsigned char u8;
typedef unsigned int u32;
typedef unsigned long long u64;
typedef long long i64;
#define GL __device__ __forceinline__
#ifndef NAN
#define NAN __int_as_float(0x7fc00000)
#define INFINITY __int_as_float(0x7f800000)
#endif

GL void two_sum(float a, float b, float &s, float &e) { s = a + b; float v = s - a; e = (a - (s - v)) + (b - v); }
GL void quick_two_sum(float a, float b, float &s, float &e) { s = a + b; e = b - (s - a); }
GL void two_prod(float a, float b, float &p, float &e) { p = a * b; e = fmaf(a, b, -p); }
GL void three_sum(float &a, float &b, float &c) {
    float t, te, u, ue, v, ve;
    two_sum(a, b, t, te); two_sum(c, t, u, ue); two_sum(te, ue, v, ve);
    a = u; b = v; c = ve;
}
GL void three_sum2(float &a, float &b, float c) {
    float t, te, u, ue;
    two_sum(a, b, t, te); two_sum(c, t, u, ue);
    a = u; b = te + ue;
}

// ---------------------------------------------------------------- df64
struct df64 {
    float w[2];
    GL df64() {}
    GL df64(float a, float b) { w[0] = a; w[1] = b; }
    GL df64(float x) { w[0] = x; w[1] = 0.f; }
    GL df64(double x) { w[0] = (float)x; w[1] = (float)(x - (double)w[0]); }
    GL df64(int x) : df64((double)x) {}
    GL df64(u32 x) : df64((double)x) {}
    GL df64(i64 x);
    GL df64(u64 x);
};
GL df64 operator-(df64 a) { return df64(-a.w[0], -a.w[1]); }
GL df64 operator+(df64 a, df64 b) {
    float s, se, t, te, u, ue, r, re;
    two_sum(a.w[0], b.w[0], s, se); two_sum(a.w[1], b.w[1], t, te);
    quick_two_sum(s, se + t, u, ue); quick_two_sum(u, ue + te, r, re);
    return df64(r, re);
}
GL df64 operator-(df64 a, df64 b) { return a + (-b); }
GL df64 operator*(df64 a, df64 b) {
    float p, e, r, re;
    two_prod(a.w[0], b.w[0], p, e);
    quick_two_sum(p, e + (a.w[0] * b.w[1] + a.w[1] * b.w[0]), r, re);
    return df64(r, re);
}
GL df64 mul_word(df64 a, float b) {
    float p, e, r, re;
    two_prod(a.w[0], b, p, e); quick_two_sum(p, e + a.w[1] * b, r, re);
    return df64(r, re);
}
GL df64 operator/(df64 a, df64 b) {
    float q1 = a.w[0] / b.w[0];
    df64 r = a - mul_word(b, q1);
    float q2 = r.w[0] / b.w[0];
    r = r - mul_word(b, q2);
    float q3 = r.w[0] / b.w[0], s, e;
    quick_two_sum(q1, q2, s, e);
    return df64(s, e) + df64(q3, 0.f);
}
GL df64 sqrt(df64 a) {
    if (!(a.w[0] > 0.f)) return a.w[0] == 0.f ? df64(0.f) : df64(NAN, NAN);
    float x = 1.f / sqrtf(a.w[0]), ax = a.w[0] * x, s, e;
    two_sum(ax, (a - df64(ax) * df64(ax)).w[0] * (x * 0.5f), s, e);
    df64 y(s, e);
    return y + df64((a - y * y).w[0] * (0.5f / y.w[0]));
}

// ---------------------------------------------------------------- qf128
struct qf128 {
    float w[4];
    GL qf128() {}
    GL qf128(float a, float b, float c, float d) { w[0] = a; w[1] = b; w[2] = c; w[3] = d; }
    GL qf128(float x) { w[0] = x; w[1] = w[2] = w[3] = 0.f; }
    GL qf128(double x) {
        w[0] = (float)x; double r = x - (double)w[0];
        w[1] = (float)r; r -= (double)w[1];
        w[2] = (float)r; w[3] = 0.f;
    }
    GL qf128(int x) : qf128((double)x) {}
    GL qf128(u32 x) : qf128((double)x) {}
    GL qf128(i64 x);
    GL qf128(u64 x);
};
GL qf128 qf_renorm(float c0, float c1, float c2, float c3, float c4) {
    float u, v, e, s0, s1, s2;
    quick_two_sum(c3, c4, u, c4); quick_two_sum(c2, u, u, c3);
    quick_two_sum(c1, u, u, c2); quick_two_sum(c0, u, u, e);
    two_sum(u, e, s0, v); two_sum(v, c2, s1, e); two_sum(e, c3, s2, v);
    return qf128(s0, s1, s2, v + c4);
}
GL qf128 operator-(qf128 a) { return qf128(-a.w[0], -a.w[1], -a.w[2], -a.w[3]); }
GL qf128 operator+(qf128 a, qf128 b) {
    float s0, s1, s2, s3, t0, t1, t2, t3, x, y;
    two_sum(a.w[0], b.w[0], s0, t0); two_sum(a.w[1], b.w[1], s1, t1);
    two_sum(a.w[2], b.w[2], s2, t2); two_sum(a.w[3], b.w[3], s3, t3);
    two_sum(s1, t0, x, y); s1 = x; t0 = y;
    three_sum(s2, t0, t1); three_sum2(s3, t0, t2);
    return qf_renorm(s0, s1, s2, s3, t0 + t1 + t3);
}
GL qf128 operator-(qf128 a, qf128 b) { return a + (-b); }
GL qf128 operator*(qf128 a, qf128 b) {
    float p0, p1, p2, p3, p4, p5, q0, q1, q2, q3, q4, q5, s0, t0, s1, t1, x, y;
    two_prod(a.w[0], b.w[0], p0, q0);
    two_prod(a.w[0], b.w[1], p1, q1); two_prod(a.w[1], b.w[0], p2, q2);
    two_prod(a.w[0], b.w[2], p3, q3); two_prod(a.w[1], b.w[1], p4, q4); two_prod(a.w[2], b.w[0], p5, q5);
    three_sum(p1, p2, q0); three_sum(p2, q1, q2); three_sum(p3, p4, p5);
    two_sum(p2, p3, s0, t0); two_sum(q1, p4, s1, t1);
    float s2 = q2 + p5;
    two_sum(s1, t0, x, y); s1 = x; s2 = s2 + (y + t1);
    s1 = s1 + (a.w[0] * b.w[3] + a.w[1] * b.w[2] + a.w[2] * b.w[1] + a.w[3] * b.w[0] + q0 + q3 + q4 + q5);
    return qf_renorm(p0, p1, s0, s1, s2);
}
GL qf128 mul_word(qf128 a, float b) {
    float p0, q0, p1, q1, p2, q2, e, s2;
    two_prod(a.w[0], b, p0, q0); two_prod(a.w[1], b, p1, q1); two_prod(a.w[2], b, p2, q2);
    float p3 = a.w[3] * b;
    two_sum(q0, p1, e, s2);
    three_sum(s2, q1, p2); three_sum2(q1, q2, p3);
    return qf_renorm(p0, e, s2, q1, q2 + p2);
}
GL qf128 operator/(qf128 a, qf128 b) {
    float b0 = b.w[0], q[5];
    qf128 r = a;
    for (int k = 0; k < 4; k++) { q[k] = r.w[0] / b0; r = r - mul_word(b, q[k]); }
    q[4] = r.w[0] / b0;
    return qf_renorm(q[0], q[1], q[2], q[3], q[4]);
}
GL qf128 sqrt(qf128 a) {
    if (!(a.w[0] > 0.f)) return a.w[0] == 0.f ? qf128(0.f) : qf128(NAN, NAN, NAN, NAN);
    qf128 h = mul_word(a, 0.5f), r(1.f / sqrtf(a.w[0]));
    for (int k = 0; k < 3; k++) r = r + r * (qf128(0.5f) - h * (r * r));
    return a * r;
}

// ---------------------------------------------------------------- the same names for every real type
GL float hi(float x) { return x; }
GL double hi(double x) { return x; }
GL float hi(df64 x) { return x.w[0]; }
GL float hi(qf128 x) { return x.w[0]; }
GL double to_double(float x) { return x; }
GL double to_double(double x) { return x; }
GL double to_double(df64 x) { return (double)x.w[0] + (double)x.w[1]; }
GL double to_double(qf128 x) { return (double)x.w[0] + ((double)x.w[1] + (double)x.w[2]); }

template <class T> struct gl_eps;
template <> struct gl_eps<df64> { static constexpr float v = 3.5527137e-15f; };
template <> struct gl_eps<qf128> { static constexpr float v = 1.2621775e-29f; };

// 64-bit integers, exactly up to the type's own precision
GL df64::df64(u64 x) { *this = df64((double)(u32)(x >> 32) * 4294967296.0) + df64((double)(u32)x); }
GL qf128::qf128(u64 x) { *this = qf128((double)(u32)(x >> 32) * 4294967296.0) + qf128((double)(u32)x); }
GL df64::df64(i64 x) { *this = x < 0 ? -df64((u64)0 - (u64)x) : df64((u64)x); }
GL qf128::qf128(i64 x) { *this = x < 0 ? -qf128((u64)0 - (u64)x) : qf128((u64)x); }

// num/den to full precision. Write ratio(1, 10), not 0.1: the literal 0.1 is only good to 1e-17.
template <class T> GL T gl_ratio(i64 a, i64 b) { return T(a) / T(b); }

#define GL_MIXED(T)                                                                                     \
    template <class S> GL T operator+(T a, S b) { return a + T(b); }                                     \
    template <class S> GL T operator+(S a, T b) { return T(a) + b; }                                     \
    template <class S> GL T operator-(T a, S b) { return a - T(b); }                                     \
    template <class S> GL T operator-(S a, T b) { return T(a) - b; }                                     \
    template <class S> GL T operator*(T a, S b) { return a * T(b); }                                     \
    template <class S> GL T operator*(S a, T b) { return T(a) * b; }                                     \
    template <class S> GL T operator/(T a, S b) { return a / T(b); }                                     \
    template <class S> GL T operator/(S a, T b) { return T(a) / b; }                                     \
    template <class S> GL T &operator+=(T &a, S b) { a = a + T(b); return a; }                           \
    template <class S> GL T &operator-=(T &a, S b) { a = a - T(b); return a; }                           \
    template <class S> GL T &operator*=(T &a, S b) { a = a * T(b); return a; }                           \
    template <class S> GL T &operator/=(T &a, S b) { a = a / T(b); return a; }                           \
    GL bool operator<(T a, T b) { return hi(a - b) < 0.f; }                                              \
    GL bool operator>(T a, T b) { return hi(a - b) > 0.f; }                                              \
    GL bool operator<=(T a, T b) { return hi(a - b) <= 0.f; }                                            \
    GL bool operator>=(T a, T b) { return hi(a - b) >= 0.f; }                                            \
    GL bool operator==(T a, T b) { return hi(a - b) == 0.f; }                                            \
    GL bool operator!=(T a, T b) { return !(a == b); }                                                   \
    template <class S> GL bool operator<(T a, S b) { return a < T(b); }                                  \
    template <class S> GL bool operator>(T a, S b) { return a > T(b); }                                  \
    template <class S> GL bool operator<=(T a, S b) { return a <= T(b); }                                \
    template <class S> GL bool operator>=(T a, S b) { return a >= T(b); }                                \
    template <class S> GL bool operator==(T a, S b) { return a == T(b); }                                \
    template <class S> GL bool operator!=(T a, S b) { return !(a == T(b)); }                             \
    GL T abs(T a) { return a.w[0] < 0.f ? -a : a; }                                                      \
    GL T fabs(T a) { return abs(a); }
GL_MIXED(df64)
GL_MIXED(qf128)

GL df64 gl_pio2(df64) { return df64(1.57079637050628662109375f, -4.37113900018624283e-8f); }
GL df64 gl_ln2(df64) { return df64(0.693147182464599609375f, -1.90465429995776804525e-9f); }
// four words, from pi/2 and ln 2 to 40 digits
GL qf128 gl_pio2(qf128) { return qf128(GL_PIO2_WORDS); }
GL qf128 gl_ln2(qf128) { return qf128(GL_LN2_WORDS); }

// sin and cos together: x = k pi/2 + r, then the Taylor series of both. NaN for |x| above ~1.5e6.
template <class T> GL void gl_sin_cos(T x, T &so, T &co) {
    float kf = roundf(hi(x) / 1.5707964f);
    if (!(fabsf(kf) < 1e6f)) { so = co = T(NAN); return; }
    T r = x - T(kf) * gl_pio2(x), r2 = r * r, s = r, c(1.f), ts = r, tc(1.f);
    for (int n = 1; n < 30; n++) {
        float m = 2.f * n;
        tc = -(tc * r2) / T((m - 1.f) * m);
        ts = -(ts * r2) / T(m * (m + 1.f));
        c = c + tc; s = s + ts;
        if (fabsf(hi(tc)) <= gl_eps<T>::v * 1e-2f) break;
    }
    switch ((((int)kf % 4) + 4) % 4) {
        case 0: so = s; co = c; break;
        case 1: so = c; co = -s; break;
        case 2: so = -s; co = -c; break;
        default: so = -c; co = s;
    }
}
template <class T> GL T gl_exp(T x) {
    float a = hi(x);
    if (a < -87.f) return T(0.f);
    if (a > 87.f) return T(INFINITY);
    if (a != a) return T(NAN);
    float m = roundf(a / 0.6931472f);
    T r = x - T(m) * gl_ln2(x), s(1.f), t(1.f);
    for (int n = 1; n < 40; n++) {
        t = t * r / T((float)n); s = s + t;
        if (fabsf(hi(t)) <= gl_eps<T>::v * 1e-2f) break;
    }
    return s * T(ldexpf(1.f, (int)m));
}
template <class T> GL T gl_log(T x) {
    float a = hi(x);
    if (!(a > 0.f)) return a == 0.f ? T(-INFINITY) : T(NAN);
    T y(logf(a));
    for (int k = 0; k < 2; k++) { T e = gl_exp(y); y = y + T(2.f) * (x - e) / (x + e); }
    return y;
}
#define GL_FUNCS(T)                                                                                     \
    GL void sincos(T x, T *s, T *c) { gl_sin_cos(x, *s, *c); }                                           \
    GL T sin(T x) { T s, c; gl_sin_cos(x, s, c); return s; }                                             \
    GL T cos(T x) { T s, c; gl_sin_cos(x, s, c); return c; }                                             \
    GL T exp(T x) { return gl_exp(x); }                                                                  \
    GL T log(T x) { return gl_log(x); }
GL_FUNCS(df64)
GL_FUNCS(qf128)

// Counter-based random numbers (splitmix64): the same (seed, i) gives the same numbers on any run.
struct Rng {
    u64 s;
    GL static u64 mix(u64 z) {
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull; z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31);
    }
    GL Rng(u64 seed, u64 i) { s = mix(mix(seed + 0x9e3779b97f4a7c15ull) ^ (i * 0xd1342543de82ef95ull + 1)); }
    GL u64 bits() { s += 0x9e3779b97f4a7c15ull; return mix(s); }
    GL float uniformf() { return (float)(bits() >> 40) * 5.9604644775390625e-8f; }      // [0, 1), 24 bits
    GL double uniform() { return (double)(bits() >> 11) * 1.1102230246251565e-16; }     // [0, 1), 53 bits
    GL u32 below(u32 n) { return (u32)(((bits() >> 32) * (u64)n) >> 32); }              // 0 .. n-1
    GL float normalf() {
        float u = 1.f - uniformf(), v = uniformf();
        return sqrtf(-2.f * logf(u)) * cosf(6.2831853f * v);
    }
};
