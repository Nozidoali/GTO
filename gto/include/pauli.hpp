#pragma once
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace gto {

using u128 = unsigned __int128;

constexpr int MAX_QUBITS = 64;   // a Pauli is two 64-bit masks

inline int popcount(uint64_t v) { return __builtin_popcountll(v); }

// i^r X^x Z^z on n qubits, with bit q of x and z on qubit q.
struct Pauli {
    int n = 0;
    uint64_t x = 0, z = 0;
    int r = 0;   // modulo 4
};

inline bool operator==(const Pauli& a, const Pauli& b) { return a.n == b.n && a.x == b.x && a.z == b.z && a.r == b.r; }
inline bool operator!=(const Pauli& a, const Pauli& b) { return !(a == b); }
inline bool commutes(const Pauli& a, const Pauli& b) { return (popcount((a.x & b.z) ^ (a.z & b.x)) & 1) == 0; }
inline bool same_axis(const Pauli& a, const Pauli& b) { return a.x == b.x && a.z == b.z; }
inline Pauli times_i(const Pauli& a, int k) { return {a.n, a.x, a.z, (a.r + k) & 3}; }
inline Pauli neg(const Pauli& a) { return times_i(a, 2); }
inline Pauli unsigned_(const Pauli& a) { return {a.n, a.x, a.z, popcount(a.x & a.z) & 3}; }
inline int phase(const Pauli& a) { return (a.r - popcount(a.x & a.z)) & 3; }   // d of the phase i^d in front of the letters
inline int sign(const Pauli& a) { return phase(a) == 0 ? 1 : -1; }
inline u128 bits(const Pauli& a) { return (u128)a.x | (u128)a.z << a.n; }   // one vector over F_2

// Z^z X^x' = (-1)^(z . x') X^x' Z^z
inline Pauli mul(const Pauli& a, const Pauli& b) {
    return {a.n, a.x ^ b.x, a.z ^ b.z, (a.r + b.r + 2 * popcount(a.z & b.x)) & 3};
}

// "-XIZ" is -X on qubit 0 and Z on qubit 2.
Pauli pauli_from(const std::string& letters);
std::string letters(const Pauli& p);

// R^dag P R for the Clifford rotation R = exp(-i k pi/8 Q), k even.
Pauli conj(const Pauli& p, const Pauli& q, int k);

// One free angle v times c in the rz angle k pi/4 + sum_j c_j v_j.
struct Free {
    double v;
    int c;
};

inline bool operator==(const Free& a, const Free& b) { return a.v == b.v && a.c == b.c; }

// The angle k pi/4 + sum_j c_j v_j over free angles v_j, with k modulo 8.
struct Angle {
    int k = 0;
    std::vector<Free> free;
};

inline bool operator==(const Angle& a, const Angle& b) { return a.k == b.k && a.free == b.free; }
inline bool operator!=(const Angle& a, const Angle& b) { return !(a == b); }
inline int mod8(int k) { return ((k % 8) + 8) % 8; }

Angle add(const Angle& a, const Angle& b);
Angle mul(const Angle& a, int m);
inline Angle neg(const Angle& a) { return mul(a, -1); }
inline Angle mod8(const Angle& a) { return {mod8(a.k), a.free}; }
inline bool nonzero(const Angle& a) { return a.k != 0 || !a.free.empty(); }

// The part that is not a Clifford and the Clifford rest, an even k.
std::pair<Angle, int> parts(const Angle& a);

// exp(-i angle pi/8 P), kept with sign + on P.
struct Rotation {
    Pauli p;
    Angle a;
};

inline bool operator==(const Rotation& a, const Rotation& b) { return a.p == b.p && a.a == b.a; }
inline bool commutes(const Rotation& a, const Rotation& b) { return commutes(a.p, b.p); }
inline bool is_t(const Rotation& r) { return !r.a.free.empty() || (r.a.k & 1); }   // not a Clifford

using Rotations = std::vector<Rotation>;   // in time order

Rotation rotation(const Pauli& p, const Angle& a);
inline Rotation rotation(const Pauli& p, int k) { return rotation(p, Angle{k, {}}); }
inline Rotation inverse(const Rotation& r) { return rotation(r.p, neg(r.a)); }

// The rotation that runs before the Clifford rotation and equals r running after it.
inline Rotation before(const Rotation& r, const Rotation& clifford) { return rotation(conj(r.p, clifford.p, clifford.a.k), r.a); }

int t_count(const Rotations& rotations);

// Commuting rotations as those that are not Cliffords and the Clifford rotations.
std::pair<Rotations, Rotations> split(const Rotations& rotations);

// A Clifford C as the map from P to C^dag P C, kept as the images of every X_q and Z_q.
struct Clifford {
    int n;
    Rotations rotations;
    std::vector<Pauli> x, z;   // C^dag X_q C and C^dag Z_q C

    explicit Clifford(int n);
    Pauli image(const Pauli& p) const;
    void append(const Rotation& r);
    Rotation apply(const Rotation& r) const { return rotation(image(r.p), r.a); }
};

// The rotations that are not Cliffords, moved in front of the Clifford rotations, which follow them.
std::pair<Rotations, Rotations> t_first(int n, const Rotations& rotations);

// Every rotation merged into the latest earlier rotation about its axis when every rotation between commutes with it.
Rotations folded(const Rotations& rotations);

// Generators of a group of commuting Paulis, which write every Pauli of the group as a signed product.
struct Generators {
    int n;
    std::vector<Pauli> paulis;
    u128 vec[2 * MAX_QUBITS];        // [leading bit] reduced vector
    uint64_t combo[2 * MAX_QUBITS];  // [leading bit] the generators it is the sum of
    bool has[2 * MAX_QUBITS] = {};

    explicit Generators(int n) : n(n) {}
    int size() const { return (int)paulis.size(); }
    Pauli product(uint64_t mask) const;

    // The generators whose product is p or -p, as a mask, and whether it is -p.
    std::pair<uint64_t, bool> express(const Pauli& p);
};

}   // namespace gto
