#include "pauli.hpp"
#include <algorithm>
#include <optional>
#include <stdexcept>

namespace gto {

namespace {

int highest(u128 v) {
    const uint64_t hi = (uint64_t)(v >> 64);
    return hi ? 127 - __builtin_clzll(hi) : 63 - __builtin_clzll((uint64_t)v);
}

// The terms sorted by v, without zero c.
std::vector<Free> sorted_terms(std::vector<Free> free) {
    free.erase(std::remove_if(free.begin(), free.end(), [](const Free& f) { return f.c == 0; }), free.end());
    std::sort(free.begin(), free.end(), [](const Free& a, const Free& b) { return a.v < b.v || (a.v == b.v && a.c < b.c); });
    return free;
}

}   // namespace

Pauli pauli_from(const std::string& letters) {
    const size_t start = letters.find_first_not_of("+-");
    const std::string body = start == std::string::npos ? "" : letters.substr(start);
    if (body.size() > MAX_QUBITS) throw std::invalid_argument("a Pauli has at most 64 qubits");

    Pauli p;
    p.n = (int)body.size();
    for (int q = 0; q < p.n; ++q) {
        if (body[q] == 'X' || body[q] == 'Y') p.x |= 1ull << q;
        if (body[q] == 'Z' || body[q] == 'Y') p.z |= 1ull << q;
    }
    p.r = (popcount(p.x & p.z) + 2 * (!letters.empty() && letters[0] == '-')) & 3;   // Y = i X Z
    return p;
}

std::string letters(const Pauli& p) {
    std::string out(p.n, 'I');
    for (int q = 0; q < p.n; ++q) out[q] = "IXZY"[(p.x >> q & 1) | (p.z >> q & 1) << 1];
    return out;
}

Pauli conj(const Pauli& p, const Pauli& q, int k) {
    k = mod8(k);
    if (k == 0 || commutes(p, q)) return p;
    if (k == 4) return neg(p);
    return times_i(mul(p, q), k == 2 ? 3 : 1);   // -i PQ for k = 2 and +i PQ for k = 6
}

Angle add(const Angle& a, const Angle& b) {
    std::vector<Free> free = a.free;
    for (const Free& f : b.free) {
        auto it = std::find_if(free.begin(), free.end(), [&](const Free& g) { return g.v == f.v; });
        if (it == free.end()) free.push_back(f);
        else it->c += f.c;
    }
    return {mod8(a.k + b.k), sorted_terms(std::move(free))};
}

Angle mul(const Angle& a, int m) {
    std::vector<Free> free = a.free;
    for (Free& f : free) f.c *= m;
    return {mod8(a.k * m), sorted_terms(std::move(free))};
}

std::pair<Angle, int> parts(const Angle& a) {
    const int k = a.free.empty() ? mod8(a.k) : a.k;
    const int t = k % 2 == 0 ? 0 : k == 7 ? 7 : 1;
    if (a.free.empty()) return {Angle{a.k - (k - t), {}}, k - t};
    return {add(a, Angle{-(k - t), {}}), k - t};
}

Rotation rotation(const Pauli& p, const Angle& a) {
    return {unsigned_(p), mod8(mul(a, sign(p)))};
}

int t_count(const Rotations& rotations) {
    int count = 0;
    for (const Rotation& r : rotations) count += is_t(r);
    return count;
}

std::pair<Rotations, Rotations> split(const Rotations& rotations) {
    Rotations ts, cliffords;
    for (const Rotation& r : rotations) {
        const auto [t, k] = parts(r.a);
        if (nonzero(t)) ts.push_back(rotation(r.p, t));
        if (k) cliffords.push_back(rotation(r.p, k));
    }
    return {ts, cliffords};
}

Clifford::Clifford(int n) : n(n) {
    for (int q = 0; q < n; ++q) {
        x.push_back({n, 1ull << q, 0, 0});
        z.push_back({n, 0, 1ull << q, 0});
    }
}

Pauli Clifford::image(const Pauli& p) const {
    Pauli out{n, 0, 0, p.r & 3};
    for (int q = 0; q < n; ++q) {
        if (p.x >> q & 1) out = mul(out, x[q]);
        if (p.z >> q & 1) out = mul(out, z[q]);
    }
    return out;
}

// Appends R after C: only the images of the generators that anticommute with its axis change.
void Clifford::append(const Rotation& r) {
    std::vector<std::pair<int, Pauli>> xs, zs;
    for (int q = 0; q < n; ++q)
        if (r.p.z >> q & 1) xs.push_back({q, image(conj({n, 1ull << q, 0, 0}, r.p, r.a.k))});
    for (int q = 0; q < n; ++q)
        if (r.p.x >> q & 1) zs.push_back({q, image(conj({n, 0, 1ull << q, 0}, r.p, r.a.k))});
    for (const auto& [q, p] : xs) x[q] = p;
    for (const auto& [q, p] : zs) z[q] = p;
    rotations.push_back(r);
}

std::pair<Rotations, Rotations> t_first(int n, const Rotations& rotations) {
    Clifford cliffords(n);   // the Clifford rotations seen so far
    Rotations ts;
    for (const Rotation& r : rotations) {
        const auto [t, k] = parts(r.a);
        if (nonzero(t)) ts.push_back(cliffords.apply(rotation(r.p, t)));
        if (k) cliffords.append(rotation(r.p, k));
    }
    return {ts, cliffords.rotations};
}

Rotations folded(const Rotations& rotations) {
    std::vector<std::optional<Rotation>> out;   // empty where two rotations cancelled
    for (const Rotation& r : rotations) {
        bool placed = false;
        for (int i = (int)out.size() - 1; i >= 0; --i) {
            if (!out[i]) continue;
            const Rotation& q = *out[i];
            if (same_axis(q.p, r.p)) {
                Rotation merged = rotation(q.p, add(q.a, r.a));
                if (nonzero(merged.a)) out[i] = std::move(merged);
                else out[i].reset();
                placed = true;
                break;
            }
            if (!commutes(q, r)) break;
        }
        if (!placed) out.push_back(r);
    }

    Rotations kept;
    for (auto& r : out)
        if (r) kept.push_back(std::move(*r));
    return kept;
}

Pauli Generators::product(uint64_t mask) const {
    Pauli prod{n, 0, 0, 0};
    for (int j = 0; j < size(); ++j)
        if (mask >> j & 1) prod = mul(prod, paulis[j]);
    return prod;
}

std::pair<uint64_t, bool> Generators::express(const Pauli& p) {
    u128 v = bits(p);
    uint64_t c = 0;
    while (v) {
        const int lead = highest(v);
        if (!has[lead]) break;
        v ^= vec[lead];
        c ^= combo[lead];
    }
    if (v) {
        const uint64_t mask = 1ull << size();
        const int lead = highest(v);
        has[lead] = true;
        vec[lead] = v;
        combo[lead] = c ^ mask;
        paulis.push_back(p);
        return {mask, false};
    }
    return {c, p != product(c)};
}

}   // namespace gto
