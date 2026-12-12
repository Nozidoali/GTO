#include "pcdc.hpp"
#include <array>

namespace gto {

namespace {

// alpha, m and e of one axis (-1)^e prod_i a_i^alpha_i prod_j c_j^m_j of a Pair
struct Term {
    uint64_t alpha, m;
    int e;
};

// The phases of one block on every value of the rho bits, as exponents of w = exp(i pi/4), or with free angles as angles.
struct Phases {
    bool free = false;
    std::vector<int> k;
    std::vector<Angle> a;
};

// Two blocks after symplectic reduction. Every axis is (-1)^e prod_i a_i^alpha_i prod_j c_j^m_j, where a_i of U
// anticommutes only with a_i of V and the c_j generate the center.
struct Pair {
    std::array<std::vector<Angle>, 2> angles;
    std::array<std::vector<Term>, 2> terms;
    int rho = 0;
    std::vector<int> bits;   // the generators of the center that some axis depends on

    Pair(const Rotations& U, const Rotations& V) {
        std::array<std::vector<Pauli>, 2> rest;   // what is left of every axis
        std::array<std::vector<uint64_t>, 2> alpha;
        for (const Rotation& r : U) {
            angles[0].push_back(r.a);
            rest[0].push_back(r.p);
        }
        for (const Rotation& r : V) {
            angles[1].push_back(r.a);
            rest[1].push_back(r.p);
        }
        alpha[0].assign(U.size(), 0);
        alpha[1].assign(V.size(), 0);

        // An anticommuting pair is multiplied into the other axes until they all commute with it.
        while (true) {
            int found = -1, other = -1;
            for (size_t i = 0; i < rest[0].size() && found < 0; ++i)
                for (size_t j = 0; j < rest[1].size(); ++j)
                    if (!commutes(rest[0][i], rest[1][j])) {
                        found = (int)i;
                        other = (int)j;
                        break;
                    }
            if (found < 0) break;

            const Pauli a = rest[0][found], b = rest[1][other];
            const uint64_t bit = 1ull << rho++;
            for (size_t i = 0; i < rest[0].size(); ++i)
                if (!commutes(rest[0][i], b)) {
                    rest[0][i] = mul(rest[0][i], a);
                    alpha[0][i] ^= bit;
                }
            for (size_t i = 0; i < rest[1].size(); ++i)
                if (!commutes(rest[1][i], a)) {
                    rest[1][i] = mul(rest[1][i], b);
                    alpha[1][i] ^= bit;
                }
        }

        // What is left of every axis is central, and is written over the generators of the center.
        Generators center(U[0].p.n);
        uint64_t used = 0;
        for (int side : {0, 1})
            for (size_t i = 0; i < rest[side].size(); ++i) {
                const auto [mask, minus] = center.express(rest[side][i]);
                terms[side].push_back({alpha[side][i], mask, (int)minus});
                used |= mask;
            }
        for (int j = 0; j < center.size(); ++j)
            if (used >> j & 1) bits.push_back(j);
    }

    // The phases of one block on every value of the rho bits in the sector lam.
    Phases phases(int side, uint64_t lam) const {
        Phases out;
        const size_t size = (size_t)1 << rho;
        for (const Angle& k : angles[side]) out.free |= !k.free.empty();

        if (!out.free) {
            out.k.assign(size, 0);
            for (size_t t = 0; t < terms[side].size(); ++t) {
                const int k = angles[side][t].k;
                if (k == 0) continue;
                const Term& term = terms[side][t];
                const int sign = (term.e + popcount(term.m & lam)) & 1;
                for (size_t z = 0; z < size; ++z) out.k[z] += k * ((popcount(term.alpha & z) & 1) ^ sign);
            }
            for (int& v : out.k) v = mod8(v);
            return out;
        }

        out.a.assign(size, Angle{});
        for (size_t t = 0; t < terms[side].size(); ++t) {
            const Term& term = terms[side][t];
            const int sign = (term.e + popcount(term.m & lam)) & 1;
            for (size_t z = 0; z < size; ++z)
                if ((popcount(term.alpha & z) + sign) & 1) out.a[z] = add(out.a[z], angles[side][t]);
        }
        return out;
    }
};

// The Walsh transform over Z[w] with w^4 = -1 of the four powers of w held per direction, in place.
void walsh(std::vector<std::array<int64_t, 4>>& c) {
    for (size_t h = 1; h < c.size(); h *= 2)
        for (size_t start = 0; start < c.size(); start += 2 * h)
            for (size_t i = start; i < start + h; ++i)
                for (int p = 0; p < 4; ++p) {
                    const int64_t u = c[i][p], v = c[i + h][p];
                    c[i][p] = u + v;
                    c[i + h][p] = u - v;
                }
}

std::array<int64_t, 4> power(int k) {
    std::array<int64_t, 4> w{0, 0, 0, 0};
    w[k % 4] = k >= 4 ? -1 : 1;
    return w;
}

bool any(const std::array<int64_t, 4>& w) { return w[0] || w[1] || w[2] || w[3]; }

// A basis of the span of the directions with a nonzero Walsh coefficient of w^g, exact in Z[w].
std::vector<uint64_t> walsh_span(const Phases& g) {
    const size_t size = g.free ? g.a.size() : g.k.size();
    std::vector<char> moving(size, 0);
    if (!g.free) {
        std::vector<std::array<int64_t, 4>> c(size);
        for (size_t z = 0; z < size; ++z) c[z] = power(g.k[z]);
        walsh(c);
        for (size_t s = 0; s < size; ++s) moving[s] = any(c[s]);
    } else {
        // one transform per monomial, the free part of an angle, since the transform is linear
        std::vector<std::vector<Free>> monomials;
        std::vector<int> of(size);
        for (size_t z = 0; z < size; ++z) {
            size_t i = 0;
            while (i < monomials.size() && !(monomials[i] == g.a[z].free)) ++i;
            if (i == monomials.size()) monomials.push_back(g.a[z].free);
            of[z] = (int)i;
        }
        std::vector<std::array<int64_t, 4>> c(size);
        for (size_t i = 0; i < monomials.size(); ++i) {
            for (size_t z = 0; z < size; ++z) c[z] = of[z] == (int)i ? power(mod8(g.a[z].k)) : std::array<int64_t, 4>{0, 0, 0, 0};
            walsh(c);
            for (size_t s = 0; s < size; ++s) moving[s] |= any(c[s]);
        }
    }

    std::vector<uint64_t> out;
    uint64_t pivots[64] = {};
    for (size_t s = 0; s < size; ++s) {
        if (!moving[s]) continue;
        uint64_t v = s;
        while (v) {
            const int lead = 63 - __builtin_clzll(v);
            if (!pivots[lead]) break;
            v ^= pivots[lead];
        }
        if (!v) continue;
        pivots[63 - __builtin_clzll(v)] = v;
        out.push_back(s);
    }
    return out;
}

// Whether the phases change along the direction s.
bool moves(const Phases& f, uint64_t s) {
    if (!f.free) {
        for (size_t z = 0; z < f.k.size(); ++z)
            if (f.k[z] != f.k[z ^ s]) return true;
        return false;
    }
    for (size_t z = 0; z < f.a.size(); ++z)
        if (f.a[z] != f.a[z ^ s]) return true;
    return false;
}

}   // namespace

Answer commute(const Rotations& U, const Rotations& V) {
    for (const Rotation& u : U)
        for (const Rotation& v : V)
            if (!commutes(u, v)) return {Verdict::NO, 0};
    return {Verdict::YES, 0};
}

Answer pcdc(const Rotations& U, const Rotations& V, int max_rho, int max_sectors) {
    if (commute(U, V).verdict == Verdict::YES) return {Verdict::YES, 0};

    const Pair pair(U, V);
    if (pair.rho > max_rho || pair.bits.size() >= 62 || (int64_t)1 << pair.bits.size() > max_sectors)
        return {Verdict::UNKNOWN, pair.rho};

    for (uint64_t sector = 0; sector < (uint64_t)1 << pair.bits.size(); ++sector) {
        uint64_t lam = 0;
        for (size_t t = 0; t < pair.bits.size(); ++t)
            if (sector >> t & 1) lam |= 1ull << pair.bits[t];
        const Phases f = pair.phases(0, lam);
        const Phases g = pair.phases(1, lam);
        for (uint64_t s : walsh_span(g))
            if (moves(f, s)) return {Verdict::NO, pair.rho};
    }
    return {Verdict::YES, pair.rho};
}

Answer mcr(const Rotations& U, const Rotations& V, int max_rho, int max_sectors) {
    if (commute(U, V).verdict == Verdict::YES) return {Verdict::YES, 0};
    if (U.size() != 2 || V.size() != 2) return {Verdict::NO, 0};

    const Pauli &a = U[0].p, &b = U[1].p, &c = V[0].p, &d = V[1].p;
    if (a == b || !same_axis(mul(mul(a, b), c), d)) return {Verdict::NO, 0};
    return pcdc(U, V, max_rho, max_sectors);   // the pattern fixes the axes, and the angles decide
}

}   // namespace gto
