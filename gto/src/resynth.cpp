#include "resynth.hpp"
#include <algorithm>
#include <future>
#include <map>
#include <numeric>
#include <optional>
#include <unordered_map>

namespace gto {

namespace {

constexpr int CANDIDATES = 3;      // choices of z that TOHPE tries for one kernel vector y
constexpr int64_t WORK = 200000;   // pairs of parities that the FastTODD steps of one block try at most

int words(int bits) { return (bits + 63) / 64; }
bool get(const uint64_t* v, int i) { return v[i >> 6] >> (i & 63) & 1; }
void set(uint64_t* v, int i) { v[i >> 6] |= 1ull << (i & 63); }

int highest(const uint64_t* v, int w) {
    for (int i = w - 1; i >= 0; --i)
        if (v[i]) return i * 64 + 63 - __builtin_clzll(v[i]);
    return -1;
}

// A reduced basis of bit vectors, each with a label holding the combination of inputs it is the sum of.
struct Basis {
    int w, lw;
    std::vector<int> slot;   // [leading bit] vector, or -1
    std::vector<int> leads;
    std::vector<uint64_t> vecs, labs;   // [vector][word]

    Basis(int bits, int lw) : w(words(bits)), lw(lw), slot(std::max(bits, 1), -1) {}
    int size() const { return (int)leads.size(); }

    // The vector reduced by the basis, and the labels it was reduced by added to lab.
    void reduce(uint64_t* v, uint64_t* lab) const {
        while (true) {
            const int lead = highest(v, w);
            if (lead < 0 || slot[lead] < 0) return;
            const uint64_t* u = &vecs[(size_t)slot[lead] * w];
            const uint64_t* l = &labs[(size_t)slot[lead] * lw];
            for (int i = 0; i < w; ++i) v[i] ^= u[i];
            for (int i = 0; i < lw; ++i) lab[i] ^= l[i];
        }
    }

    // A nonzero vector that reduce left, with its labels.
    void insert(const uint64_t* v, const uint64_t* lab) {
        const int lead = highest(v, w);
        slot[lead] = size();
        leads.push_back(lead);
        vecs.insert(vecs.end(), v, v + w);
        labs.insert(labs.end(), lab, lab + lw);
    }

    // Drops the vectors inserted after the first n.
    void truncate(int n) {
        for (int i = n; i < size(); ++i) slot[leads[i]] = -1;
        leads.resize(n);
        vecs.resize((size_t)n * w);
        labs.resize((size_t)n * lw);
    }
};

uint64_t mix(uint64_t h) {
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdull;
    h ^= h >> 33;
    h *= 0xc4ceb9fe1a85ec53ull;
    return h ^ (h >> 33);
}

// Counts of 64-bit keys in the order they first appear.
struct Tally {
    std::vector<uint64_t> keys;
    std::vector<int> counts;
    std::vector<int> slots;   // open addressing, the key index plus 1 or 0 when empty

    explicit Tally(size_t n = 16) {
        size_t cap = 16;
        while (cap < 2 * n) cap *= 2;
        slots.assign(cap, 0);
    }

    int& operator[](uint64_t key) {
        if (2 * (keys.size() + 1) > slots.size()) grow();
        const size_t mask = slots.size() - 1;
        size_t s = mix(key) & mask;
        while (slots[s] && keys[slots[s] - 1] != key) s = (s + 1) & mask;
        if (!slots[s]) {
            keys.push_back(key);
            counts.push_back(0);
            slots[s] = (int)keys.size();
        }
        return counts[slots[s] - 1];
    }

    void grow() {
        slots.assign(slots.size() * 2, 0);
        const size_t mask = slots.size() - 1;
        for (size_t i = 0; i < keys.size(); ++i) {
            size_t s = mix(keys[i]) & mask;
            while (slots[s]) s = (s + 1) & mask;
            slots[s] = (int)i + 1;
        }
    }
};

// Equal parities cancel in pairs, and the zero parity is dropped, in the order the parities first appear.
std::vector<uint64_t> cancelled(const std::vector<uint64_t>& table) {
    Tally count(table.size());
    for (uint64_t a : table) count[a] += 1;
    std::vector<uint64_t> out;
    for (size_t i = 0; i < count.keys.size(); ++i)
        if (count.keys[i] && count.counts[i] % 2) out.push_back(count.keys[i]);
    return out;
}

// TOHPE on the kernel vector y: the candidates z that make the most parities of y coincide with others or vanish.
std::optional<std::vector<uint64_t>> try_kernel(const std::vector<uint64_t>& table, const uint64_t* y) {
    const int m = (int)table.size();
    std::vector<uint64_t> inside, outside;
    for (int l = 0; l < m; ++l) (get(y, l) ? inside : outside).push_back(table[l]);

    Tally score(inside.size() * (outside.size() + 1));
    for (uint64_t a : inside) score[a] += 1;
    for (uint64_t a : inside)
        for (uint64_t b : outside) score[a ^ b] += 2;

    // the highest scores, the first of equal ones first
    std::vector<int> top;
    for (int i = 0; i < (int)score.keys.size(); ++i) {
        int at = (int)top.size();
        while (at > 0 && score.counts[top[at - 1]] < score.counts[i]) --at;
        if (at < CANDIDATES) {
            top.insert(top.begin() + at, i);
            if ((int)top.size() > CANDIDATES) top.pop_back();
        }
    }

    for (int i : top) {
        const uint64_t z = score.keys[i];
        std::vector<uint64_t> next;
        for (uint64_t a : inside) next.push_back(a ^ z);
        next.insert(next.end(), outside.begin(), outside.end());
        if (inside.size() % 2) next.push_back(z);   // with |y| odd, z itself joins the table
        next = cancelled(next);
        if ((int)next.size() < m) return next;
    }
    return std::nullopt;
}

// The positions that the best TOHPE choice of z cancels, with the parities it saves, or none.
std::optional<std::pair<std::vector<int>, int>> try_reduction(const std::vector<uint64_t>& table, const uint64_t* y) {
    const int m = (int)table.size();
    const auto next = try_kernel(table, y);
    if (!next) return std::nullopt;

    Tally kept(next->size());
    for (uint64_t a : *next) kept[a] += 1;
    std::vector<int> members;
    for (int l = 0; l < m; ++l)
        if (get(y, l) || kept[table[l]] == 0) members.push_back(l);
    return std::make_pair(members, m - (int)next->size());
}

}   // namespace

std::vector<std::pair<std::vector<int>, int>> reducible(int r, const std::vector<uint64_t>& table) {
    const int m = (int)table.size();
    std::vector<int> two(r * r), three(r * r * r);   // the coordinates of x_i x_j and x_i x_j x_k, i < j < k, after the variables
    int bits2 = r;
    for (int i = 0; i < r; ++i)
        for (int j = i + 1; j < r; ++j) two[i * r + j] = bits2++;
    int bits3 = bits2;
    for (int i = 0; i < r; ++i)
        for (int j = i + 1; j < r; ++j)
            for (int k = j + 1; k < r; ++k) three[(i * r + j) * r + k] = bits3++;

    std::vector<std::pair<std::vector<int>, int>> out;
    for (int degree : {3, 2}) {
        Basis basis(degree == 3 ? bits3 : bits2, words(m));
        std::vector<uint64_t> v(basis.w), y(basis.lw);
        for (int l = 0; l < m; ++l) {
            std::fill(v.begin(), v.end(), 0);
            std::fill(y.begin(), y.end(), 0);
            std::vector<int> on;
            for (int i = 0; i < r; ++i)
                if (table[l] >> i & 1) on.push_back(i);
            for (size_t a = 0; a < on.size(); ++a) {
                set(v.data(), on[a]);
                for (size_t b = a + 1; b < on.size(); ++b) {
                    set(v.data(), two[on[a] * r + on[b]]);
                    for (size_t c = b + 1; degree == 3 && c < on.size(); ++c) set(v.data(), three[(on[a] * r + on[b]) * r + on[c]]);
                }
            }
            set(y.data(), l);

            basis.reduce(v.data(), y.data());
            if (highest(v.data(), basis.w) >= 0) {
                basis.insert(v.data(), y.data());
                continue;
            }
            if (degree == 3) {
                std::vector<int> members;
                for (int k = 0; k < m; ++k)
                    if (get(y.data(), k)) members.push_back(k);
                out.push_back({members, (int)members.size()});
            } else if (const auto step = try_reduction(table, y.data())) {
                out.push_back(*step);
            }
        }
    }
    return out;
}

namespace {

// One TOHPE step from the table A to A + z y^T that lowers the number of parities, or none. y is in the kernel of
// the rows of A and of their pairwise products, which keeps the signature tensor.
std::optional<std::vector<uint64_t>> tohpe_step(int r, const std::vector<uint64_t>& table) {
    const int m = (int)table.size();
    const int bits = r + r * (r - 1) / 2;
    std::vector<int> pair(r * r);   // [i * r + j] the lifted row of x_i x_j, i < j
    int at = r;
    for (int i = 0; i < r; ++i)
        for (int j = i + 1; j < r; ++j) pair[i * r + j] = at++;

    // every column of the lifted rows in turn, a kernel vector whenever it reduces to zero
    Basis basis(bits, words(m));
    std::vector<uint64_t> v(basis.w), y(basis.lw);
    for (int j = 0; j < m; ++j) {
        std::fill(v.begin(), v.end(), 0);
        std::fill(y.begin(), y.end(), 0);
        const uint64_t a = table[j];
        for (int i = 0; i < r; ++i) {
            if (!(a >> i & 1)) continue;
            set(v.data(), i);
            for (int k = i + 1; k < r; ++k)
                if (a >> k & 1) set(v.data(), pair[i * r + k]);
        }
        set(y.data(), j);

        basis.reduce(v.data(), y.data());
        if (highest(v.data(), basis.w) >= 0) {
            basis.insert(v.data(), y.data());
            continue;
        }
        auto out = try_kernel(table, y.data());
        if (out) return out;
    }
    return std::nullopt;
}

// One FastTODD step on a table where tohpe_step finds none, or none, within budget pairs. z is the sum of two
// parities of the table, and y a dependency of the lifted parities that holds exactly one of them.
std::optional<std::vector<uint64_t>> todd_step(int r, const std::vector<uint64_t>& table, int64_t& budget) {
    const int m = (int)table.size();
    const int bits = r + r * (r - 1) / 2;
    std::vector<int> pair(r * r);   // [a * r + b] the coordinate of x_a x_b in a lifted parity, after the variables
    int at = r;
    for (int a = r - 1; a >= 0; --a) {
        for (int b = 0; b < a; ++b) pair[a * r + b] = pair[b * r + a] = at + b;
        at += a;
    }

    Basis basis(bits, words(m));   // the independent lifted parities, labeled by the parities they combine
    std::vector<uint64_t> v(basis.w), y(basis.lw);
    auto lift = [&](uint64_t a) {
        std::fill(v.begin(), v.end(), 0);
        for (int j = 0; j < r; ++j) {
            if (!(a >> j & 1)) continue;
            set(v.data(), j);
            for (int k = 0; k < j; ++k)
                if (a >> k & 1) set(v.data(), pair[j * r + k]);
        }
    };
    for (int i = 0; i < m; ++i) {
        lift(table[i]);
        std::fill(y.begin(), y.end(), 0);
        set(y.data(), i);
        basis.reduce(v.data(), y.data());
        if (highest(v.data(), basis.w) >= 0) basis.insert(v.data(), y.data());
    }
    std::unordered_map<uint64_t, int> index;
    for (int i = 0; i < m; ++i) index[table[i]] = i;

    // The basis fully reduced with its labels, pivots in increasing order, so that no row holds the pivot of another.
    const int w = basis.w;
    const int lw = basis.lw;
    const int n = basis.size();
    std::vector<int> rows(n);
    std::iota(rows.begin(), rows.end(), 0);
    std::sort(rows.begin(), rows.end(), [&](int a, int b) { return basis.leads[a] < basis.leads[b]; });
    for (int a : rows)
        for (int b = 0; b < n; ++b) {
            if (b == a || !get(&basis.vecs[(size_t)b * w], basis.leads[a])) continue;
            for (int q = 0; q < w; ++q) basis.vecs[(size_t)b * w + q] ^= basis.vecs[(size_t)a * w + q];
            for (int q = 0; q < lw; ++q) basis.labs[(size_t)b * lw + q] ^= basis.labs[(size_t)a * lw + q];
        }

    // The vectors of z, the coordinate c of vector k reduced by its row when c is a pivot.
    std::vector<uint64_t> vecs((size_t)(r + 1) * w), labs((size_t)(r + 1) * lw);
    auto put = [&](int k, int c) {
        uint64_t* vk = &vecs[(size_t)k * w];
        vk[c >> 6] ^= 1ull << (c & 63);
        const int row = basis.slot[c];
        if (row < 0) return;
        uint64_t* yk = &labs[(size_t)k * lw];
        for (int q = 0; q < w; ++q) vk[q] ^= basis.vecs[(size_t)row * w + q];
        for (int q = 0; q < lw; ++q) yk[q] ^= basis.labs[(size_t)row * lw + q];
    };

    int best = 0;
    uint64_t best_z = 0;
    std::vector<uint64_t> best_y(lw);
    for (int i = 0; i < m; ++i)
        for (int j = i + 1; j < m; ++j) {
            if (--budget < 0) return std::nullopt;

            const uint64_t z = table[i] ^ table[j];
            std::fill(vecs.begin(), vecs.end(), 0);
            std::fill(labs.begin(), labs.end(), 0);
            for (int k = 0; k < r; ++k)
                for (uint64_t b = z & ~(1ull << k); b; b &= b - 1) put(k, pair[k * r + __builtin_ctzll(b)]);
            for (uint64_t hi = z; hi; hi &= hi - 1) {
                const int a = __builtin_ctzll(hi);
                put(r, a);
                for (uint64_t lo = z & ((1ull << a) - 1); lo; lo &= lo - 1) put(r, pair[a * r + __builtin_ctzll(lo)]);
            }

            // Every vector reduced by the earlier ones that remain, and a dependency y when it vanishes.
            for (int k = 0; k <= r; ++k) {
                uint64_t* vk = &vecs[(size_t)k * w];
                const uint64_t* yk = &labs[(size_t)k * lw];
                const int lead = highest(vk, w);
                if (lead >= 0) {
                    for (int l = k + 1; l <= r; ++l) {
                        uint64_t* vl = &vecs[(size_t)l * w];
                        if (!get(vl, lead)) continue;
                        uint64_t* yl = &labs[(size_t)l * lw];
                        for (int q = 0; q < w; ++q) vl[q] ^= vk[q];
                        for (int q = 0; q < lw; ++q) yl[q] ^= yk[q];
                    }
                    continue;
                }
                if (get(yk, i) == get(yk, j)) continue;

                // A parity of y that z maps onto a parity outside y cancels with it, and z joins when |y| is odd.
                int score = 0;
                int size = 0;
                for (int q = 0; q < lw; ++q)
                    for (uint64_t word = yk[q]; word; word &= word - 1) {
                        const int l = q * 64 + __builtin_ctzll(word);
                        ++size;
                        const auto o = index.find(table[l] ^ z);
                        if (o != index.end() && !get(yk, o->second)) score += 2;
                    }
                if (size % 2) score += index.count(z) ? 1 : -1;
                if (score > best) {
                    best = score;
                    best_z = z;
                    best_y.assign(yk, yk + lw);
                }
            }
        }

    if (!best) return std::nullopt;
    std::vector<uint64_t> next;
    int size = 0;
    for (int l = 0; l < m; ++l) {
        const bool in = get(best_y.data(), l);
        size += in;
        next.push_back(in ? table[l] ^ best_z : table[l]);
    }
    if (size % 2) next.push_back(best_z);
    return cancelled(next);
}

// The rank and the odd parities of a block to their reduced table, as a future that the first thread to ask fills.
std::map<std::vector<uint64_t>, std::shared_future<std::vector<uint64_t>>> cache;

// TOHPE steps while one is found, then a FastTODD step and TOHPE again, while one is found within WORK pairs.
std::vector<uint64_t> reduce_table(int r, const std::vector<uint64_t>& table) {
    std::vector<uint64_t> key{(uint64_t)r};
    key.insert(key.end(), table.begin(), table.end());

    std::promise<std::vector<uint64_t>> mine;
    std::shared_future<std::vector<uint64_t>> known;
    #pragma omp critical(gto_reduce)
    {
        const auto at = cache.find(key);
        if (at != cache.end()) known = at->second;
        else cache.emplace(key, mine.get_future().share());
    }
    if (known.valid()) return known.get();

    std::vector<uint64_t> reduced = table;
    int64_t budget = WORK;
    while (true) {
        for (auto step = tohpe_step(r, reduced); step; step = tohpe_step(r, reduced)) reduced = *step;
        const auto step = todd_step(r, reduced, budget);
        if (!step) break;
        reduced = *step;
    }
    mine.set_value(reduced);
    return reduced;
}

using Coefficients = std::vector<std::pair<uint64_t, int>>;   // parity over the generators to its coefficient mod 8, in order

// A block as the phase polynomial sum_a coefficients[a] (a . x) mod 8 over generators of its axes.
struct PhasePolynomial {
    Generators generators;
    std::vector<std::pair<uint64_t, Angle>> coefficients;   // in the order the parities first appear

    explicit PhasePolynomial(const Rotations& block);
    int rank() const { return generators.size(); }
    bool free() const;
    std::vector<uint64_t> odd() const;   // the parities with an odd coefficient, one T rotation each
    Rotations rotations() const;
    Rotations rotations(const Coefficients& out) const;
};

PhasePolynomial::PhasePolynomial(const Rotations& block) : generators(block.empty() ? 0 : block[0].p.n) {
    std::vector<std::pair<uint64_t, Angle>> sums;
    std::unordered_map<uint64_t, int> at;
    for (const Rotation& r : block) {
        const auto [mask, minus] = generators.express(r.p);
        auto it = at.find(mask);
        if (it == at.end()) {
            it = at.emplace(mask, (int)sums.size()).first;
            sums.push_back({mask, Angle{}});
        }
        Angle& k = sums[it->second].second;
        k = add(k, minus ? neg(r.a) : r.a);   // a rotation about -Q is the inverse one about Q
    }
    for (auto& [a, k] : sums)
        if (a && nonzero(k)) coefficients.push_back({a, k});
}

bool PhasePolynomial::free() const {
    for (const auto& [a, k] : coefficients)
        if (!k.free.empty()) return true;
    return false;
}

std::vector<uint64_t> PhasePolynomial::odd() const {
    std::vector<uint64_t> out;
    for (const auto& [a, k] : coefficients)
        if (!k.free.empty() || k.k % 2) out.push_back(a);
    return out;
}

Rotations PhasePolynomial::rotations() const {
    Rotations out;
    for (const auto& [a, k] : coefficients) out.push_back(rotation(generators.product(a), k));
    return out;
}

Rotations PhasePolynomial::rotations(const Coefficients& out) const {
    Rotations rots;
    for (const auto& [a, k] : out)
        if (mod8(k)) rots.push_back(rotation(generators.product(a), k));
    return rots;
}

// The coefficients of the reduced table with the Clifford phase that makes it equal to the polynomial, or none.
// Since a . x = sum x_a - 2 sum x_a x_b + 4 sum x_a x_b x_c mod 8, the difference is a Clifford phase exactly when
// every count d_a, d_ab, d_abc changes by an even number, and a d_ab of 2 mod 4 leaves 2 x_a + 2 x_b - 2 (x_a xor x_b).
std::optional<Coefficients> correct(const PhasePolynomial& poly, const std::vector<uint64_t>& table) {
    Tally diff;
    for (uint64_t a : poly.odd()) diff[a] += 1;
    for (uint64_t a : table) diff[a] -= 1;

    std::vector<int> lin_at(64, -1), quad_at(64 * 64, -1);   // [j] and [j * 64 + l] the entry of lin and quad
    std::vector<std::pair<int, int>> lin, quad;   // key and count, in the order the keys first appear
    std::unordered_map<int, int> cube;
    for (size_t i = 0; i < diff.keys.size(); ++i) {
        const int sign = diff.counts[i];
        if (!sign) continue;
        const uint64_t a = diff.keys[i];
        std::vector<int> bits;
        for (int j = 0; j < 64; ++j)
            if (a >> j & 1) bits.push_back(j);
        for (size_t p = 0; p < bits.size(); ++p) {
            const int j = bits[p];
            if (lin_at[j] < 0) {
                lin_at[j] = (int)lin.size();
                lin.push_back({j, 0});
            }
            lin[lin_at[j]].second += sign;
            for (size_t q = p + 1; q < bits.size(); ++q) {
                const int l = bits[q];
                if (quad_at[j * 64 + l] < 0) {
                    quad_at[j * 64 + l] = (int)quad.size();
                    quad.push_back({j * 64 + l, 0});
                }
                quad[quad_at[j * 64 + l]].second += sign;
                for (size_t s = q + 1; s < bits.size(); ++s) cube[(j * 64 + l) * 64 + bits[s]] += sign;
            }
        }
    }
    for (const auto& [j, d] : lin)
        if (d % 2) return std::nullopt;
    for (const auto& [jl, d] : quad)
        if (d % 2) return std::nullopt;
    for (const auto& [jlm, d] : cube)
        if (d % 2) return std::nullopt;

    Tally out;
    for (const auto& [a, k] : poly.coefficients) out[a] += k.k - k.k % 2;   // every coefficient without its odd 1
    for (uint64_t a : table) out[a] += 1;
    for (const auto& [j, d] : lin) out[1ull << j] += d;
    for (const auto& [jl, d] : quad) {
        if (!(d % 4)) continue;
        const int j = jl / 64, l = jl % 64;
        out[1ull << j] += 2;
        out[1ull << l] += 2;
        out[1ull << j | 1ull << l] -= 2;
    }

    Coefficients coefficients;
    for (size_t i = 0; i < out.keys.size(); ++i)
        if (mod8(out.counts[i])) coefficients.push_back({out.keys[i], mod8(out.counts[i])});
    return coefficients;
}

// The coefficients of the block resynthesized, or none when the merged block is kept.
std::optional<Coefficients> reduced(const PhasePolynomial& poly, bool todd) {
    const std::vector<uint64_t> table = poly.odd();
    if (!todd || poly.free() || table.size() < 2) return std::nullopt;

    const std::vector<uint64_t> less = reduce_table(poly.rank(), table);
    if (less.size() == table.size()) return std::nullopt;

    const auto out = correct(poly, less);
    if (!out) return std::nullopt;
    int odd = 0;
    for (const auto& [a, k] : *out) odd += k % 2;
    if (odd >= (int)table.size()) return std::nullopt;
    return out;
}

}   // namespace

Rotations resynthesize(const Rotations& block, bool todd) {
    const PhasePolynomial poly(block);
    const auto out = reduced(poly, todd);
    return out ? poly.rotations(*out) : poly.rotations();
}

int resynthesized_t(const Rotations& block, bool todd) {
    const PhasePolynomial poly(block);
    const auto out = reduced(poly, todd);
    if (!out) return (int)poly.odd().size();
    int t = 0;
    for (const auto& [a, k] : *out) t += k & 1;
    return t;
}

}   // namespace gto
