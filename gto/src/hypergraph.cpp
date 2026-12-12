#include "hypergraph.hpp"
#include "resynth.hpp"
#include "pcdc.hpp"
#include <algorithm>
#include <cmath>
#include <complex>
#include <map>
#include <iterator>
#include <numeric>
#include <optional>
#include <random>
#include <set>

namespace gto {

namespace {

using Term = std::pair<std::pair<uint64_t, uint64_t>, std::complex<double>>;   // (x, z) and the coefficient of the letters
using Terms = std::vector<Term>;                                                 // sorted by the letters

constexpr int MAX_SHRINK = 256;      // largest family that is cut down to the members its gain needs
constexpr int MAX_TERMS = 1 << 14;   // most Pauli terms of a conjugated rotation
constexpr int MAX_STEPS = 100000;    // moves of one climb at most
constexpr double EPS = 1e-9;         // a coefficient below it is zero
constexpr double TINY = 1e-9;        // a rise of the potential below it is none

std::complex<double> ipow(int d) {
    const std::complex<double> powers[4] = {{1, 0}, {0, 1}, {-1, 0}, {0, -1}};
    return powers[d & 3];
}

// The terms of R^dag P R, or false when R has free angles or the terms grow past MAX_TERMS.
bool conjugate(Terms& terms, const Rotation& r, int n) {
    if (!r.a.free.empty()) return false;
    const double c = std::cos(r.a.k * M_PI / 4);
    const double s = std::sin(r.a.k * M_PI / 4);

    // R^dag P R = cos(k pi/4) P - i sin(k pi/4) P Q for R = exp(-i k pi/8 Q) when P and Q anticommute.
    Terms next;
    next.reserve(2 * terms.size());
    for (const auto& [xz, v] : terms) {
        const Pauli t{n, xz.first, xz.second, popcount(xz.first & xz.second) & 3};
        if (commutes(t, r.p)) {
            next.push_back({xz, v});
            continue;
        }
        const Pauli q = mul(t, r.p);
        next.push_back({xz, v * c});
        next.push_back({{q.x, q.z}, v * std::complex<double>(0, -s) * ipow(phase(q))});
    }

    // Equal letters add up, and those that cancel drop out.
    std::stable_sort(next.begin(), next.end(), [](const Term& a, const Term& b) { return a.first < b.first; });
    terms.clear();
    for (size_t i = 0; i < next.size();) {
        std::complex<double> v = 0;
        size_t j = i;
        for (; j < next.size() && next[j].first == next[i].first; ++j) v += next[j].second;
        if (std::abs(v) > EPS) terms.push_back({next[i].first, v});
        i = j;
    }
    return (int)terms.size() <= MAX_TERMS;
}

// Whether the terms are p alone.
bool alone(const Terms& terms, const Pauli& p) {
    return terms.size() == 1 && terms[0].first == std::make_pair(p.x, p.z) && std::abs(terms[0].second - 1.0) < EPS;
}

bool allows(const Search& g, const Rotations& U, const Rotations& V) {
    switch (g.oracle) {
        case Oracle::COMMUTE: return commute(U, V).verdict == Verdict::YES;
        case Oracle::MCR: return mcr(U, V, g.max_rho, g.max_sectors).verdict == Verdict::YES;
        default: return pcdc(U, V, g.max_rho, g.max_sectors).verdict == Verdict::YES;
    }
}

// The order of seq[ba:re] that joins the block seq[ba:gb] and the block seq[t:re], with the new start of the group,
// or none. The rotations between move in front, behind, or are passed layer by layer under the oracle.
std::optional<std::pair<std::vector<int>, int>> meet(const Rotations& seq, int ba, int ga, int gb, int t, int re, const Search& g) {
    const int len = t - gb;
    std::vector<bool> desc(len, false), anc(len, false);
    for (int x = 0; x < len; ++x) {
        bool d = false;
        for (int i = ba; i < gb && !d; ++i) d = !commutes(seq[gb + x], seq[i]);
        for (int y = 0; y < x && !d; ++y) d = desc[y] && !commutes(seq[gb + x], seq[gb + y]);
        desc[x] = d;
    }
    for (int x = len - 1; x >= 0; --x) {
        bool a = false;
        for (int i = t; i < re && !a; ++i) a = !commutes(seq[gb + x], seq[i]);
        for (int y = x + 1; y < len && !a; ++y) a = anc[y] && !commutes(seq[gb + x], seq[gb + y]);
        anc[x] = a;
    }

    std::vector<int> front, back;
    std::vector<std::vector<int>> layers;
    std::vector<std::pair<int, int>> level;   // (position, layer) of the rotations in the middle
    for (int x = 0; x < len; ++x) {
        const int at = gb + x;
        if (!desc[x]) {
            front.push_back(at);
            continue;
        }
        if (!anc[x]) {
            back.push_back(at);
            continue;
        }
        int l = 0;
        for (const auto& [q, lq] : level)
            if (!commutes(seq[at], seq[q])) l = std::max(l, lq + 1);
        level.push_back({at, l});
        if (l == (int)layers.size()) layers.emplace_back();
        layers[l].push_back(at);
    }

    auto layer = [&](size_t l) {
        Rotations out;
        for (int q : layers[l]) out.push_back(seq[q]);
        return out;
    };
    const Rotations left(seq.begin() + ba, seq.begin() + gb), right(seq.begin() + t, seq.begin() + re);
    const bool single = re - t == 1 && g.oracle == Oracle::PCDC;

    // The highest layer the right block does not pass by the oracle, above which it passes every layer from j on.
    int stuck = -1;
    for (int l = (int)layers.size() - 1; !single && l >= 0 && stuck < 0; --l)
        if (!allows(g, right, layer(l))) stuck = l;

    // [j] whether the member alone passes the layers from j on as a product.
    std::vector<bool> product(layers.size() + 1, false);
    if (single) {
        const Rotation& r = seq[t];
        Terms terms{{{r.p.x, r.p.z}, 1.0}};
        std::vector<int> anc;   // positions that r depends on, latest first
        bool open = true;
        product[layers.size()] = true;
        for (int l = (int)layers.size() - 1; l >= 0 && open; --l) {
            for (int x = (int)layers[l].size() - 1; x >= 0 && open; --x) {
                const int q = layers[l][x];
                bool dep = !commutes(seq[q], r);
                for (size_t a = 0; a < anc.size() && !dep; ++a) dep = !commutes(seq[q], seq[anc[a]]);
                if (!dep) continue;
                anc.push_back(q);
                open = conjugate(terms, seq[q], r.p.n);
            }
            product[l] = open && (anc.empty() || alone(terms, r.p));
        }
    }
    for (size_t j = 0; j <= layers.size(); ++j) {
        if (j > 0 && !allows(g, left, layer(j - 1))) break;
        const bool through = single ? product[j] : (int)j > stuck;
        if (!through) continue;

        std::vector<int> order = front;
        for (size_t l = 0; l < j; ++l) order.insert(order.end(), layers[l].begin(), layers[l].end());
        const int start = ba + (int)order.size() + (ga - ba);
        for (int i = ba; i < gb; ++i) order.push_back(i);
        for (int i = t; i < re; ++i) order.push_back(i);
        for (size_t l = j; l < layers.size(); ++l) order.insert(order.end(), layers[l].begin(), layers[l].end());
        order.insert(order.end(), back.begin(), back.end());
        return std::make_pair(order, start);
    }
    return std::nullopt;
}

}   // namespace

Edges find_gains(const Rotations& rotations, bool todd) {
    Edges edges;
    std::map<std::pair<uint64_t, uint64_t>, int> last;   // axis to the latest rotation about it that is not a Clifford
    for (int j = 0; j < (int)rotations.size(); ++j) {
        const Rotation& r = rotations[j];
        if (!is_t(r)) continue;
        const auto axis = std::make_pair(r.p.x, r.p.z);
        const auto it = last.find(axis);
        if (it != last.end()) edges.push_back({{it->second, j}, 2 - is_t(rotation(r.p, add(rotations[it->second].a, r.a)))});
        last[axis] = j;
    }

    std::vector<int> ts;   // the rotations that are not Cliffords
    for (int i = 0; i < (int)rotations.size(); ++i)
        if (is_t(rotations[i])) ts.push_back(i);
    const int k = (int)ts.size();
    const int words = (k + 63) / 64;
    std::vector<std::vector<uint64_t>> mates(k, std::vector<uint64_t>(words, 0));   // [i] the others it commutes with
    for (int a = 0; a < k; ++a)
        for (int b = 0; b < a; ++b)
            if (commutes(rotations[ts[a]], rotations[ts[b]])) {
                mates[a][b >> 6] |= 1ull << (b & 63);
                mates[b][a >> 6] |= 1ull << (a & 63);
            }

    // The core grown by the rotations nearest to it that commute with all the family holds.
    auto grow = [&](const std::vector<int>& core) {
        std::vector<uint64_t> open(words, ~0ull);
        for (int c : core)
            for (int w = 0; w < words; ++w) open[w] &= mates[c][w];
        std::vector<std::pair<int, int>> near;   // (distance to the core, rotation)
        for (int b = 0; b < k; ++b) {
            if (!(open[b >> 6] >> (b & 63) & 1)) continue;
            int d = k;
            for (int c : core) d = std::min(d, std::abs(b - c));
            near.push_back({d, b});
        }
        std::sort(near.begin(), near.end());
        std::vector<int> family = core;
        for (const auto& [d, b] : near) {
            if (!(open[b >> 6] >> (b & 63) & 1)) continue;
            family.push_back(b);
            for (int w = 0; w < words; ++w) open[w] &= mates[b][w];
        }
        std::sort(family.begin(), family.end());
        return family;
    };

    // The edges of one family: the sets reducible finds, and the family cut down to the members its gain needs.
    struct Found {
        Edges edges;
        std::vector<std::vector<int>> cores;
    };
    auto study = [&](const std::vector<int>& family) {
        Found found;
        std::map<std::vector<int>, int> known;   // the gain of every set of the family priced so far
        auto gain_of = [&](const std::vector<int>& g) {
            const auto at = known.find(g);
            if (at != known.end()) return at->second;
            Rotations block;
            for (int b : g) block.push_back(rotations[ts[b]]);
            const int gain = (int)g.size() - resynthesized_t(block, todd);
            known.emplace(g, gain);
            return gain;
        };
        auto keep = [&](const std::vector<int>& g, int gain) {
            std::vector<int> members;
            for (int b : g) members.push_back(ts[b]);
            if (members.size() > 2) found.edges.push_back({members, gain});
        };

        Generators gens(rotations[ts[family[0]]].p.n);
        std::vector<uint64_t> table;
        for (int b : family) table.push_back(gens.express(rotations[ts[b]].p).first);
        for (const auto& [positions, gain] : reducible(gens.size(), table)) {
            std::vector<int> core;
            for (int at : positions) core.push_back(family[at]);
            std::sort(core.begin(), core.end());
            found.cores.push_back(core);
            keep(core, gain);
        }

        const int gain = gain_of(family);
        if (gain <= 0) return found;
        if ((int)family.size() > MAX_SHRINK) {
            keep(family, gain);
            return found;
        }

        // The members of g that keep a gain of at least least, found by dropping runs of halving length.
        auto cut = [&](std::vector<int> g, int least) {
            for (size_t run = g.size() / 2; run >= 1; run /= 2) {
                for (size_t at = 0; at < g.size();) {
                    std::vector<int> less(g.begin(), g.begin() + at);
                    less.insert(less.end(), g.begin() + std::min(at + run, g.size()), g.end());
                    if (gain_of(less) >= least) g = std::move(less);
                    else at += run;
                }
            }
            return g;
        };

        // The whole gain, then disjoint parts that gain on their own, each the one that saves the most per member.
        keep(cut(family, gain), gain);
        std::vector<int> rest = family;
        while (true) {
            std::vector<int> part;
            int g = 0;
            for (int least = gain_of(rest); least >= 1; least /= 2) {
                std::vector<int> p = cut(rest, least);
                const int pg = gain_of(p);
                if (part.empty() || pg * (int)part.size() > g * (int)p.size()) {
                    part = std::move(p);
                    g = pg;
                }
            }
            if (g <= 0 || part.size() == rest.size()) break;
            keep(part, g);
            std::vector<int> left;
            std::set_difference(rest.begin(), rest.end(), part.begin(), part.end(), std::back_inserter(left));
            rest = std::move(left);
            if (gain_of(rest) <= 0) break;
        }
        return found;
    };

    // Families grown from every rotation, then from every core they give, on threads.
    std::set<std::vector<int>> seen, families, cores;
    std::vector<std::vector<int>> batch;
    auto add = [&](const std::vector<int>& core) {
        const std::vector<int> family = grow(core);
        if (family.size() >= 2 && families.insert(family).second) batch.push_back(family);
    };
    auto run = [&]() {
        std::vector<Found> found(batch.size());
        #pragma omp parallel for schedule(dynamic)
        for (size_t i = 0; i < batch.size(); ++i) found[i] = study(batch[i]);
        for (const Found& f : found) {
            for (const Edge& e : f.edges)
                if (seen.insert(e.members).second) edges.push_back(e);
            cores.insert(f.cores.begin(), f.cores.end());
        }
        batch.clear();
    };
    for (int s = 0; s < k; ++s) add({s});
    run();
    for (const std::vector<int>& core : cores) add(core);
    run();
    std::stable_sort(edges.begin(), edges.end(), [](const Edge& a, const Edge& b) { return a.members[0] < b.members[0]; });
    return edges;
}

namespace {

// A range of the rotations and of their input positions as it was before a move.
struct Undo {
    int at;
    Rotations w;
    std::vector<int> wid;
};

// The moves of the log undone, the latest first.
void revert(Rotations& w, std::vector<int>& wid, std::vector<Undo>& undo) {
    for (auto u = undo.rbegin(); u != undo.rend(); ++u) {
        std::copy(u->w.begin(), u->w.end(), w.begin() + u->at);
        std::copy(u->wid.begin(), u->wid.end(), wid.begin() + u->at);
    }
    undo.clear();
}

// The bounds of the members once brought together in place, every move logged, or none with the moves undone.
std::optional<std::pair<int, int>> assemble(Rotations& w, std::vector<int>& wid, const std::vector<int>& members,
                                            const Search& search, std::vector<Undo>& undo) {
    auto fail = [&]() {
        revert(w, wid, undo);
        return std::nullopt;
    };
    auto next = [&](int t) {   // the next member at or after t
        while (!std::binary_search(members.begin(), members.end(), wid[t])) ++t;
        return t;
    };
    int ga = next(0), gb = ga + 1;
    for (size_t joined = 1; joined < members.size(); ++joined) {
        const int t = next(gb);
        for (int i = ga; i < gb; ++i)
            if (!commutes(w[i], w[t])) return fail();

        int ba = ga;
        while (ba > 0 && std::all_of(w.begin() + ba, w.begin() + gb, [&](const Rotation& q) { return commutes(q, w[ba - 1]); })) --ba;
        int re = t + 1;
        while (re < (int)w.size() && std::all_of(w.begin() + t, w.begin() + re, [&](const Rotation& q) { return commutes(q, w[re]); })) ++re;
        std::vector<std::pair<int, int>> tries{{ga, t + 1}};   // (start of the left block, end of the right block)
        if (ba < ga) tries.push_back({ba, t + 1});
        if (re > t + 1) tries.push_back({ga, re});
        if (ba < ga && re > t + 1) tries.push_back({ba, re});
        std::optional<std::pair<std::vector<int>, int>> joint;
        for (const auto& [b, e] : tries) {
            joint = meet(w, b, ga, gb, t, e, search);
            if (!joint) continue;
            Rotations nw;
            std::vector<int> nid;
            for (int q : joint->first) {
                nw.push_back(w[q]);
                nid.push_back(wid[q]);
            }
            undo.push_back({b, Rotations(w.begin() + b, w.begin() + e), std::vector<int>(wid.begin() + b, wid.begin() + e)});
            std::copy(nw.begin(), nw.end(), w.begin() + b);
            std::copy(nid.begin(), nid.end(), wid.begin() + b);
            break;
        }
        if (!joint) return fail();
        gb = joint->second + (gb - ga) + 1;
        ga = joint->second;
    }
    return std::make_pair(ga, gb);
}

}   // namespace

Rotations climb(const Rotations& rotations, const Search& search, uint64_t seed) {
    const int n = (int)rotations.size();
    const Edges edges = find_gains(rotations, search.todd);

    // The edges of every rotation, and the rotations that anticommute with a member of every edge.
    const int words = (n + 63) / 64;
    std::vector<std::vector<int>> touching(n), blockers(edges.size());
    std::vector<uint64_t> blocking(edges.size() * words, 0);
    for (size_t f = 0; f < edges.size(); ++f) {
        std::vector<bool> in(n, false);
        for (int i : edges[f].members) {
            in[i] = true;
            touching[i].push_back((int)f);
        }
        for (int x = 0; x < n; ++x) {
            if (in[x]) continue;
            for (int i : edges[f].members)
                if (!commutes(rotations[x], rotations[i])) {
                    blockers[f].push_back(x);
                    blocking[f * words + (x >> 6)] |= 1ull << (x & 63);
                    break;
                }
        }
    }

    // The term of an edge e in the potential, weight g(e) / |e| / (1 + b(e)).
    std::vector<int> order(n), pos(n);
    std::iota(order.begin(), order.end(), 0);
    std::iota(pos.begin(), pos.end(), 0);
    auto term = [&](int f) {
        int lo = n, hi = -1;
        for (int i : edges[f].members) {
            lo = std::min(lo, pos[i]);
            hi = std::max(hi, pos[i]);
        }

        // the blockers inside the span, counted over the blockers or over the span, whichever is shorter
        int b = 0;
        if ((int)blockers[f].size() <= hi - lo - 1) {
            for (int x : blockers[f]) b += pos[x] > lo && pos[x] < hi;
        } else {
            const uint64_t* row = &blocking[f * words];
            for (int q = lo + 1; q < hi; ++q) b += row[order[q] >> 6] >> (order[q] & 63) & 1;
        }
        const double g = (double)edges[f].gain / edges[f].members.size();
        return search.weight * g / (1.0 + b);
    };
    std::vector<double> value(edges.size());
    for (size_t f = 0; f < edges.size(); ++f) value[f] = term((int)f);

    // A rotation counts the best term of its edges, and the potential of the hypergraph adds those up.
    auto best_of = [&](int i, const std::vector<double>& v) {
        double t = 0;
        for (int f : touching[i]) t = std::max(t, v[f]);
        return t;
    };
    std::vector<double> share(n, 0.0);
    for (int i = 0; i < n; ++i) share[i] = best_of(i, value);

    // The runs of commuting rotations of a stretch of the order.
    auto runs = [&](const std::vector<int>& stretch) {
        std::vector<std::vector<int>> out;
        for (int i : stretch) {
            const auto with = [&](int j) { return commutes(rotations[i], rotations[j]); };
            if (!out.empty() && std::all_of(out.back().begin(), out.back().end(), with))
                out.back().push_back(i);
            else
                out.push_back({i});
        }
        return out;
    };

    // The T gates that resynthesis saves on a run, taken in the order of the input.
    std::map<std::vector<int>, int> saving;
    auto saved = [&](std::vector<int> run) {
        if (run.size() < 2) return 0;
        std::sort(run.begin(), run.end());
        const auto at = saving.find(run);
        if (at != saving.end()) return at->second;
        Rotations block;
        for (int i : run) block.push_back(rotations[i]);
        const int s = t_count(block) - resynthesized_t(block, search.todd);
        saving.emplace(run, s);
        return s;
    };
    // Whether the oracle lets the block u pass the block v.
    std::map<std::pair<std::vector<int>, std::vector<int>>, bool> certified;
    auto passes = [&](const std::vector<int>& u, const std::vector<int>& v) {
        const auto key = std::make_pair(u, v);
        const auto at = certified.find(key);
        if (at != certified.end()) return at->second;
        Rotations U, V;
        for (int i : u) U.push_back(rotations[i]);
        for (int i : v) V.push_back(rotations[i]);
        const bool yes = allows(search, U, V);
        certified.emplace(key, yes);
        return yes;
    };

    std::mt19937_64 rng(seed);
    std::vector<int> stamp(edges.size(), -1), seen(n, -1);   // the last candidate that met an edge, a rotation
    int mark = 0;
    std::vector<int> side(edges.size(), -1);   // the last run whose parts met an edge
    int met = 0;
    for (int step = 0; step < MAX_STEPS; ++step) {
        const std::vector<std::vector<int>> bl = runs(order);
        std::vector<int> starts{0};
        for (size_t k = 0; k + 1 < bl.size(); ++k) starts.push_back(starts.back() + (int)bl[k].size());

        // The best move so far: the start of the stretch it reorders, the new order and the new terms of the edges.
        double top = TINY;
        int ties = 0;
        int best_lo = -1;
        std::vector<int> best_new;
        std::vector<std::pair<int, double>> best_terms;

        // The stretch from lo reordered to next becomes the best move when it raises the potential most and u passes v.
        auto consider = [&](int lo, const std::vector<int>& next, const std::vector<int>* u, const std::vector<int>* v) {
            const int hi = lo + (int)next.size();

            // The change of the potential of the hypergraph, with the stretch moved and then put back.
            ++mark;
            std::vector<std::pair<int, double>> terms;
            std::vector<int> old(next.size());
            const std::vector<int> was(order.begin() + lo, order.begin() + hi);
            for (size_t k = 0; k < next.size(); ++k) {
                old[k] = pos[next[k]];
                pos[next[k]] = lo + (int)k;
                order[lo + k] = next[k];
            }
            double d = 0;
            for (int i : next)
                for (int f : touching[i]) {
                    if (stamp[f] == mark) continue;
                    stamp[f] = mark;
                    terms.push_back({f, term(f)});
                }
            for (size_t k = 0; k < next.size(); ++k) pos[next[k]] = old[k];
            std::copy(was.begin(), was.end(), order.begin() + lo);
            if (!terms.empty()) {
                std::vector<double> kept;
                std::vector<int> hit;
                for (const auto& [f, t] : terms) {
                    kept.push_back(value[f]);
                    value[f] = t;
                    for (int i : edges[f].members)
                        if (seen[i] != mark) {
                            seen[i] = mark;
                            hit.push_back(i);
                        }
                }
                std::sort(hit.begin(), hit.end());
                for (int i : hit) d += best_of(i, value) - share[i];
                for (size_t k = 0; k < terms.size(); ++k) value[terms[k].first] = kept[k];
            }

            // The change of the T that the runs from the one before the stretch to the one after it save.
            const auto run_of = [&](int q) {
                return (int)(std::upper_bound(starts.begin(), starts.end(), q) - starts.begin()) - 1;
            };
            const int a = std::max(0, run_of(lo) - 1);
            const int b = std::min((int)bl.size(), run_of(hi - 1) + 2);
            const int ws = starts[a], we = b < (int)bl.size() ? starts[b] : n;
            for (int k = a; k < b; ++k) d -= saved(bl[k]);
            std::vector<int> stretch(order.begin() + ws, order.begin() + lo);
            stretch.insert(stretch.end(), next.begin(), next.end());
            stretch.insert(stretch.end(), order.begin() + hi, order.begin() + we);
            for (const std::vector<int>& r : runs(stretch)) d += saved(r);

            if (d <= TINY || d < top - TINY) return;
            if (v && !passes(*u, *v)) return;
            if (d > top + TINY) {
                top = d;
                ties = 1;
            } else if (std::uniform_int_distribution<int>(0, ties++)(rng) != 0) {
                return;
            }
            best_lo = lo;
            best_new = next;
            best_terms = std::move(terms);
        };

        // The members of every edge inside a run, when they are not the whole run, each set once.
        auto parts = [&](const std::vector<int>& run) {
            std::vector<std::vector<int>> out;
            std::set<std::vector<int>> known;
            ++met;
            for (int i : run)
                for (int f : touching[i]) {
                    if (side[f] == met) continue;
                    side[f] = met;
                    std::vector<int> s;
                    for (int x : run)
                        if (std::binary_search(edges[f].members.begin(), edges[f].members.end(), x)) s.push_back(x);
                    if (s.size() < run.size() && known.insert(s).second) out.push_back(s);
                }
            return out;
        };
        auto without = [](const std::vector<int>& run, const std::vector<int>& s) {
            std::vector<int> out;
            for (int x : run)
                if (std::find(s.begin(), s.end(), x) == s.end()) out.push_back(x);
            return out;
        };
        auto cat = [](std::vector<int> x, const std::vector<int>& y) {
            x.insert(x.end(), y.begin(), y.end());
            return x;
        };

        // Two adjacent rotations that commute change places.
        for (int q = 0; q + 1 < n; ++q)
            if (commutes(rotations[order[q]], rotations[order[q + 1]])) consider(q, {order[q + 1], order[q]}, nullptr, nullptr);

        // Two adjacent runs, and the members of an edge in a run, swap with the next run when the oracle certifies it.
        for (size_t k = 0; k + 1 < bl.size(); ++k) {
            const std::vector<int>& a = bl[k];
            const std::vector<int>& b = bl[k + 1];
            const int lo = starts[k];
            consider(lo, cat(b, a), &a, &b);
            for (const std::vector<int>& s : parts(a)) consider(lo, cat(cat(without(a, s), b), s), &s, &b);
            for (const std::vector<int>& s : parts(b)) consider(lo, cat(cat(s, a), without(b, s)), &a, &s);
        }

        // With no such move, the members of every edge that are apart come together as one move.
        if (best_lo < 0) {
            Rotations seq;
            for (int i : order) seq.push_back(rotations[i]);
            std::vector<int> ids = order;
            std::vector<Undo> undo;
            for (size_t f = 0; f < edges.size(); ++f) {
                const std::vector<int>& m = edges[f].members;
                int lo = n, hi = -1;
                for (int i : m) {
                    lo = std::min(lo, pos[i]);
                    hi = std::max(hi, pos[i]);
                }
                if (hi - lo + 1 == (int)m.size()) continue;
                if (!assemble(seq, ids, m, search, undo)) continue;
                int a = n, b = 0;
                for (const Undo& u : undo) {
                    a = std::min(a, u.at);
                    b = std::max(b, u.at + (int)u.wid.size());
                }
                const std::vector<int> next(ids.begin() + a, ids.begin() + b);
                revert(seq, ids, undo);
                consider(a, next, nullptr, nullptr);
            }
        }
        if (best_lo < 0) break;

        std::copy(best_new.begin(), best_new.end(), order.begin() + best_lo);
        for (size_t k = 0; k < best_new.size(); ++k) pos[best_new[k]] = best_lo + (int)k;
        std::set<int> hit;
        for (const auto& [f, t] : best_terms) {
            value[f] = t;
            hit.insert(edges[f].members.begin(), edges[f].members.end());
        }
        for (int i : hit) share[i] = best_of(i, value);
    }

    Rotations out;
    for (int i : order) out.push_back(rotations[i]);
    return out;
}

}   // namespace gto

