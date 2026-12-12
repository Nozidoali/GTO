#pragma once
#include "pauli.hpp"

namespace gto {

// An edge of the gain hypergraph: rotations that lose gain T gates when they share a block.
struct Edge {
    std::vector<int> members;   // positions in the sequence, in time order
    int gain;
};

using Edges = std::vector<Edge>;

// The edges, sorted by first member: pairs of T rotations about one axis, and the sets that resynthesis shrinks
// among commuting rotations.
Edges find_gains(const Rotations& rotations, bool todd);

// The test that certifies a swap of two blocks.
enum class Oracle { COMMUTE, MCR, PCDC };

struct Search {
    Oracle oracle;
    bool todd;         // gains priced by TOHPE and FastTODD, not by merging alone
    int max_rho;       // limits of the PCDC test
    int max_sectors;
    double weight;     // alpha, the weight of the hypergraph in the potential
};

// The rotations reordered by the move that raises the potential most, while one does. The potential is the T gates
// that resynthesis saves on every run plus weight times sum_x max_{e of x} g(e) / |e| / (1 + b(e)), where b(e) counts
// the rotations inside the span of e that anticommute with a member. Every swap of blocks is certified by the oracle.
Rotations climb(const Rotations& rotations, const Search& search, uint64_t seed);

}   // namespace gto
