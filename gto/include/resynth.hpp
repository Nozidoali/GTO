#pragma once
#include "pauli.hpp"

namespace gto {

// A block of commuting rotations resynthesized: equal axes are merged, and with todd TOHPE and FastTODD reduce the
// T rotations. A block with free angles is only merged.
Rotations resynthesize(const Rotations& block, bool todd);

// The T-count of the resynthesized block.
int resynthesized_t(const Rotations& block, bool todd);

// The sets of parities of a table of rank r that resynthesis shrinks, as positions with the parities they save.
std::vector<std::pair<std::vector<int>, int>> reducible(int r, const std::vector<uint64_t>& table);

}   // namespace gto
