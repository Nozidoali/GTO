#pragma once
#include "pauli.hpp"

namespace gto {

// Only YES allows a swap. UNKNOWN is a pair past a limit of the test.
enum class Verdict { YES, NO, UNKNOWN };

struct Answer {
    Verdict verdict;
    int rho;   // anticommuting pairs of generators of the two blocks
};

// The PCDC criterion: whether two blocks of commuting rotations commute as operators. A pair of rank above max_rho
// or with more than max_sectors eigenvalue assignments is UNKNOWN.
Answer pcdc(const Rotations& U, const Rotations& V, int max_rho, int max_sectors);

// Ordinary commutation of every rotation of U with every rotation of V.
Answer commute(const Rotations& U, const Rotations& V);

// Ordinary commutation or the MCR pattern: A, B against C, D with D = +-ABC.
Answer mcr(const Rotations& U, const Rotations& V, int max_rho, int max_sectors);

}   // namespace gto
