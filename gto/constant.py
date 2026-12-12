# The settings of the package.

# comparison of two circuits by simulation
FULL_MAX_N = 6        # full unitary compared up to this many qubits
RANDOM_STATES = 4     # random states compared above that
VERIFY_MAX_N = 20     # no verification above this many qubits
TOLERANCE = 1e-7      # largest amplitude difference

# rz gates
ANGLE_TOLERANCE = 1e-9   # rz angles this close are equal
RZ_MAX_MULTIPLE = 16     # an rz angle up to this multiple of a smaller one shares its free angle

# PCDC criterion
MAX_RHO = 12          # largest rank rho the criterion decides
MAX_SECTORS = 4096    # most eigenvalue assignments the criterion checks

# potential
WEIGHT = 0.25         # alpha, the weight of the hypergraph in the potential
LONG = 640            # longer sequences are reordered in windows
WINDOW = 320          # rotations per window

# search
PATIENCE = 3          # iterations without improvement before a search stops
SEED = 0              # seed of the first search
RESTARTS = 10         # searches from consecutive seeds, the best one kept
