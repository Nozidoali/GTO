#include "hypergraph.hpp"
#include "pauli.hpp"
#include "pcdc.hpp"
#include "resynth.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;
using namespace gto;

namespace {

// An angle from Python, an int or an Angle.
Angle to_angle(py::handle h) {
    if (py::isinstance<Angle>(h)) return h.cast<Angle>();
    return Angle{h.cast<int>(), {}};
}

// An angle to Python, an int without free angles.
py::object from_angle(const Angle& a) {
    if (a.free.empty()) return py::int_(a.k);
    return py::cast(a);
}

Pauli to_pauli(py::handle h) {
    if (py::isinstance<py::str>(h)) return pauli_from(h.cast<std::string>());
    return h.cast<Pauli>();
}

py::tuple free_tuple(const Angle& a) {
    py::tuple out(a.free.size());
    for (size_t i = 0; i < a.free.size(); ++i) out[i] = py::make_tuple(a.free[i].v, a.free[i].c);
    return out;
}

py::tuple answer(const Answer& a) {
    const char* names[] = {"YES", "NO", "UNKNOWN"};
    return py::make_tuple(names[(int)a.verdict], a.rho);
}

std::string repr(const Pauli& p) {
    const char* phases[] = {"+", "i", "-", "-i"};
    return phases[phase(p)] + letters(p);
}

}   // namespace

PYBIND11_MODULE(_core, m) {
    py::class_<Pauli>(m, "Pauli")
        .def(py::init(&pauli_from), py::arg("letters"))
        .def_static("X", [](int n, int q) { return Pauli{n, 1ull << q, 0, 0}; })
        .def_static("Z", [](int n, int q) { return Pauli{n, 0, 1ull << q, 0}; })
        .def_readonly("n", &Pauli::n)
        .def_readonly("x", &Pauli::x)
        .def_readonly("z", &Pauli::z)
        .def("__mul__", [](const Pauli& a, const Pauli& b) { return mul(a, b); })
        .def("__neg__", [](const Pauli& a) { return neg(a); })
        .def("__abs__", [](const Pauli& a) { return unsigned_(a); })
        .def("__eq__", [](const Pauli& a, py::object b) { return py::isinstance<Pauli>(b) && a == b.cast<Pauli>(); })
        .def("__hash__", [](const Pauli& a) { return py::hash(py::make_tuple(a.n, a.x, a.z, a.r)); })
        .def("__repr__", [](const Pauli& a) { return "Pauli('" + repr(a) + "')"; })
        .def("commutes", [](const Pauli& a, const Pauli& b) { return commutes(a, b); })
        .def_property_readonly("phase", [](const Pauli& a) { return phase(a); })
        .def_property_readonly("letters", [](const Pauli& a) { return letters(a); });

    py::class_<Angle>(m, "Angle")
        .def(py::init([](int k, py::iterable free) {
                 Angle a{k, {}};
                 for (py::handle t : free) a.free.push_back({t[py::int_(0)].cast<double>(), t[py::int_(1)].cast<int>()});
                 return a;
             }), py::arg("k"), py::arg("free"))
        .def_readonly("k", &Angle::k)
        .def_property_readonly("free", &free_tuple)
        .def("__add__", [](const Angle& a, py::object b) { return from_angle(add(a, to_angle(b))); })
        .def("__radd__", [](const Angle& a, py::object b) { return from_angle(add(a, to_angle(b))); })
        .def("__neg__", [](const Angle& a) { return from_angle(neg(a)); })
        .def("__mod__", [](const Angle& a, int) { return mod8(a); })   // only modulo 8, the period of k
        .def("__eq__", [](const Angle& a, py::object b) { return py::isinstance<Angle>(b) && a == b.cast<Angle>(); })
        .def("__hash__", [](const Angle& a) { return py::hash(py::make_tuple(a.k, free_tuple(a))); })
        .def("__repr__", [](const Angle& a) {
            return "Angle(" + std::to_string(a.k) + ", " + py::repr(free_tuple(a)).cast<std::string>() + ")";
        });

    py::class_<Rotation>(m, "PauliRotation")
        .def(py::init([](py::object pauli, py::object angle) { return rotation(to_pauli(pauli), to_angle(angle)); }),
             py::arg("pauli"), py::arg("angle"))
        .def_property_readonly("pauli", [](const Rotation& r) { return r.p; })
        .def_property_readonly("angle", [](const Rotation& r) { return from_angle(r.a); })
        .def_property_readonly("is_t", [](const Rotation& r) { return is_t(r); })
        .def("commutes", [](const Rotation& a, const Rotation& b) { return commutes(a, b); })
        .def("before", &before)
        .def("__invert__", &inverse)
        .def("__eq__", [](const Rotation& a, py::object b) { return py::isinstance<Rotation>(b) && a == b.cast<Rotation>(); })
        .def("__hash__", [](const Rotation& r) { return py::hash(py::make_tuple(py::cast(r.p), from_angle(r.a))); })
        .def("__repr__", [](const Rotation& r) {
            return "PauliRotation('" + letters(r.p) + "', " + py::repr(from_angle(r.a)).cast<std::string>() + ")";
        });

    py::class_<Clifford>(m, "Clifford")
        .def(py::init<int>(), py::arg("n"))
        .def("append", &Clifford::append)
        .def("apply", &Clifford::apply);

    m.def("split", &split);
    m.def("t_first", &t_first, py::arg("n"), py::arg("rotations"));
    m.def("folded", &folded, py::call_guard<py::gil_scoped_release>());

    m.def("resynthesize", &resynthesize, py::arg("block"), py::arg("todd"), py::call_guard<py::gil_scoped_release>());

    m.def("pcdc", [](const Rotations& U, const Rotations& V, int max_rho, int max_sectors) {
        return answer(pcdc(U, V, max_rho, max_sectors));
    });
    m.def("mcr", [](const Rotations& U, const Rotations& V, int max_rho, int max_sectors) {
        return answer(mcr(U, V, max_rho, max_sectors));
    });
    m.def("commute", [](const Rotations& U, const Rotations& V) { return answer(commute(U, V)); });

    py::enum_<Oracle>(m, "Oracle").value("COMMUTE", Oracle::COMMUTE).value("MCR", Oracle::MCR).value("PCDC", Oracle::PCDC);
    m.def("gains", [](const Rotations& rotations, bool todd) {
        Edges edges;
        {
            py::gil_scoped_release release;
            edges = find_gains(rotations, todd);
        }
        py::list out;
        for (const Edge& e : edges) out.append(py::make_tuple(e.members, e.gain));
        return out;
    }, py::arg("rotations"), py::arg("todd"));
    m.def("climb", [](const Rotations& rotations, Oracle oracle, bool todd, int max_rho, int max_sectors, double weight, uint64_t seed) {
        return climb(rotations, {oracle, todd, max_rho, max_sectors, weight}, seed);
    }, py::arg("rotations"), py::arg("oracle"), py::arg("todd"), py::arg("max_rho"), py::arg("max_sectors"), py::arg("weight"),
       py::arg("seed"), py::call_guard<py::gil_scoped_release>());
}
