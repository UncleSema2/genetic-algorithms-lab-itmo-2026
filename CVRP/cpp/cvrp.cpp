#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

namespace py = pybind11;

namespace {
py::object sequence(py::handle value, const char *label) {
    PyObject *result = PySequence_Fast(value.ptr(), label);
    if (result == nullptr) {
        PyErr_Clear();
        throw py::value_error(label);
    }
    return py::reinterpret_steal<py::object>(result);
}

double number(py::handle value, const char *label) {
    if (PyBool_Check(value.ptr()) || !PyNumber_Check(value.ptr()))
        throw py::value_error(std::string(label) + " must be a finite number");
    const double result = PyFloat_AsDouble(value.ptr());
    if (PyErr_Occurred()) {
        PyErr_Clear();
        throw py::value_error(std::string(label) + " must be a finite number");
    }
    if (!std::isfinite(result))
        throw py::value_error(std::string(label) + " must be a finite number");
    return result;
}

std::vector<double> numbers(py::handle values, const char *label) {
    py::object seq = sequence(values, label);
    const Py_ssize_t size = PySequence_Fast_GET_SIZE(seq.ptr());
    std::vector<double> result;
    result.reserve(static_cast<std::size_t>(size));
    for (Py_ssize_t i = 0; i < size; ++i)
        result.push_back(number(PySequence_Fast_GET_ITEM(seq.ptr(), i), label));
    return result;
}
} // namespace

class CVRP {
public:
    std::vector<double> depot_dist;
    std::vector<std::vector<double>> dist;
    std::vector<double> node_q;
    int n;
    double capacity;

    CVRP(py::handle depot, py::handle distances, py::handle demands, py::handle cap)
        : depot_dist(numbers(depot, "Distances")),
          node_q(numbers(demands, "Demands")),
          capacity(number(cap, "Capacity")),
          integral_type(py::module_::import("numbers").attr("Integral")) {
        if (node_q.empty() || node_q.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
            throw py::value_error("An instance must contain at least one customer");
        n = static_cast<int>(node_q.size());
        if (capacity <= 0)
            throw py::value_error("Capacity must be positive");
        for (double demand : node_q)
            if (demand < 0 || demand > capacity)
                throw py::value_error("Each demand must be between zero and vehicle capacity");
        py::object rows = sequence(distances, "Distances must be a square matrix");
        if (depot_dist.size() != node_q.size() || PySequence_Fast_GET_SIZE(rows.ptr()) != n)
            throw py::value_error("Distance dimensions must match the number of customers");
        dist.reserve(node_q.size());
        for (int i = 0; i < n; ++i) {
            auto row = numbers(PySequence_Fast_GET_ITEM(rows.ptr(), i), "Distances");
            if (row.size() != node_q.size())
                throw py::value_error("Distance dimensions must match the number of customers");
            for (double value : row)
                if (value < 0)
                    throw py::value_error("Distances must be nonnegative");
            dist.push_back(std::move(row));
        }
        for (double value : depot_dist)
            if (value < 0)
                throw py::value_error("Distances must be nonnegative");
    }

    double dynamic_programming_fitness(py::handle permutation) const {
        return optimal_split(checked_permutation(permutation), nullptr);
    }

    std::vector<std::vector<int>> routes(py::handle permutation) const {
        const auto p = checked_permutation(permutation);
        std::vector<int> previous(static_cast<std::size_t>(n) + 1);
        if (!std::isfinite(optimal_split(p, &previous)))
            throw py::value_error("Route cost must be finite");
        std::vector<std::vector<int>> routes;
        for (int end = n; end; end = previous[end])
            routes.emplace_back(p.begin() + previous[end], p.begin() + end);
        std::reverse(routes.begin(), routes.end());
        return routes;
    }

private:
    py::object integral_type;

    double optimal_split(const std::vector<int>& p, std::vector<int>* previous) const {
        std::vector<double> dp(static_cast<std::size_t>(n) + 1, std::numeric_limits<double>::infinity());
        dp[0] = 0.0;
        for (int end = 0; end < n; ++end) {
            double load = 0.0;
            double chain = 0.0;
            for (int start = end; start >= 0; --start) {
                load += node_q[p[start]];
                if (load > capacity)
                    break;
                const double route = depot_dist[p[start]] + chain + depot_dist[p[end]];
                const double candidate = dp[start] + route;
                if (candidate < dp[end + 1]) {
                    dp[end + 1] = candidate;
                    if (previous != nullptr)
                        (*previous)[end + 1] = start;
                }
                if (start > 0)
                    chain += dist[p[start - 1]][p[start]];
            }
        }
        return dp[n];
    }

    std::vector<int> checked_permutation(py::handle permutation) const {
        if (!PySequence_Check(permutation.ptr()))
            throw py::value_error("A solution must be a sequence of customer indices");
        py::object seq = sequence(permutation, "A solution must be a permutation of customer indices");
        if (PySequence_Fast_GET_SIZE(seq.ptr()) != n)
            throw py::value_error("A solution must contain exactly n customer indices");
        std::vector<unsigned char> seen(static_cast<std::size_t>(n), 0);
        std::vector<int> result;
        result.reserve(static_cast<std::size_t>(n));
        for (int i = 0; i < n; ++i) {
            py::handle value = PySequence_Fast_GET_ITEM(seq.ptr(), i);
            if (PyBool_Check(value.ptr()))
                throw py::value_error("Customer indices must be integers, excluding booleans");
            py::object converted;
            if (!PyLong_Check(value.ptr())) {
                if (!py::isinstance(value, integral_type))
                    throw py::value_error("Customer indices must be integers, excluding booleans");
                converted = py::reinterpret_steal<py::object>(PyNumber_Index(value.ptr()));
                if (!converted)
                    throw py::error_already_set();
                value = converted;
            }
            int overflow = 0;
            const long long index = PyLong_AsLongLongAndOverflow(value.ptr(), &overflow);
            if (PyErr_Occurred())
                throw py::error_already_set();
            if (overflow || index < 0 || index >= n || seen[static_cast<std::size_t>(index)])
                throw py::value_error("A solution must be a permutation of 0, ..., n - 1");
            seen[static_cast<std::size_t>(index)] = 1;
            result.push_back(static_cast<int>(index));
        }
        return result;
    }
};

PYBIND11_MODULE(_cvrp_cpp, module) {
    module.doc() = "Exact CVRP dynamic-programming split fitness";
    py::class_<CVRP>(module, "CVRP")
        .def(py::init<py::handle, py::handle, py::handle, py::handle>(),
             py::arg("depot_dist"), py::arg("dist"), py::arg("node_q"), py::arg("capacity"))
        .def("dynamic_programming_fitness", &CVRP::dynamic_programming_fitness, py::arg("permutation"))
        .def("routes", &CVRP::routes, py::arg("permutation"))
        .def_readonly("depot_dist", &CVRP::depot_dist)
        .def_readonly("dist", &CVRP::dist)
        .def_readonly("node_q", &CVRP::node_q)
        .def_readonly("n", &CVRP::n)
        .def_readonly("capacity", &CVRP::capacity);
}
