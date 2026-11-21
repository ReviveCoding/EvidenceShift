#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <vector>

namespace {
constexpr int columns = 15;
constexpr int meta_columns = 5;
constexpr int neighbors = 8;
constexpr int max_pairs = neighbors * neighbors;

double square(double x) { return x * x; }

struct Donor {
    int row;
    double charge_distance, load_distance, charge_ratio, load_ratio, load;
};
struct Pair {
    double seconds, weight;
    int charge, load;
};
struct Neighborhood {
    std::array<int, neighbors> indices{};
    std::array<double, neighbors> weights{};
};

// Working indices are reused across queries. Equal distances keep the original donor order.
Neighborhood nearest(const std::vector<double> &distances, std::vector<int> &order, int count) {
    order.resize(distances.size());
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(), order.begin() + count, order.end(), [&](int a, int b) {
        return distances[a] == distances[b] ? a < b : distances[a] < distances[b];
    });
    Neighborhood result;
    double total = 0;
    for (int k = 0; k < count; ++k) {
        result.indices[k] = order[k];
        result.weights[k] = std::exp(-0.5 * (distances[order[k]] - distances[order[0]]));
        total += result.weights[k];
    }
    for (int k = 0; k < count; ++k)
        result.weights[k] /= total;
    return result;
}
} // namespace

extern "C" void run(int n, const double *a, const int *meta, int method, int cross, int cap,
                    int delay, int perm, double width, double *pred, double *sums, float *zs,
                    float *ws, int *ids) {
    // One call per cell. See borrow.py for the column layout and row eligibility times.
    std::vector<Donor> donors;
    std::vector<double> charge_distance, load_distance, distance, mass;
    std::vector<int> order;
    std::vector<Pair> pairs;
    pairs.reserve(max_pairs);
    auto row = [&](int pos) { return a + pos * columns; };
    for (int u = 0; u < n; ++u) {
        const double *x = row(u);
        const int *m = meta + u * meta_columns;
        double base = 3600 * x[9] / x[10];
        pred[u] = base;
        double *stats = sums + u * 6;
        std::fill_n(stats, 6, 0.);
        stats[2] = stats[3] = base;

        donors.clear();
        int last_episode = -1, best = -1;
        double closest = 1e100;
        auto finish_episode = [&]() {
            if (best < 0)
                return;
            const double *b = row(best);
            double q = square((b[1] - x[1]) / .2) + square((b[2] - x[2]) / .15) +
                       square((b[3] - x[3]) / 10.) + (b[4] != x[4]);
            double i = square((b[5] - x[5]) / .5) + square((b[6] - x[6]) / .5) +
                       square(((b[5] - b[6]) - (x[5] - x[6])) / .5);
            donors.push_back({best, q, i, b[11] / b[9], b[12] / b[10], b[12]});
        };
        for (int v = u - 1; v >= 0 && cap > 0; --v) {
            const int *old = meta + v * meta_columns;
            const double *b = row(v);
            if (old[4] > m[0] || old[0] >= m[0] - delay || old[2] != m[2] || !old[3] ||
                !(b[11] > 0 && b[12] > 0) || (!cross && old[1] != m[1]))
                continue;
            if (last_episode != old[0]) {
                finish_episode();
                if (static_cast<int>(donors.size()) >= cap) {
                    best = -1;
                    break;
                }
                last_episode = old[0];
                best = -1;
                closest = 1e100;
            }
            double d = cross ? square(b[7] - x[7]) + square(b[8] - x[8]) : 0.;
            if (d < closest || (d == closest && best > v)) {
                closest = d;
                best = v;
            }
        }
        if (static_cast<int>(donors.size()) < cap)
            finish_episode();
        const int size = static_cast<int>(donors.size());
        stats[0] = size;
        if (size < 4)
            continue;
        const int count = std::min(neighbors, size);
        pairs.clear();
        distance.resize(size);
        if (method == 2 || method == 3 || method == 8) {
            charge_distance.resize(size);
            load_distance.resize(size);
            for (int j = 0; j < size; ++j) {
                charge_distance[j] = donors[j].charge_distance;
                load_distance[j] = donors[j].load_distance;
            }
            const auto loads = nearest(load_distance, order, count);
            Neighborhood charges;
            if (method == 2)
                charges = nearest(charge_distance, order, count);
            for (int l = 0; l < count; ++l) {
                int k = loads.indices[l];
                if (method != 2) {
                    double predicted_load = x[10] * donors[k].load_ratio;
                    for (int j = 0; j < size; ++j) {
                        int z = method == 8 ? (j + perm) % size : j;
                        distance[j] = charge_distance[j] +
                                      square(std::log(donors[z].load / predicted_load) / width);
                    }
                    charges = nearest(distance, order, count);
                }
                for (int h = 0; h < count; ++h) {
                    int j = charges.indices[h];
                    pairs.push_back({base * donors[j].charge_ratio / donors[k].load_ratio,
                                     charges.weights[h] * loads.weights[l], j, k});
                }
            }
        } else {
            for (int j = 0; j < size; ++j) {
                const auto &d = donors[j];
                if (method == 0 || method == 6 || method == 7 || method == 9)
                    distance[j] = d.load_distance + d.charge_distance;
                else
                    distance[j] = method == 5 ? d.load_distance : d.charge_distance;
            }
            const auto selected = nearest(distance, order, count);
            for (int l = 0; l < count; ++l) {
                int j = selected.indices[l];
                const auto &d = donors[j];
                const double *b = row(d.row);
                double v = base * d.charge_ratio / d.load_ratio;
                double prior_base = 3600 * b[9] / b[10];
                stats[5] = std::max(stats[5], std::abs(v - base * b[13] / prior_base) /
                                                  std::max(1., std::abs(v)));
                switch (method) {
                case 4:
                    v = base * d.charge_ratio;
                    break;
                case 5:
                    v = base / d.load_ratio;
                    break;
                case 6:
                    v = base * b[13] / prior_base;
                    break;
                case 7:
                    v = std::max(0., base + b[13] - prior_base);
                    break;
                case 9:
                    v = std::max(0., x[14] + b[13] - b[14]);
                    break;
                }
                pairs.push_back({v, selected.weights[l], j, j});
            }
        }

        std::stable_sort(pairs.begin(), pairs.end(),
                         [](const Pair &l, const Pair &r) { return l.seconds < r.seconds; });
        double cumulative = 0;
        pred[u] = pairs.back().seconds;
        for (const auto &p : pairs) {
            cumulative += p.weight;
            if (cumulative >= .5) {
                pred[u] = p.seconds;
                break;
            }
        }
        // Split each pair's vote between its two source discharges before computing bands.
        mass.assign(size, 0.);
        for (const auto &p : pairs) {
            mass[p.charge] += .5 * p.weight;
            mass[p.load] += .5 * p.weight;
        }
        stats[1] = std::count_if(mass.begin(), mass.end(), [](double w) { return w > 1e-16; });
        double total = 0;
        for (auto &p : pairs) {
            p.weight = (mass[p.charge] > 1e-16 ? .5 * p.weight / mass[p.charge] : 0) +
                       (mass[p.load] > 1e-16 ? .5 * p.weight / mass[p.load] : 0);
            total += p.weight;
        }
        double weight_squares = 0;
        cumulative = 0;
        bool low = false, high = false;
        for (size_t k = 0; k < pairs.size(); ++k) {
            auto &p = pairs[k];
            p.weight /= total;
            weight_squares += p.weight * p.weight;
            cumulative += p.weight;
            if (!low && cumulative >= .1) {
                stats[2] = p.seconds;
                low = true;
            }
            if (!high && cumulative >= .9) {
                stats[3] = p.seconds;
                high = true;
            }
            if (zs) {
                size_t index = static_cast<size_t>(u) * max_pairs + k;
                zs[index] = p.seconds;
                ws[index] = p.weight;
                ids[2 * index] = donors[p.charge].row;
                ids[2 * index + 1] = donors[p.load].row;
            }
        }
        stats[4] = 1. / weight_squares;
    }
}
