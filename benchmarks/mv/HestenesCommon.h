// Shared pieces of the 1H drivers (b_mv2_*.cpp): stage timers, memory counters, the Dirac operator on a Dirac-Hestenes tree,
// and small tree helpers. Benchmark code, not part of src/.
#pragma once

#include "SpinorOps.h"

#include "trees/FunctionTreeVector.h"

#include "core/InterpolatingBasis.h"
#include "functions/AnalyticFunction.h"
#include "mv/ChannelCalculators.h"
#include "mv/DensityCalculators.h"
#include "mv/DiracCalculator.h"
#include "mv/KramersLinAlg.h"
#include "mv/Multivector.h"
#include "mv/hestenes.h"
#include "operators/ABGVOperator.h"
#include "operators/HelmholtzOperator.h"
#include "operators/PoissonOperator.h"
#include "treebuilders/add.h"
#include "treebuilders/apply.h"
#include "treebuilders/grid.h"
#include "treebuilders/multiply.h"
#include "treebuilders/project.h"
#include "trees/BoundingBox.h"
#include "trees/FunctionNode.h"
#include "trees/FunctionTree.h"
#include "trees/MultiResolutionAnalysis.h"
#include "trees/FunctionTreeVector.h"
#include "utils/Printer.h"

#include <chrono>
#include <cstdio>
#include <map>
#include <memory>
#include <string>
#include <sys/resource.h>

namespace hbench {

using namespace mrcpp;
namespace hs = mrcpp::mv::hestenes;
using BQ = mv::Biquaternion;
using QT = mv::Quaternion;
using Tree = FunctionTree<3, BQ>;
using QTree = FunctionTree<3, QT>;
using RTree = FunctionTree<3, double>;

inline std::map<std::string, double> stage_time;
struct Stage {
    std::string name;
    std::chrono::steady_clock::time_point t0;
    explicit Stage(const std::string &n)
            : name(n)
            , t0(std::chrono::steady_clock::now()) {}
    ~Stage() {
        const double d = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        stage_time[name] += d;
        if (std::getenv("STAGE_LOG")) std::fprintf(stderr, "  [stage %s %.2f s]\n", name.c_str(), d);
    }
};

inline double cpu_now() {
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    return ru.ru_utime.tv_sec + 1e-6 * ru.ru_utime.tv_usec + ru.ru_stime.tv_sec + 1e-6 * ru.ru_stime.tv_usec;
}
inline double peak_mb() {
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    return ru.ru_maxrss / 1048576.0;
}

/// out = sum c_i * tree_i (real trees)
inline void lincomb_real(double prec, RTree &out, const std::vector<std::pair<double, RTree *>> &terms) {
    FunctionTreeVector<3, double> v;
    for (auto &t : terms) v.push_back({t.first, t.second});
    add(prec, out, v);
}

/// out = (h0 + shift) g = M g* + shift g - c sum_k (alpha_k g_k') J, with g_k' = d_k g; one pass over the three derivative trees
/// (no permuted copies). Unfused reference version of the Dirac operator; src/mv/DiracCalculator.h is the fused one.
template <class Pk = hs::HestenesPacking> inline void apply_h0_plus(double prec, Tree &out, Tree &g, ABGVOperator<3> &D, double M, double c, double shift) {
    Stage st("h0");
    std::array<std::unique_ptr<Tree>, 3> dg;
    {
        Stage sd("derivative");
        for (int k = 0; k < 3; k++) {
            dg[k] = std::make_unique<Tree>(g.getMRA());
            apply(*dg[k], D, g, k);
        }
    }
    std::vector<mv::PermTerm<BQ>> terms = {{M, Pk::beta_perm, &g}, {shift, Pk::id_perm, &g}};
    for (int k = 0; k < 3; k++) terms.push_back({-c, mv::compose(Pk::alpha_perm[k], Pk::i_perm), dg[k].get()});
    mv::perm_add<BQ>(prec, out, terms);
}

} // namespace hbench
