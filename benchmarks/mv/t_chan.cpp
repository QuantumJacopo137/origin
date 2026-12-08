// Check: Poisson on channels 0 and 4 via real trees == Poisson on the full Biquaternion tree.
#include "ChanTree.h"
#include "core/InterpolatingBasis.h"
#include "functions/AnalyticFunction.h"
#include "operators/PoissonOperator.h"
#include "trees/FunctionTreeVector.h"
#include "treebuilders/add.h"
#include "treebuilders/apply.h"
#include "treebuilders/project.h"
#include "utils/Printer.h"
#include <cstdio>
using namespace mrcpp;
using BQ = mv::Biquaternion;
int main() {
    Printer::init(0);
    const double prec = 1e-4;
    BoundingBox<3> box(-4, {-1, -1, -1}, {2, 2, 2});
    InterpolatingBasis basis(7);
    MultiResolutionAnalysis<3> mra(box, basis, 25);
    PoissonOperator P(mra, prec);
    FunctionTree<3, BQ> X(mra), Cfull(mra), Cnew(mra);
    AnalyticFunction<3, BQ> f([](const Coord<3> &r) { BQ v; double g = std::exp(-2.0 * (r[0]*r[0] + r[1]*r[1] + (r[2]-0.5)*(r[2]-0.5))); v[0] = g; v[4] = 0.5 * g * (1 + r[0]); return v; });
    project<3, BQ>(prec, X, f);
    apply(prec, Cfull, P, X);
    FunctionTree<3, double> a(mra), b(mra), ra(mra), rb(mra);
    chantree::to_real(X, a, 0); chantree::to_real(X, b, 4);
    apply(prec, ra, P, a); apply(prec, rb, P, b);
    chantree::from_real(ra, Cnew, 0);
    FunctionTree<3, BQ> T4(mra); chantree::from_real(rb, T4, 4);
    FunctionTree<3, BQ> S(mra); FunctionTreeVector<3, BQ> v; v.push_back({BQ(1.0), &Cnew}); v.push_back({BQ(1.0), &T4}); add(-1.0, S, v);
    FunctionTree<3, BQ> Dtree(mra); FunctionTreeVector<3, BQ> w; w.push_back({BQ(1.0), &S}); w.push_back({BQ(-1.0), &Cfull}); add(-1.0, Dtree, w);
    std::printf("norm full %.10e  new %.10e  diff %.3e  nodes full %d new %d\n", std::sqrt(Cfull.getSquareNorm()), std::sqrt(S.getSquareNorm()), std::sqrt(Dtree.getSquareNorm()), Cfull.getNNodes(), S.getNNodes());
}
