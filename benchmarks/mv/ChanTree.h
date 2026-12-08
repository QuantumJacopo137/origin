// Channel <-> real-tree helpers for the 1bq benchmarks (benchmark code, not part of src/).
// Poisson is a real operator that acts on every channel separately. The density trees have only one or two non-zero channels
// (scalar; scalar + B part), so applying it to all 8 channels of a Biquaternion tree wastes 4x to 8x of the work.
// to_real copies one channel of a Biquaternion tree into a FunctionTree<3,double> with the same nodes; from_real puts it back.
#pragma once
#include "mv/Multivector.h"
#include "trees/FunctionNode.h"
#include "trees/FunctionTree.h"
#include "trees/MWNode.h"
#include "trees/TreeIterator.h"

namespace chantree {
using namespace mrcpp;
using BQ = mrcpp::mv::Biquaternion;

inline void to_real(FunctionTree<3, BQ> &in, FunctionTree<3, double> &out, int ch) {
    out.clear();
    TreeIterator<3, BQ> it(in);
    it.setReturnGenNodes(false);
    while (it.next()) {
        MWNode<3, BQ> &n = it.getNode();
        if (not n.hasCoefs()) continue;
        MWNode<3, double> &r = out.getNode(n.getNodeIndex(), true);
        double *rc = r.getCoefs();
        const BQ *c = n.getCoefs();
        for (int j = 0; j < n.getNCoefs(); j++) rc[j] = c[j][ch];
        r.setHasCoefs();
        r.calcNorms();
    }
    out.resetEndNodeTable();
    out.calcSquareNorm();
}

// put `in` into channel ch of out; channels already in out are kept (call twice for two channels); new nodes start at zero
inline void from_real(FunctionTree<3, double> &in, FunctionTree<3, BQ> &out, int ch) {
    TreeIterator<3, double> it(in);
    it.setReturnGenNodes(false);
    while (it.next()) {
        MWNode<3, double> &n = it.getNode();
        if (not n.hasCoefs()) continue;
        MWNode<3, BQ> &r = out.getNode(n.getNodeIndex(), true);
        BQ *rc = r.getCoefs();
        const double *c = n.getCoefs();
        const bool fresh = not r.hasCoefs();
        for (int j = 0; j < n.getNCoefs(); j++) { BQ z = fresh ? BQ() : rc[j]; z[ch] = c[j]; rc[j] = z; }
        r.setHasCoefs();
        r.calcNorms();
    }
    out.resetEndNodeTable();
    out.calcSquareNorm();
}
} // namespace chantree
