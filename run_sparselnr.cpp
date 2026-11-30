// SparseLNR runner for the einsum experiment (SDDMM-SpMM-SpMM). Loads the SHARED
// inputs (op0=A csr, op1..4=B,C,D,E dense), applies the loopfuse restructuring,
// compiles once, writes R_sparselnr.bin (row-major), prints best-of-K ms, and
// dumps the scheduled plan (loop order + workspace formats) to sparselnr_plan.txt
//   usage: run_sparselnr <datadir> <N> [K=20]
#include "taco.h"
#include "taco/lower/lower.h"
#include "taco/codegen/module.h"
#include "../common/load_csr.hpp"
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <vector>
using namespace taco;
static double now_ms() { using namespace std::chrono;
  return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count(); }

int main(int argc, char **argv) {
  std::string dir = argv[1]; int N = atoi(argv[2]); int K = argc > 3 ? atoi(argv[3]) : 20;
  Format csr({Dense, Sparse}), de({Dense, Dense});
  Tensor<double> A("A", {N, N}, csr), B("B", {N, N}, de), C("C", {N, N}, de),
      D("D", {N, N}, de), E("E", {N, N}, de), o("o", {N, N}, de);

  pbm::Matrix mA = pbm::read(dir + "/op0.pbm");
  for (int i = 0; i < N; ++i)
    for (int64_t p = mA.pos[i]; p < mA.pos[i + 1]; ++p)
      A.insert({i, (int)mA.crd[p]}, mA.val[p]);
  A.pack();
  auto load_dense = [&](Tensor<double> &T, int op) {
    pbm::Matrix m = pbm::read(dir + "/op" + std::to_string(op) + ".pbm");
    T.insert({0, 0}, 0.0); T.pack();                      // allocate the dense buffer
    std::memcpy(T.getTacoTensorT()->vals, m.dense.data(), (size_t)N * N * 8);
  };
  load_dense(B, 1); load_dense(C, 2); load_dense(D, 3); load_dense(E, 4);

  IndexVar i("i"), j("j"), k("k"), l("l"), m("m");
  o(i, m) = A(i, j) * B(i, k) * C(j, k) * D(j, l) * E(l, m);
  IndexStmt stmt = o.getAssignment().concretize();
  std::vector<int> path1; std::vector<int> path2 = {1};
  stmt = stmt.reorder({i, j, k, l, m}).loopfuse(3, true, path1).loopfuse(2, true, path2).concretize();
  if (getenv("PAR"))     // parallelize the outer free row-loop i (distinct o rows -> NoRaces);
    stmt = stmt.parallelize(i, ParallelUnit::CPUThread, OutputRaceStrategy::NoRaces).concretize();
  { std::ofstream pf(dir + "/sparselnr_plan.txt"); std::stringstream s; s << stmt; pf << s.str(); }

  o.compile(stmt); o.assemble();                         // allocate+zero the o buffer
  taco::ir::Stmt kernel = taco::lower(stmt, "compute", false, true);
  auto module = std::make_shared<taco::ir::Module>();
  module->addFunction(kernel); module->compile();
  std::vector<void *> args = {o.getTacoTensorT(), A.getTacoTensorT(), B.getTacoTensorT(),
                              C.getTacoTensorT(), D.getTacoTensorT(), E.getTacoTensorT()};
  module->callFuncPacked("compute", args.data());         // single warm (compute-only kernel re-zeros o)
  std::ofstream of(dir + "/R_sparselnr.bin", std::ios::binary);
  of.write((const char *)o.getTacoTensorT()->vals, (size_t)N * N * 8);     // row-major dense
  for (int r = 0; r < K; ++r) {              // print EVERY execution (one ms per line)
    double t0 = now_ms(); module->callFuncPacked("compute", args.data()); printf("%.4f\n", now_ms() - t0);
  }
  return 0;
}
