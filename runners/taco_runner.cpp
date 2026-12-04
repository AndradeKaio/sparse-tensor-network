#include "../common/load_csr.hpp"
#include "../common/load_mtx_tns.hpp"
#include "taco.h"
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <string>
#include <vector>
using namespace taco;

static double now_ms() {
  using namespace std::chrono;
  return duration<double, std::milli>(steady_clock::now().time_since_epoch())
      .count();
}

static std::vector<std::string> split(const std::string &s, char d) {
  std::vector<std::string> v;
  std::string t;
  for (char c : s) {
    if (c == d) {
      v.push_back(t);
      t.clear();
    } else
      t.push_back(c);
  }
  v.push_back(t);
  return v;
}

int main(int argc, char **argv) {
  if (argc < 4) {
    std::fprintf(stderr,
                 "usage: taco_runner <datadir> \"<einsum>\" <N> [reps]\n");
    return 1;
  }
  std::string dir = argv[1], einsum = argv[2];
  int N = atoi(argv[3]);
  int K = argc > 4 ? atoi(argv[4]) : 10;
  (void)N;

  // ---- parse einsum ----
  std::string lhs = einsum.substr(0, einsum.find("->"));
  std::string output = einsum.find("->") == std::string::npos
                           ? ""
                           : einsum.substr(einsum.find("->") + 2);
  std::vector<std::string> operands = split(lhs, ',');
  int nops = (int)operands.size();

  // one IndexVar per distinct index char
  std::map<char, IndexVar> IV;
  auto iv = [&](char c) -> IndexVar & {
    auto it = IV.find(c);
    if (it == IV.end())
      it = IV.emplace(c, IndexVar(std::string(1, c))).first;
    return it->second;
  };
  std::map<char, int> extent; // index -> dimension

  // ---- load operands ----
  std::vector<Tensor<double>> T;
  T.reserve(nops);
  for (int t = 0; t < nops; ++t) {
    pbm::Matrix m = mtxtns::read(dir + "/op" + std::to_string(t));
    const std::string &ix = operands[t];
    int nd = (int)ix.size();
    std::vector<int> dims(nd);
    std::vector<ModeFormatPack> mfp;
    for (int d = 0; d < nd; ++d) {
      dims[d] = (int)m.dims[d];
      extent[ix[d]] = (int)m.dims[d];
      mfp.push_back(m.levels[d] == 's' ? ModeFormat::Sparse
                                       : ModeFormat::Dense);
    }
    Tensor<double> A(std::string(1, char('A' + t)), dims, Format(mfp));
    if (m.is_dense()) {
      long size = 1;
      for (int d : dims)
        size *= d;
      std::vector<int> z(nd, 0);
      A.insert(z, 0.0);
      A.pack(); // allocate the dense buffer
      std::memcpy(A.getTacoTensorT()->vals, m.val.data(), (size_t)size * 8);
    } else {
      std::vector<int> idx(nd);
      long vi = 0;
      std::function<void(int, long)> rec = [&](int d, long fiber) {
        if (d == nd) {
          A.insert(idx, m.val[vi++]);
          return;
        }
        if (m.levels[d] == 's') {
          for (long p = m.lpos[d][fiber]; p < m.lpos[d][fiber + 1]; ++p) {
            idx[d] = (int)m.lcrd[d][p];
            rec(d + 1, p);
          }
        } else {
          for (int c = 0; c < (int)m.dims[d]; ++c) {
            idx[d] = c;
            rec(d + 1, d == 0 ? c : fiber);
          }
        }
      };
      rec(0, 0);
      A.pack();
    }
    T.push_back(std::move(A));
  }

  // ---- build the index expression  o(out) = A(..)*B(..)*...  ----
  auto accessOf = [&](int t) {
    std::vector<IndexVar> vs;
    for (char c : operands[t])
      vs.push_back(iv(c));
    return T[t](vs);
  };
  IndexExpr rhs = accessOf(0);
  for (int t = 1; t < nops; ++t)
    rhs = rhs * accessOf(t);

  std::vector<int> outdims;
  std::vector<ModeFormatPack> omf;
  for (char c : output) {
    outdims.push_back(extent[c]);
    omf.push_back(ModeFormat::Dense);
  }
  long osz = 1;
  for (int d : outdims)
    osz *= d;

  Tensor<double> o = output.empty() ? Tensor<double>("o")
                                    : Tensor<double>("o", outdims, Format(omf));
  if (output.empty()) {
    o() = rhs;
  } else {
    std::vector<IndexVar> ov;
    for (char c : output)
      ov.push_back(iv(c));
    o(ov) = rhs;
  }

  try {
    o.compile();
    o.assemble();
    o.compute(); // warmup (also fills the result we write)
  } catch (std::exception &e) {
    std::fprintf(stderr, "taco: cannot lower this contraction: %s\n", e.what());
    return 2;
  }

  const double *vals = (const double *)o.getStorage().getValues().getData();
  std::ofstream of(dir + "/R_taco.bin", std::ios::binary);
  of.write((const char *)vals, (size_t)osz * 8);
  of.close();

  for (int r = 0; r < K; ++r) {
    o.setNeedsAssemble(true);
    o.setNeedsCompute(true);
    double t0 = now_ms();
    o.assemble();
    double t1 = now_ms();
    o.compute();
    double t2 = now_ms();
    std::printf("%.4f %.4f %.4f\n", t1 - t0, t2 - t1, t2 - t0);
  }
  return 0;
}
