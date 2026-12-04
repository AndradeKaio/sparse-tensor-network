#pragma once
#include "../../common/loader.hpp"
#include "taco.h"
#include <cstring>
#include <functional>
#include <string>
#include <vector>

namespace saload {
inline taco::Tensor<double> load(const std::string &dir, int k,
                                 const std::string &ix,
                                 const std::string &name) {
  mtxtns::GenericTensor m = mtxtns::read(dir + "/op" + std::to_string(k));
  int nd = (int)ix.size();
  std::vector<int> dims(nd);
  std::vector<taco::ModeFormatPack> mfp;
  for (int d = 0; d < nd; ++d) {
    dims[d] = (int)m.dims[d];
    mfp.push_back(m.levels[d] == 's' ? taco::ModeFormat::Sparse
                                     : taco::ModeFormat::Dense);
  }
  taco::Tensor<double> A(name, dims, taco::Format(mfp));
  if (m.is_dense()) {
    long size = 1;
    for (int d : dims)
      size *= d;
    std::vector<int> z(nd, 0);
    A.insert(z, 0.0);
    A.pack();
    std::memcpy(A.getTacoTensorT()->vals, m.val.data(), (size_t)size * 8);
  } else {
    std::vector<int> idx(nd);
    long vi = 0;
    std::function<void(int, long)> rec = [&](int d, long fiber) {
      if (d == nd) {
        A.insert(idx, m.val[vi++]);
        return;
      }
      if (m.levels[d] == 's')
        for (long p = m.lpos[d][fiber]; p < m.lpos[d][fiber + 1]; ++p) {
          idx[d] = (int)m.lcrd[d][p];
          rec(d + 1, p);
        }
      else
        for (int c = 0; c < (int)m.dims[d]; ++c) {
          idx[d] = c;
          rec(d + 1, d == 0 ? c : fiber);
        }
    };
    rec(0, 0);
    A.pack();
  }
  return A;
}
} // namespace saload
