#pragma once
#include <algorithm>
#include <cstdio>
#include <fstream>
#include <functional>
#include <sstream>
#include <string>
#include <vector>

namespace mtxtns {

struct GenericTensor {
  int ndim = 2;
  std::vector<int64_t> dims; // extent per level
  std::string levels;        // 'd'/'s' per level
  std::vector<std::vector<int64_t>>
      lpos; // pos per level (empty if level dense)
  std::vector<std::vector<int32_t>>
      lcrd;                // crd per level (empty if level dense)
  std::vector<double> val; // row-major dense OR CSF leaf values

  bool is_dense() const { return levels.find('s') == std::string::npos; }
};

inline void build_csf(GenericTensor &m, int nd,
                      std::vector<std::vector<int32_t>> &coord,
                      std::vector<double> &val) {
  std::vector<int> ord(val.size());
  for (size_t i = 0; i < ord.size(); ++i)
    ord[i] = (int)i;
  std::sort(ord.begin(), ord.end(), [&](int a, int b) {
    for (int d = 0; d < nd; ++d)
      if (coord[d][a] != coord[d][b])
        return coord[d][a] < coord[d][b];
    return false;
  });
  m.levels = std::string("d") + std::string(nd - 1, 's');
  m.lpos.assign(nd, {});
  m.lcrd.assign(nd, {});
  m.val.clear();
  // emit sparse level d over the sorted range [lo,hi) sharing coords 0..d-1
  std::function<void(int, int, int)> rec = [&](int d, int lo, int hi) {
    m.lpos[d].push_back((int64_t)m.lcrd[d].size()); // fiber boundary
    int i = lo;
    while (i < hi) {
      int32_t cv = coord[d][ord[i]];
      int j = i;
      while (j < hi && coord[d][ord[j]] == cv)
        ++j; // [i,j) share coord d
      m.lcrd[d].push_back(cv);
      if (d + 1 < nd)
        rec(d + 1, i, j);
      else
        for (int t = i; t < j; ++t)
          m.val.push_back(val[ord[t]]); // leaf
      i = j;
    }
  };
  int ptr = 0, NNZ = (int)ord.size();
  for (int64_t row = 0; row < m.dims[0]; ++row) { // dense level 0: every row
    int lo = ptr;
    while (ptr < NNZ && coord[0][ord[ptr]] == row)
      ++ptr;
    rec(1, lo, ptr);
  }
  for (int d = 1; d < nd; ++d)
    m.lpos[d].push_back((int64_t)m.lcrd[d].size());
}

inline GenericTensor read(const std::string &base) {
  GenericTensor m;
  std::ifstream fmtx(base + ".mtx");
  if (fmtx) {
    std::string hdr;
    std::getline(fmtx, hdr);
    bool array = hdr.find("array") != std::string::npos;
    std::string line;
    do {
      std::getline(fmtx, line);
    } while (!line.empty() && line[0] == '%');
    std::istringstream hs(line);
    long r, c, nnz = 0;
    hs >> r >> c;
    m.ndim = 2;
    m.dims = {r, c};
    if (array) {
      m.levels = "dd";
      m.val.assign((size_t)r * c, 0.0);
      double v;
      for (long j = 0; j < c; ++j) // column-major on disk
        for (long i = 0; i < r; ++i) {
          fmtx >> v;
          m.val[(size_t)i * c + j] = v;
        }
    } else {
      hs >> nnz;
      std::vector<std::vector<int32_t>> coord(2);
      std::vector<double> val;
      long i, j;
      double v;
      while (fmtx >> i >> j >> v) {
        coord[0].push_back((int32_t)(i - 1));
        coord[1].push_back((int32_t)(j - 1));
        val.push_back(v);
      }
      build_csf(m, 2, coord, val);
    }
    return m;
  }
  std::ifstream ftns(base + ".tns");
  if (ftns) {
    int nd;
    ftns >> nd;
    m.ndim = nd;
    m.dims.resize(nd);
    for (int d = 0; d < nd; ++d)
      ftns >> m.dims[d];
    std::vector<std::vector<int32_t>> coord(nd);
    std::vector<double> val;
    std::string ln;
    std::getline(ftns, ln); // consume rest of dims line
    while (std::getline(ftns, ln)) {
      if (ln.empty())
        continue;
      std::istringstream ls(ln);
      int32_t x;
      std::vector<int32_t> idx(nd);
      for (int d = 0; d < nd; ++d) {
        ls >> x;
        idx[d] = x - 1;
      }
      double v;
      ls >> v;
      for (int d = 0; d < nd; ++d)
        coord[d].push_back(idx[d]);
      val.push_back(v);
    }
    build_csf(m, nd, coord, val);
    return m;
  }
  std::fprintf(stderr, "mtxtns: cannot open %s.{mtx,tns}\n", base.c_str());
  std::exit(1);
}

} // namespace mtxtns
