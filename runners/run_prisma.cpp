// prisma runner for the einsum experiment. Loads SHARED inputs (operand k ->
// <dir>/op<k>.pbm; sparse = CSR, dense = fmt0) plus an einsum string, plans the
// ContractionTree in-process with the C++ OptimalPlanner (ndp v1 DP), compiles
// ONCE via ExecutionEngine, writes R_prisma.bin, prints per-rep execution ms.
//   usage: run_prisma <datadir> <einsum> <N> [K=20]
#include "../common/loader.hpp"
#include "codegen/library.hpp"
#include "codegen/loop_gen.hpp"
#include "io/loader.hpp"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/OpenMP/OpenMPDialect.h"
#include "mlir/ExecutionEngine/ExecutionEngine.h"
#include "mlir/ExecutionEngine/OptUtils.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/InitAllDialects.h"
#include "mlir/InitAllPasses.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Target/LLVMIR/Dialect/Builtin/BuiltinToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/LLVMIR/LLVMToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/OpenMP/OpenMPToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Export.h"
#include "plan/estimator/cohen_opt.hpp"
#include "plan/estimator/dcstats.hpp"
#include "plan/plan.hpp"
#include "plan/planner.hpp"
#include "plan/scheduler.hpp"
#include "runtime/sparse_builder.h"
#include "llvm/ExecutionEngine/JITSymbol.h"
#include "llvm/ExecutionEngine/Orc/Core.h"
#include "llvm/ExecutionEngine/Orc/Shared/ExecutorAddress.h"
#include "llvm/ExecutionEngine/Orc/JITTargetMachineBuilder.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/Support/CodeGen.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Target/TargetMachine.h"
#include <dlfcn.h>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <functional>
#include <set>
#include <sstream>
#include <string>
#include <vector>
using namespace prisma;

// scf.parallel -> omp.parallel+wsloop (real threads; OMP_NUM_THREADS controls
// the count, 1 = serial). canonicalize drops the empty alloca_scope that
// convert-scf-to-openmp wraps the body in; llvm-request-c-wrappers must precede
// func lowering.
// canonicalize/cse/LICM run on the scf form (before scf->openmp/cf lowering)
// so the loops still carry structure: this hoists loop-invariant input loads
// and partial products out of the inner loop and folds redundant index math,
// which is what lets the LLVM backend vectorize/unroll the dense inner loops.
static const char *kPipe =
    "canonicalize,cse,func.func(convert-linalg-to-loops),"
    "func.func(loop-invariant-code-motion),canonicalize,cse,"
    "convert-scf-to-openmp,canonicalize,"
    "func.func(llvm-request-c-wrappers),expand-strided-metadata,"
    "finalize-memref-to-llvm,convert-scf-to-cf,convert-arith-to-llvm,"
    "convert-cf-to-llvm,convert-openmp-to-llvm,convert-func-to-llvm,"
    "reconcile-unrealized-casts";
// PRISMA_SERIAL: no-OpenMP pipeline + no libomp, for sandboxes whose aarch64
// JIT faults on the OpenMP runtime. Forces serial execution.
static const char *kPipeSerial =
    "canonicalize,cse,func.func(convert-linalg-to-loops),"
    "func.func(loop-invariant-code-motion),canonicalize,cse,"
    "convert-scf-to-cf,convert-arith-to-"
    "llvm,"
    "expand-strided-metadata,finalize-memref-to-llvm,convert-cf-to-llvm,"
    "func.func(llvm-request-c-wrappers),convert-func-to-llvm,"
    "reconcile-unrealized-casts";
struct Desc {
  void *a, *al;
  int64_t off, size, stride;
};
static std::vector<ir::Mode> modesOf(const std::string &f) {
  std::vector<ir::Mode> m;
  for (char c : f)
    m.push_back(c == 's' ? ir::Mode::Sparse : ir::Mode::Dense);
  return m;
}
static double now_ms() {
  using namespace std::chrono;
  return duration<double, std::milli>(steady_clock::now().time_since_epoch())
      .count();
}
// serial-JIT stubs for the FullMT kernel's omp_* calls (no libomp loaded);
// parallel builds resolve the real ones from libomp instead.
static int32_t rp_serial_tid() { return 0; }
static int32_t rp_serial_maxthreads() { return 1; }

int main(int argc, char **argv) {
  std::string dir = argv[1], einsum = argv[2];
  int N = atoi(argv[3]);
  int K = argc > 4 ? atoi(argv[4]) : 20;

  // argv[2] is the einsum ("ij,jk,kl->il"); the ContractionTree is planned
  // in-process below by the C++ OptimalPlanner (ndp v1 DP).
  size_t arrow = einsum.find("->");
  std::string output = einsum.substr(arrow + 2);
  std::vector<std::string> ops;
  {
    std::string lhs = einsum.substr(0, arrow);
    std::stringstream so(lhs);
    std::string t;
    while (std::getline(so, t, ','))
      ops.push_back(t);
  }
  std::vector<mtxtns::GenericTensor> mats(ops.size());
  for (size_t k = 0; k < ops.size(); ++k)
    mats[k] = mtxtns::read(dir + "/op" + std::to_string(k));

  // suite-sparse matrices may not be square
  std::map<char, int64_t> ext;
  for (char c : einsum)
    if (isalpha((unsigned char)c))
      ext[c] = N;
  for (size_t k = 0; k < ops.size(); ++k)
    for (size_t d = 0; d < ops[k].size() && d < mats[k].dims.size(); ++d)
      ext[ops[k][d]] = mats[k].dims[d];

  // per-operand per-level format is whatever the loaded matrix carries
  // (d.../d...s), so the input Tensors match the stored layout.
  std::vector<std::string> fmt;
  for (auto &m : mats)
    fmt.push_back(m.levels);

  ir::ContractionTree tree;
  for (size_t k = 0; k < ops.size(); ++k) {
    std::vector<int64_t> sz;
    for (char c : ops[k])
      sz.push_back(ext[c]);
    tree.inputs.push_back(
        ir::Tensor{sz, modesOf(fmt[k]),
                   std::vector<ir::Index>(ops[k].begin(), ops[k].end())});
  }
  {
    // ---- in-process C++ planner: operands -> DcStats estimator ->
    // OptimalPlanner
    std::map<char, int> cid;
    int G = 0;
    for (char c : einsum)
      if (isalpha((unsigned char)c) && !cid.count(c))
        cid[c] = G++;
    std::vector<int64_t> dims(G);
    std::vector<ir::Index> idToChar(G);
    for (auto &kv : cid) {
      dims[kv.second] = ext[kv.first];
      idToChar[kv.second] = kv.first;
    }
    std::vector<int32_t> out_ids;
    for (char c : output)
      out_ids.push_back(cid[c]);
    std::vector<int> outv(out_ids.begin(), out_ids.end());
    std::vector<std::vector<int>> opIdx;
    std::vector<format::ModeType> inFmt;
    std::vector<plan::Operand> operands;
    for (size_t k = 0; k < ops.size(); ++k) {
      std::vector<int> ii;
      std::vector<int32_t> ids;
      for (char c : ops[k]) {
        ii.push_back(cid[c]);
        ids.push_back(cid[c]);
      }
      opIdx.push_back(ii);
      inFmt.push_back(mats[k].is_dense() ? format::ModeType::Dense
                                         : format::ModeType::Sparse);
      operands.push_back(io::to_operand(mats[k].ndim, mats[k].dims,
                                        mats[k].levels, mats[k].lpos,
                                        mats[k].lcrd, ids));
    }
    // ESTIMATOR=cohen uses the sampling (KMV) estimator; anything else
    // (default) uses the exact density-bound full-dc estimator. Both feed the
    // same OptimalPlanner est(OpSet,IdxSet) closure, so the DP cost model AND
    // the per-level format decider see whichever one is selected.
    const char *estEnv = getenv("ESTIMATOR");
    bool useCohen = estEnv && std::string(estEnv) == "cohen";
    int nops = (int)ops.size();
    // Time the planner: estimator construction + OptimalPlanner::tree() (the DP
    // drives every est() call, so the delta between estimators IS the nnz-
    // estimation cost). A FRESH estimator each rep -- cohen builds its sketches
    // lazily and dc memoizes, so reuse would hide that cost -- and only the
    // chosen estimator is constructed inside the timed region. Min over reps
    // for a stable number; the plan is deterministic, so every rep yields it.
    double plan_ms = 1e18, cost = 0;
    ir::ContractionTree planned;
    int planReps = getenv("PLAN_REPS") ? atoi(getenv("PLAN_REPS")) : 3;
    if (planReps < 1) planReps = 1;
    // estimated output nnz, read from the estimator the planner already built
    double est_out = 0;
    plan::OpSet fullOps = ((plan::OpSet)1 << nops) - 1;
    plan::IdxSet outMask = 0;
    for (int id : out_ids)
      outMask |= (plan::IdxSet)1 << id;
    for (int it = 0; it < planReps; ++it) {
      double _pt0 = now_ms();
      ir::ContractionTree t;
      double c = 0;
      if (useCohen) {
        plan::estimator::opt::CohenEstimatorOpt cohen(operands, dims, 2048, 1,
                                                      true);
        auto est = [&](plan::OpSet m, plan::IdxSet tt) -> double {
          std::vector<int> ids;
          for (int i = 0; i < nops; ++i)
            if ((m >> i) & 1)
              ids.push_back(i);
          std::vector<int32_t> tgt;
          for (int cc = 0; cc < G; ++cc)
            if ((tt >> cc) & 1)
              tgt.push_back((int32_t)cc);
          return cohen.estimate(ids, tgt);
        };
        plan::OptimalPlanner planner(opIdx, outv, dims, inFmt, est);
        t = planner.tree(tree.inputs, idToChar);
        c = planner.cost();
        if (it == 0)
          est_out = est(fullOps, outMask);
      } else {
        plan::estimator::dc::DcStatsEstimator dc(operands, out_ids, dims);
        auto est = [&](plan::OpSet m, plan::IdxSet tt) {
          return dc.est(m, tt);
        };
        plan::OptimalPlanner planner(opIdx, outv, dims, inFmt, est);
        t = planner.tree(tree.inputs, idToChar);
        c = planner.cost();
        if (it == 0)
          est_out = est(fullOps, outMask);
      }
      double dt = now_ms() - _pt0;
      if (dt < plan_ms)
        plan_ms = dt;
      if (it == 0) {
        planned = std::move(t);
        cost = c;
      }
    }
    tree.nodes = std::move(planned.nodes);
    fprintf(stderr, "[rp] planner(%s): cost=%.3g, %zu nodes, plan_ms=%.4f\n",
            useCohen ? "cohen" : "full-dc", cost, tree.nodes.size(), plan_ms);
    fprintf(stderr, "[rp] est_out_nnz=%.0f\n", est_out);
  }

  // plan summary (expr_render format): leaves A,B,C..., each node rendered
  // "(child*child*...)" + its per-level output format ("ds"/"dd"/"ss"), e.g.
  // "((A*B*C)ds*D)dd". Printed to stderr for the harness's `summary` column.
  {
    static const char *NM =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
    int nleaf = (int)tree.inputs.size();
    std::function<std::string(int)> rend = [&](int pos) -> std::string {
      if (pos < nleaf)
        return pos < 52 ? std::string(1, NM[pos]) : "#" + std::to_string(pos);
      const ir::Node &nd = tree.nodes[pos - nleaf];
      std::string s = "(";
      for (size_t i = 0; i < nd.operands.size(); ++i) {
        if (i)
          s += "*";
        s += rend(nd.operands[i]);
      }
      s += ")";
      if (nd.output_format.empty())
        s += "[]"; // rank-0 scalar reduction: no levels, so no d/s format
      else
        for (ir::Mode m : nd.output_format)
          s += (m == ir::Mode::Sparse ? 's' : 'd');
      return s;
    };
    std::string summary =
        tree.nodes.empty() ? "" : rend(nleaf + (int)tree.nodes.size() - 1);
    fprintf(stderr, "[rp] summary: %s\n", summary.c_str());
  }

  // dump prisma's REAL per-node loop order (plan::schedule) + output format, so
  // the reported plan shows ordering+formats faithfully (not an inferred
  // order).
  {
    std::vector<ir::Tensor> tape;
    tape.reserve(ops.size() + tree.nodes.size());
    for (auto &t : tree.inputs)
      tape.push_back(t);
    std::ofstream pf(dir + "/prisma_plan.txt");
    for (size_t ni = 0; ni < tree.nodes.size(); ++ni) {
      ir::Node &nd = tree.nodes[ni];
      ir::Contraction c;
      for (int op : nd.operands)
        c.operands.push_back(&tape[op]);
      c.output = nd.output;
      c.contracted = nd.contracted;
      std::vector<ir::Index> order = plan::schedule(c);
      std::string os(order.begin(), order.end()),
          oi(nd.output.begin(), nd.output.end());
      std::string ins;
      for (int op : nd.operands) {
        if (!ins.empty())
          ins += "*";
        ins += std::to_string(op);
      }
      char f = nd.output_format.empty()
                   ? 'd'
                   : (nd.output_format[0] == ir::Mode::Sparse ? 's' : 'd');
      pf << "node " << (ops.size() + ni) << " in=" << ins << " out=" << oi
         << " order=" << os << " fmt=" << f << "\n";
      std::vector<int64_t> osz;
      for (char cc : nd.output)
        osz.push_back(ext[cc]);
      tape.push_back(ir::Tensor{
          osz, nd.output_format,
          std::vector<ir::Index>(nd.output.begin(), nd.output.end())});
    }
  }

  mlir::DialectRegistry reg;
  mlir::MLIRContext ctx(reg);
  ctx.loadAllAvailableDialects();
  codegen::Library lib;
  bool serialJit = getenv("PRISMA_SERIAL");
  bool hoist = !getenv("NOHOIST");
  bool parallel = !serialJit;
  bool assemble = !serialJit;
  bool fullmt = false;
  ir::Plan irplan = ir::parse(tree, hoist, parallel, assemble, true, fullmt);
  if (getenv("DUMP_IR")) { // print the loop-IR and exit (no timing)
    int ki = 0;
    for (auto &k : irplan.kernels) {
      std::cout << "===== kernel " << ki++ << "  [" << k.kernel_name()
                << "]  result(";
      for (char c : k.result->indices)
        std::cout << c;
      std::cout << ") =====\n";
      for (auto *s : k.body)
        s->print(0);
    }
    return 0;
  }
  double _rpt0 = now_ms();
  static const bool once = [] {
    llvm::InitializeNativeTarget();
    llvm::InitializeNativeTargetAsmPrinter();
    mlir::registerAllPasses();
    return true;
  }();
  (void)once;
  // libomp provides the __kmpc_* symbols the OpenMP lowering calls; override
  // the path per platform with LIBOMP_PATH (x86 Docker vs aarch64 sandbox).
  const char *ompEnv = getenv("LIBOMP_PATH");
  std::string ompPath =
      ompEnv ? ompEnv : "/usr/lib/aarch64-linux-gnu/libomp.so.5";
  using Fn =
      void (*)(void *, void *, void *, void *, void *, void *, void *, void *,
               void *, void *, void *, void *, void *, void *, void *, void *);
  auto compileFn = [&](ir::Plan &pl,
                       std::unique_ptr<mlir::ExecutionEngine> &keep) -> Fn {
    codegen::MLIRGen gen(ctx);
    mlir::ModuleOp mod = gen.lowerPlan(pl, lib);
    if (getenv("DUMP_MLIR")) {
      fprintf(stderr, "===== prisma MLIR (as emitted by lowerPlan) =====\n");
      mod.print(llvm::errs());
    }
    mod.getContext()->getOrLoadDialect<mlir::omp::OpenMPDialect>();
    mlir::registerBuiltinDialectTranslation(*mod.getContext());
    mlir::registerLLVMDialectTranslation(*mod.getContext());
    mlir::registerOpenMPDialectTranslation(*mod.getContext());
    mlir::PassManager pm(mod.getContext());
    if (failed(mlir::parsePassPipeline(serialJit ? kPipeSerial : kPipe, pm)) ||
        failed(pm.run(mod))) {
      fprintf(stderr, "pipeline\n");
      exit(1);
    }
    // Re-apply llvm.noalias on the *lowered* llvm.func pointer arguments. The
    // noalias we set on the memref arguments in loop_gen is dropped by
    // finalize-memref-to-llvm (the descriptor is flattened into scalar pointer
    // args that don't inherit it), so without this the final LLVM IR has no
    // noalias and the loop-access analysis bails ("cannot identify array
    // bounds"), leaving dense inner loops scalar. Sound here: each tensor is a
    // distinct allocation accessed through its own aligned pointer, and the
    // duplicated allocated pointer is never dereferenced (operands are never
    // freed). Skipped under NO_NOALIAS to match loop_gen's ablation switch.
    if (!getenv("NO_NOALIAS")) {
      mod.walk([](mlir::LLVM::LLVMFuncOp f) {
        if (f.isExternal()) return;
        auto unit = mlir::UnitAttr::get(f.getContext());
        for (unsigned i = 0, n = f.getNumArguments(); i < n; ++i)
          if (mlir::isa<mlir::LLVM::LLVMPointerType>(f.getArgument(i).getType()))
            f.setArgAttr(i, mlir::LLVM::LLVMDialect::getNoAliasAttrName(), unit);
      });
    }
    if (getenv("DUMP_MLIR")) {
      fprintf(stderr, "\n===== prisma MLIR (lowered to LLVM dialect) =====\n");
      mod.print(llvm::errs());
      if (getenv("DUMP_MLIR_EXIT")) exit(0);
    }
    // PRISMA_AOT: compile the very same lowered module ahead-of-time with an
    // external compiler (clang -O3 -march=native by default -- TACO's exact
    // toolchain) into a shared object, then dlopen it, instead of the in-process
    // MLIR JIT. This isolates "is the residual gap the JIT's codegen or prisma's
    // emitted code?": if AOT matches TACO, the JIT pipeline is the culprit; if it
    // is still behind, the generated kernel is. Everything downstream (input
    // binding, timing, oracle check) is shared with the JIT path.
    if (getenv("PRISMA_AOT")) {
      static llvm::LLVMContext aotCtx;
      auto llmod = mlir::translateModuleToLLVMIR(mod, aotCtx);
      if (!llmod) {
        fprintf(stderr, "aot: translate to LLVM IR failed\n");
        exit(1);
      }
      std::string dir = getenv("PRISMA_AOT_DIR") ? getenv("PRISMA_AOT_DIR")
                                                 : std::string("/tmp");
      std::string ll = dir + "/prisma_aot.ll";
      std::string so = dir + "/prisma_aot.so";
      {
        std::error_code ec;
        llvm::raw_fd_ostream os(ll, ec);
        if (ec) {
          fprintf(stderr, "aot: cannot write %s: %s\n", ll.c_str(),
                  ec.message().c_str());
          exit(1);
        }
        llmod->print(os, nullptr);
      }
      // Serial kernels need omp_get_thread_num/max_threads stubs (the JIT path
      // registers them in-process); OpenMP kernels link the real libomp instead.
      std::string extra;
      if (serialJit) {
        std::string stub = dir + "/prisma_aot_stub.c";
        FILE *f = fopen(stub.c_str(), "w");
        fputs("int omp_get_thread_num(void){return 0;}\n"
              "int omp_get_max_threads(void){return 1;}\n",
              f);
        fclose(f);
        extra = stub;
      } else {
        extra = ompPath; // link the real OpenMP runtime
      }
      const char *cc = getenv("PRISMA_AOT_CC");
      const char *fl = getenv("PRISMA_AOT_FLAGS");
      std::string cmd = std::string(cc ? cc : "clang-21") + " " +
                        std::string(fl ? fl : "-O3 -march=native") +
                        " -fPIC -shared " + ll + " " + extra + " -o " + so;
      fprintf(stderr, "[rp] AOT compile: %s\n", cmd.c_str());
      if (system(cmd.c_str()) != 0) {
        fprintf(stderr, "aot: external compile failed\n");
        exit(1);
      }
      void *h = dlopen(so.c_str(), RTLD_NOW | RTLD_GLOBAL);
      if (!h) {
        fprintf(stderr, "aot: dlopen failed: %s\n", dlerror());
        exit(1);
      }
      void *sym = dlsym(h, "_mlir_ciface_plan");
      if (!sym) {
        fprintf(stderr, "aot: dlsym _mlir_ciface_plan failed\n");
        exit(1);
      }
      return reinterpret_cast<Fn>(sym); // h intentionally leaked (process exits)
    }
    mlir::ExecutionEngineOptions opts;
    // Build a TargetMachine for the host so the LLVM optimizer sees the real
    // CPU's features (NEON/AVX) and scheduling model. With a null target machine
    // the transformer runs with a no-op TargetTransformInfo and never vectorizes
    // or tunes for the host; -O3 then matches what clang -O3 -march=native gives
    // TACO's generated kernels. tm must outlive create() (used by the transformer
    // during JIT compilation), so it is declared in the enclosing scope below.
    static std::unique_ptr<llvm::TargetMachine> tm = [] {
      if (auto tmbOr = llvm::orc::JITTargetMachineBuilder::detectHost())
        if (auto tmOr = tmbOr->createTargetMachine())
          return std::move(*tmOr);
      return std::unique_ptr<llvm::TargetMachine>{};
    }();
    // transformer is a non-owning function_ref; keep the std::function alive
    // through create() (a dangling temporary faults the aarch64 JIT under PAC).
    auto transformer = mlir::makeOptimizingTransformer(/*optLevel=*/3,
                                                       /*sizeLevel=*/0, tm.get());
    opts.transformer = transformer;
    if (tm)
      opts.jitCodeGenOptLevel = llvm::CodeGenOptLevel::Aggressive;
    llvm::SmallVector<llvm::StringRef> libs{ompPath};
    if (!serialJit)
      opts.sharedLibPaths = libs;
    auto eng = mlir::ExecutionEngine::create(mod, opts);
    // serial JIT has no libomp: supply omp_get_thread_num (tid 0) so the FullMT
    // kernel resolves. Parallel builds get the real one from libomp instead.
    if (serialJit)
      (*eng)->registerSymbols([](llvm::orc::MangleAndInterner mangle) {
        llvm::orc::SymbolMap m;
        m[mangle("omp_get_thread_num")] = {
            llvm::orc::ExecutorAddr::fromPtr(&rp_serial_tid),
            llvm::JITSymbolFlags::Exported};
        m[mangle("omp_get_max_threads")] = {
            llvm::orc::ExecutorAddr::fromPtr(&rp_serial_maxthreads),
            llvm::JITSymbolFlags::Exported};
        return m;
      });
    auto fp = (*eng)->lookup("_mlir_ciface_plan");
    if (!fp) {
      fprintf(stderr, "lookup fail\n");
      exit(1);
    }
    keep = std::move(*eng);
    return reinterpret_cast<Fn>(*fp);
  };
  fprintf(stderr, "[rp] lowering + JIT (assemble=%d fullmt=%d)...\n", assemble,
          fullmt);
  std::unique_ptr<mlir::ExecutionEngine> engTotal;
  Fn fn = compileFn(irplan, engTotal);
  // d...ds (dense-outer, single sparse leaf) FINAL output: the only shape whose
  // symbolic phase we isolate / that the per-thread merge path densifies here.
  bool dds = false;
  bool mtout = false; // dense-outer + sparse-suffix root (FullMT merge path)
  if (!tree.nodes.empty()) {
    auto &f = tree.nodes.back().output_format;
    int ns = 0;
    for (auto m : f)
      if (m == ir::Mode::Sparse)
        ns++;
    dds = (ns == 1 && !f.empty() && f.back() == ir::Mode::Sparse);
    if (!f.empty() && f[0] == ir::Mode::Dense) {
      int first = -1;
      for (int i = 0; i < (int)f.size(); i++)
        if (f[i] == ir::Mode::Sparse) {
          first = i;
          break;
        }
      mtout = first >= 0;
      for (int i = first; first >= 0 && i < (int)f.size(); i++)
        if (f[i] != ir::Mode::Sparse)
          mtout = false;
    }
  }
  // count sparse-output nodes: the emitNumeric=false `fnAsm` plan drops EVERY
  // Numeric kernel, which is only safe when the sole sparse node is the final
  // output (any sparse intermediate would then be left unbridged -> crash).
  int sparseNodes = 0;
  for (auto &nd : tree.nodes) {
    for (ir::Mode m : nd.output_format)
      if (m == ir::Mode::Sparse) {
        sparseNodes++;
        break;
      }
  }
  // assemble mode: `fn` is the full two-phase pipeline (symbolic structure ->
  // sb_assemble -> PARALLEL numeric fill). Build the symbolic-only plan (to
  // time the symbolic pass directly: ta; compute = total - ta) ONLY when the
  // final output is d...ds AND it is the only sparse node. Otherwise time total
  // only.
  std::unique_ptr<mlir::ExecutionEngine> engAsm;
  Fn fnAsm = nullptr;
  if (assemble && dds && sparseNodes == 1) {
    ir::Plan irAsm =
        ir::parse(tree, hoist, parallel, true, /*emitNumeric=*/false);
    fnAsm = compileFn(irAsm, engAsm);
  }
  fprintf(stderr,
          "[rp] JIT ready (%.0f ms), binding inputs + executing %d reps...\n",
          now_ms() - _rpt0, K);

  // binding order: first-seen input tape positions across nodes
  int nIn = (int)ops.size();
  std::vector<int> bindOrder;
  std::set<int> seen;
  for (auto &nd : tree.nodes)
    for (int p : nd.operands)
      if (p < nIn && seen.insert(p).second)
        bindOrder.push_back(p);

  int64_t osz = 1;
  for (char c : output)
    osz *= ext[c];
  // NO_RESULT: skip the dense N^3 densify + R_prisma.bin dump (verification
  // only) for SPARSE outputs, so compute can be timed at sizes where a dense
  // result would not fit in RAM (e.g. N=1024 jkl = 8.6 GB). Correctness is
  // verified separately at smaller N.
  bool noResult = getenv("NO_RESULT");
  bool sparseOutEarly = false;
  if (!tree.nodes.empty())
    for (ir::Mode m : tree.nodes.back().output_format)
      if (m == ir::Mode::Sparse)
        sparseOutEarly = true;
  bool skipResult = noResult && sparseOutEarly;
  std::vector<double> R((size_t)(skipResult ? 1 : osz), 0.0);
  std::vector<Desc> descs;
  descs.reserve(32);
  for (int p : bindOrder) {
    mtxtns::GenericTensor &m = mats[p];
    if (m.is_dense()) {
      descs.push_back(
          {m.val.data(), m.val.data(), 0, (int64_t)m.val.size(), 1});
    } else {
      // one (pos,crd) pair per SPARSE level, in level order, then the value
      // leaf — matching the compiler's per-level {Dense,Sparse} tensor memref
      // ABI.
      for (int d = 0; d < m.ndim; ++d)
        if (m.levels[d] == 's') {
          descs.push_back({m.lpos[d].data(), m.lpos[d].data(), 0,
                           (int64_t)m.lpos[d].size(), 1});
          descs.push_back({m.lcrd[d].data(), m.lcrd[d].data(), 0,
                           (int64_t)m.lcrd[d].size(), 1});
        }
      descs.push_back(
          {m.val.data(), m.val.data(), 0, (int64_t)m.val.size(), 1});
    }
  }
  // sparse final output -> a caller-owned CSF builder (densified back into R);
  // dense output -> the usual memref descriptor. Decide from the per-level
  // `levels` (any sparse level => the compiler emits a CSF builder) so the ABI
  // matches lowerPlan; fall back to the scalar `fmt` only when `levels` absent.
  bool sparseOut = false;
  if (!tree.nodes.empty())
    for (ir::Mode m : tree.nodes.back().output_format)
      if (m == ir::Mode::Sparse)
        sparseOut = true;
  int orank = (int)output.size();
  int outIdx = (int)descs.size();
  Desc Rdesc{R.data(), R.data(), 0, (int64_t)R.size(), 1};
  void *p[16] = {nullptr};
  for (size_t i = 0; i < descs.size() && i < 16; ++i)
    p[i] = &descs[i];
  p[outIdx] = &Rdesc;
  auto invoke = [&] {
    fn(p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9], p[10], p[11],
       p[12], p[13], p[14], p[15]);
  };
  // row-major strides for the (rank-generic) output
  std::vector<int64_t> stride(orank, 1);
  for (int k = orank - 2; k >= 0; --k)
    stride[k] = stride[k + 1] * ext[output[k + 1]];

  auto densify = [&](SparseBuilder *b) { // rank-generic CSF -> dense R
    std::fill(R.begin(), R.end(), 0.0);
    const double *v = sb_val(b);
    std::vector<const int32_t *> crd(orank);
    std::vector<const int64_t *> pos(orank, nullptr);
    for (int d = 0; d < orank; ++d) {
      crd[d] = sb_crd(b, d);
      if (d)
        pos[d] = sb_pos(b, d);
    }
    int64_t rows = sb_level_size(b, 0);
    std::function<void(int, int64_t, int64_t)> rec = [&](int d, int64_t fib,
                                                         int64_t off) {
      if (d == orank) {
        R[(size_t)off] = v[fib];
        return;
      }
      int64_t lo = d == 0 ? 0 : pos[d][fib];
      int64_t hi = d == 0 ? rows : pos[d][fib + 1];
      for (int64_t q = lo; q < hi; ++q)
        rec(d + 1, q, off + (int64_t)crd[d][q] * stride[d]);
    };
    rec(0, 0, 0);
  };

  if (fullmt && mtout) {
    // per-thread SparseBuilders: kernel appends to sub-builder
    // omp_get_thread_num(); sb_mt_merge concatenates them. No symbolic pass ->
    // total = parallel emit + merge.
    int nthreads = 1;
    if (const char *t = getenv("OMP_NUM_THREADS"))
      nthreads = std::max(1, atoi(t));
    auto run1mt = [&](bool dense) -> double { // time one emit + merge (ms)
      SparseBuilderMT *m = sb_new_mt(orank, nthreads);
      p[outIdx] = (void *)m;
      double t0 = now_ms();
      fn(p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9], p[10],
         p[11], p[12], p[13], p[14], p[15]);
      SparseBuilder *merged = sb_mt_merge(m); // concat per-thread CSFs
      double dt = now_ms() - t0;
      if (dense && !skipResult)
        densify(merged); // rank-generic CSF -> dense R
      sb_free_mt(m);
      return dt;
    };
    run1mt(true); // warm; R holds the output
    if (!skipResult) {
      std::ofstream of(dir + "/R_prisma.bin", std::ios::binary);
      of.write((const char *)R.data(), osz * 8);
    }
    fprintf(stderr,
            "[rp] warm done (%.0f ms), timing %d reps (total = parallel emit + "
            "merge)...\n",
            now_ms() - _rpt0, K);
    for (int r = 0; r < K; ++r)
      printf("%.4f\n", run1mt(false)); // one total per rep (emit + merge)
    return 0;
  }
  if (assemble && dds) {
    int leaf = orank - 1;
    int64_t nfib = 1;
    for (int d = 0; d < leaf; ++d)
      nfib *= ext[output[d]];
    auto densifyAsm =
        [&](SparseBuilder *b) { // dense-fiber container -> dense R
          std::fill(R.begin(), R.end(), 0.0);
          const int64_t *pos = sb_pos(b, leaf);
          const int32_t *crd = sb_crd(b, leaf);
          const double *v = sb_val(b);
          for (int64_t fdx = 0; fdx < nfib; ++fdx) {
            int64_t base = 0, rem = fdx;
            for (int d = leaf - 1; d >= 0; --d) {
              int64_t sz = ext[output[d]];
              base += (rem % sz) * stride[d];
              rem /= sz;
            }
            for (int64_t q = pos[fdx]; q < pos[fdx + 1]; ++q)
              R[(size_t)(base + (int64_t)crd[q] * stride[leaf])] = v[q];
          }
        };
    auto run1 = [&](Fn f,
                    bool dense) -> double { // fresh builder, time one call (ms)
      SparseBuilder *b = sb_new(orank);
      p[outIdx] = (void *)b;
      double t0 = now_ms();
      f(p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9], p[10],
        p[11], p[12], p[13], p[14], p[15]);
      double dt = now_ms() - t0;
      if (dense && !skipResult)
        densifyAsm(b);
      sb_free(b);
      return dt;
    };
    run1(fn, true); // warm
    if (fnAsm)
      run1(fnAsm, false); // warm the symbolic-only plan
    run1(fn, true);       // R holds the full assembled output
    if (!skipResult) {
      std::ofstream of(dir + "/R_prisma.bin", std::ios::binary);
      of.write((const char *)R.data(), osz * 8);
    }
    fprintf(stderr, "[rp] warm done (%.0f ms), timing %d reps (%s)...\n",
            now_ms() - _rpt0, K, fnAsm ? "symbolic compute total" : "total");
    for (int r = 0; r < K; ++r) {
      double tt = run1(fn, false); // total = symbolic structure + numeric
      if (fnAsm) {
        double ta = run1(fnAsm, false); // symbolic structure only (no values)
        printf("%.4f %.4f %.4f\n", ta, tt - ta, tt); // symbolic  compute  total
      } else {
        printf("%.4f\n", tt); // sparse intermediates: total only
      }
    }
    return 0;
  }

  SparseBuilder *sb = nullptr;
  auto call = [&] {
    if (sparseOut) { // fresh builder each run (append accumulates)
      if (sb)
        sb_free(sb);
      sb = sb_new(orank);
      p[outIdx] = (void *)sb;
      invoke();
      if (!skipResult)
        densify(sb);
    } else {
      std::fill(R.begin(), R.end(), 0.0);
      invoke();
    }
  };
  call(); // warm
  fprintf(stderr, "[rp] warm done (%.0f ms total), timing %d reps...\n",
          now_ms() - _rpt0, K);
  if (!skipResult) {
    std::ofstream of(dir + "/R_prisma.bin", std::ios::binary);
    of.write((const char *)R.data(), osz * 8);
  }
  for (int r = 0; r < K; ++r) { // print EVERY execution (one ms per line)
    double t0 = now_ms();
    call();
    printf("%.4f\n", now_ms() - t0);
  }
  return 0;
}
