#include "codegen/library.hpp"
#include "codegen/loop_gen.hpp"
#include "io/loader.hpp"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/OpenMP/OpenMPDialect.h"
#include "mlir/ExecutionEngine/ExecutionEngine.h"
#include "mlir/ExecutionEngine/OptUtils.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/InitAllPasses.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Target/LLVMIR/Dialect/Builtin/BuiltinToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/LLVMIR/LLVMToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/OpenMP/OpenMPToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Export.h"
#include "passes/fusion.hpp"
#include "runtime/allocator.hpp"
#include "scheduling/cost-model/planner.hpp"
#include "scheduling/estimator/cohen_opt.hpp"
#include "scheduling/estimator/dcstats.hpp"
#include "scheduling/plan.hpp"
#include "scheduling/scheduler.hpp"
#include "llvm/ExecutionEngine/JITSymbol.h"
#include "llvm/ExecutionEngine/Orc/Core.h"
#include "llvm/ExecutionEngine/Orc/JITTargetMachineBuilder.h"
#include "llvm/ExecutionEngine/Orc/Shared/ExecutorAddress.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/Support/CodeGen.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Target/TargetMachine.h"
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <vector>

using namespace prisma;

static double now_ms() {
  using namespace std::chrono;
  return duration<double, std::milli>(steady_clock::now().time_since_epoch())
      .count();
}

static const char *kParallelPipeline =
    "canonicalize,cse,func.func(convert-linalg-to-loops),"
    "func.func(loop-invariant-code-motion),canonicalize,cse,"
    "convert-scf-to-openmp,canonicalize,"
    "func.func(llvm-request-c-wrappers),expand-strided-metadata,"
    "finalize-memref-to-llvm,convert-scf-to-cf,convert-arith-to-llvm,"
    "convert-cf-to-llvm,convert-openmp-to-llvm,convert-func-to-llvm,"
    "reconcile-unrealized-casts";

struct MemRefDesc {
  void *allocated, *aligned;
  int64_t offset, size, stride;
};

using KernelFn = void (*)(void *, void *, void *, void *, void *, void *,
                          void *, void *, void *, void *, void *, void *,
                          void *, void *, void *, void *);

static std::vector<tensor::Tensor> read_tensors(const std::string &dir,
                                                int nops) {
  std::vector<tensor::Tensor> tensors;
  tensors.reserve(nops);
  for (int k = 0; k < nops; ++k)
    tensors.push_back(io::read(dir + "/op" + std::to_string(k)));
  return tensors;
}

static scheduling::Contraction
build_contraction(const std::vector<std::string> &ops,
                  const std::string &output,
                  std::vector<tensor::Tensor> &tensors) {
  std::map<char, int> cid;
  int G = 0;
  auto add = [&](char c) {
    if (!cid.count(c))
      cid[c] = G++;
  };
  for (const auto &op : ops)
    for (char c : op)
      add(c);
  for (char c : output)
    add(c);

  scheduling::Contraction c;
  for (char ch : output)
    c.output.push_back(cid[ch]);
  for (size_t k = 0; k < ops.size(); ++k) {
    std::vector<ir::Index> ii;
    for (char ch : ops[k])
      ii.push_back(cid[ch]);
    c.operands.push_back({ii, &tensors[k]});
  }
  std::set<int> out(c.output.begin(), c.output.end());
  std::set<int> all;
  for (const auto &op : c.operands)
    for (int id : op.indices)
      all.insert(id);
  for (int id : all)
    if (!out.count(id))
      c.contracted.push_back(id);
  return c;
}

struct Args {
  std::string data;
  std::string expr;
  std::string formats;
  std::string backend = "jit";
  int n = 0;
  int reps = 15;
  std::string estimator = "dc";
  int cohen_k = 2048;
  bool fusion = false;
  bool concordant = false;
  bool blas = false;
  int threads = 1;
  bool verify = false;
  bool show_times = false;
  bool dump = false;
};

static Args parse_args(int argc, char *argv[]) {
  Args a;
  for (int i = 1; i < argc; ++i) {
    std::string f = argv[i];
    auto val = [&] { return std::string(argv[++i]); };
    if (f == "--data")
      a.data = val();
    else if (f == "--expr")
      a.expr = val();
    else if (f == "--formats")
      a.formats = val();
    else if (f == "--backend")
      a.backend = val();
    else if (f == "--n")
      a.n = std::stoi(val());
    else if (f == "--reps")
      a.reps = std::stoi(val());
    else if (f == "--estimator")
      a.estimator = val();
    else if (f == "--cohen-k")
      a.cohen_k = std::stoi(val());
    else if (f == "--fusion")
      a.fusion = true;
    else if (f == "--concordant")
      a.concordant = true;
    else if (f == "--blas")
      a.blas = true;
    else if (f == "--threads")
      a.threads = std::stoi(val());
    else if (f == "--verify")
      a.verify = true;
    else if (f == "--show-times")
      a.show_times = true;
    else if (f == "--dump")
      a.dump = true;
  }
  return a;
}

static std::function<double(scheduling::OpSet, scheduling::IdxSet)>
get_estimator(const std::string &name,
              const std::vector<scheduling::Operand> &operands,
              const std::vector<int> &output, const std::vector<int64_t> &dims,
              int cohen_k) {
  if (name == "cohen") {
    auto cohen =
        std::make_shared<scheduling::estimator::opt::CohenEstimatorOpt>(
            operands, dims, cohen_k, 1, true);
    return [cohen](scheduling::OpSet operand_set, scheduling::IdxSet target) {
      return cohen->estimate(operand_set, target);
    };
  }
  auto dc = std::make_shared<scheduling::estimator::dc::DcStatsEstimator>(
      operands, output, dims);
  return [dc](scheduling::OpSet operand_set, scheduling::IdxSet target) {
    return dc->estimate(operand_set, target);
  };
}

static void convert_inputs(std::vector<tensor::Tensor> &tensors,
                           const std::vector<std::string> &formats) {
  for (size_t k = 0; k < tensors.size(); k++)
    if (!tensors[k].is_dense())
      io::convert_to_csf(tensors[k],
                         scheduling::format_from_string(formats[k]));
}

static mlir::ModuleOp lower_plan(mlir::MLIRContext &ctx, codegen::Library &lib,
                                 scheduling::Plan &plan) {
  codegen::MLIRGen gen(ctx);
  mlir::ModuleOp mod = gen.lowerPlan(plan, lib);
  mlir::registerBuiltinDialectTranslation(*mod.getContext());
  mlir::registerLLVMDialectTranslation(*mod.getContext());
  mlir::registerOpenMPDialectTranslation(*mod.getContext());

  mlir::PassManager pm(mod.getContext());
  if (failed(mlir::parsePassPipeline(kParallelPipeline, pm)) ||
      failed(pm.run(mod))) {
    fprintf(stderr, "prisma: pass pipeline failed\n");
    exit(1);
  }

  mod.walk([](mlir::LLVM::LLVMFuncOp f) {
    if (f.isExternal())
      return;
    auto noalias = mlir::UnitAttr::get(f.getContext());
    for (unsigned i = 0, n = f.getNumArguments(); i < n; i++)
      if (mlir::isa<mlir::LLVM::LLVMPointerType>(f.getArgument(i).getType()))
        f.setArgAttr(i, mlir::LLVM::LLVMDialect::getNoAliasAttrName(), noalias);
  });
  return mod;
}

static KernelFn jit(mlir::ModuleOp mod,
                    std::unique_ptr<mlir::ExecutionEngine> &engine,
                    const std::string &omp_path) {
  static std::unique_ptr<llvm::TargetMachine> tm = [] {
    if (auto builder = llvm::orc::JITTargetMachineBuilder::detectHost())
      if (auto machine = builder->createTargetMachine())
        return std::move(*machine);
    return std::unique_ptr<llvm::TargetMachine>{};
  }();
  auto transformer = mlir::makeOptimizingTransformer(3, 0, tm.get());

  mlir::ExecutionEngineOptions opts;
  opts.transformer = transformer;
  if (tm)
    opts.jitCodeGenOptLevel = llvm::CodeGenOptLevel::Aggressive;
  llvm::SmallVector<llvm::StringRef> libs;
  if (std::ifstream(omp_path).good())
    libs.push_back(omp_path);
  opts.sharedLibPaths = libs;

  auto created = mlir::ExecutionEngine::create(mod, opts);
  if (!created) {
    fprintf(stderr, "prisma: ExecutionEngine::create failed\n");
    exit(1);
  }
  auto symbol = (*created)->lookup("_mlir_ciface_plan");
  if (!symbol) {
    fprintf(stderr, "prisma: lookup _mlir_ciface_plan failed\n");
    exit(1);
  }
  engine = std::move(*created);
  return reinterpret_cast<KernelFn>(*symbol);
}

static KernelFn aot(mlir::ModuleOp mod, const std::string &dir) {
  static llvm::LLVMContext llvm_ctx;
  auto llvm_module = mlir::translateModuleToLLVMIR(mod, llvm_ctx);
  if (!llvm_module) {
    fprintf(stderr, "prisma: translate to LLVM IR failed\n");
    exit(1);
  }
  std::string ir_path = dir + "/plan.ll", lib_path = dir + "/plan.so";
  std::error_code ec;
  llvm::raw_fd_ostream os(ir_path, ec);
  llvm_module->print(os, nullptr);
  os.close();

  std::string cmd = "clang -O3 -march=native -fPIC -shared " + ir_path +
                    " -lopenblas -o " + lib_path;
  if (system(cmd.c_str()) != 0) {
    fprintf(stderr, "prisma: AOT compile failed\n");
    exit(1);
  }
  void *handle = dlopen(lib_path.c_str(), RTLD_NOW | RTLD_GLOBAL);
  if (!handle) {
    fprintf(stderr, "prisma: dlopen failed: %s\n", dlerror());
    exit(1);
  }
  void *symbol = dlsym(handle, "_mlir_ciface_plan");
  if (!symbol) {
    fprintf(stderr, "prisma: dlsym _mlir_ciface_plan failed\n");
    exit(1);
  }
  return reinterpret_cast<KernelFn>(symbol);
}

struct Compiler {
  mlir::DialectRegistry registry;
  mlir::MLIRContext ctx{registry};
  codegen::Library lib;
  std::vector<std::unique_ptr<mlir::ExecutionEngine>> engines;

  Compiler() {
    llvm::InitializeNativeTarget();
    llvm::InitializeNativeTargetAsmPrinter();
    mlir::registerAllPasses();
    ctx.loadAllAvailableDialects();
  }

  KernelFn compile_to_mlir(scheduling::Plan &plan, const std::string &backend,
                           const std::string &dir,
                           const std::string &omp_path) {
    mlir::ModuleOp mod = lower_plan(ctx, lib, plan);
    if (backend == "aot")
      return aot(mod, dir);
    std::unique_ptr<mlir::ExecutionEngine> engine;
    KernelFn fn = jit(mod, engine, omp_path);
    engines.push_back(std::move(engine));
    return fn;
  }
};

static std::vector<MemRefDesc>
tensors_to_memdesc(const std::vector<tensor::Tensor *> &tensors) {
  auto desc = [](void *data, int64_t n) {
    return MemRefDesc{data, data, 0, n, 1};
  };
  std::vector<MemRefDesc> descs;
  for (tensor::Tensor *t : tensors) {
    if (!t->is_dense())
      for (int d = 0; d < t->rank(); d++) {
        if (format::type_of(t->format->modes[d]) != format::ModeType::Sparse)
          continue;
        auto &sparse = std::get<format::SparseMode>(t->format->modes[d]);
        descs.push_back(desc(sparse.pos.data(), (int64_t)sparse.pos.size()));
        descs.push_back(desc(sparse.crd.data(), (int64_t)sparse.crd.size()));
      }
    descs.push_back(desc(t->vals.data(), t->nnz()));
  }
  return descs;
}

static tensor::Tensor build_result(const std::vector<int> &output,
                                   const std::vector<int64_t> &dims,
                                   const scheduling::Plan &plan) {
  tensor::Tensor *meta = plan.kernels.back().result.tensor;
  std::vector<format::ModeType> modes;
  for (const auto &m : meta->format->modes)
    modes.push_back(format::type_of(m));
  tensor::Tensor out(meta->shape, modes);
  if (out.is_dense()) {
    int64_t size = 1;
    for (int id : output)
      size *= dims[id];
    out.vals.resize(size * sizeof(double), std::byte{0});
  }
  return out;
}

static auto create_func_call(std::vector<MemRefDesc> &descs, int out_idx) {
  return [&descs, out_idx](KernelFn f, tensor::Tensor &out) {
    void *p[16] = {nullptr};
    for (size_t i = 0; i < descs.size() && i < 16; i++)
      p[i] = &descs[i];
    MemRefDesc out_desc{out.vals.data(), out.vals.data(), 0,
                        (int64_t)(out.vals.size() / sizeof(double)), 1};
    p[out_idx] = out.is_dense() ? (void *)&out_desc : (void *)&out;
    f(p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9], p[10], p[11],
      p[12], p[13], p[14], p[15]);
  };
}

static void
print_times(const std::vector<std::pair<const char *, double>> &phases) {
  fprintf(stderr, "\n%-16s %12s\n", "phase", "ms");
  for (const auto &[name, ms] : phases)
    fprintf(stderr, "%-16s %12.4f\n", name, ms);
}

int main(int argc, char *argv[]) {
  Args a = parse_args(argc, argv);

  // expr "ij,jk->ik" -> ops=["ij","jk"], output="ik"
  auto start = now_ms();

  size_t arrow = a.expr.find("->");
  std::string output = a.expr.substr(arrow + 2);
  std::vector<std::string> ops;
  std::stringstream lhs(a.expr.substr(0, arrow));
  for (std::string t; std::getline(lhs, t, ',');)
    ops.push_back(t);

  std::vector<std::string> formats;
  std::stringstream fs(a.formats);
  for (std::string t; std::getline(fs, t, ',');)
    formats.push_back(t);

  auto tensors = read_tensors(a.data, (int)ops.size());
  auto contraction = build_contraction(ops, output, tensors);
  auto dims = scheduling::dims_of(contraction.operands);

  // 2) read tensors + dimension sizes
  auto parsing = now_ms();

  // 3) cost-model
  auto est = get_estimator(a.estimator, contraction.operands,
                           contraction.output, dims, a.cohen_k);

  scheduling::OptimalPlanner planner(contraction, est);
  auto tree = planner.plan();

  auto cost_model = now_ms();
  fprintf(stderr, "[prisma] cost=%.6g, plan_ms=%.4f\n", planner.cost(),
          cost_model - parsing);

  // 4) convert inputs
  convert_inputs(tensors, formats);
  auto convert_inputs = now_ms();

  // 5 optimizations

  // TODO: concordant is the only analysis that works on the tree
  if (a.concordant) {
    auto sites = scheduling::concordant_analysis(tree);
    scheduling::concordant_transform(tree, sites);
  }

  bool parallel = a.threads > 1;
  auto plan = scheduling::parse(tree, true, false, true);
  if (a.fusion) {
    auto sites = passes::fusion_analysis(plan);
    passes::fusion_transform(plan, sites);
  }
  if (parallel)
    scheduling::parallelize(plan);
  scheduling::lower_assemble(plan, true, parallel);

  if (a.dump)
    plan.print();

  auto optimizations = now_ms();

  // 6) compilation
  Compiler compiler;
  const char *omp_env = getenv("LIBOMP_PATH");
  std::string omp_path =
      omp_env ? omp_env : "/usr/lib/x86_64-linux-gnu/libomp.so.5";
  KernelFn fn = compiler.compile_to_mlir(plan, a.backend, a.data, omp_path);

  bool two_phase =
      !plan.kernels.empty() && plan.kernels.back().phase == ir::Phase::Numeric;
  KernelFn fn_symbolic = nullptr;
  scheduling::Plan plan_symbolic;
  if (two_phase) {
    plan_symbolic = scheduling::parse(tree, true, parallel, false);
    scheduling::lower_assemble(plan_symbolic, true, parallel, false);
    fn_symbolic =
        compiler.compile_to_mlir(plan_symbolic, a.backend, a.data, omp_path);
  }

  std::vector<MemRefDesc> descs =
      tensors_to_memdesc(scheduling::plan_inputs(plan));
  auto run = create_func_call(descs, (int)descs.size());

  auto compilation = now_ms();

  // 7) running time
  tensor::Tensor out;
  for (int r = 0; r < a.reps; r++) {
    out = build_result(contraction.output, dims, plan);
    double symbolic = 0;
    if (fn_symbolic) {
      double start_sym = now_ms();
      run(fn_symbolic, out);
      symbolic = now_ms() - start_sym;
      out = build_result(contraction.output, dims, plan);
    }
    double start_compute = now_ms();
    run(fn, out);
    double total = now_ms() - start_compute;
    if (fn_symbolic)
      printf("%.4f %.4f %.4f\n", symbolic, total - symbolic, total);
    else
      printf("%.4f\n", total);
  }

  auto running = now_ms();

  // 8) verify
  if (a.verify) {
    if (!out.is_dense())
      io::convert_to_dense(out);
    std::ofstream result_file(a.data + "/R_prisma.bin", std::ios::binary);
    result_file.write((const char *)out.vals.data(), out.vals.size());
  }
  auto end = now_ms();
  std::vector<std::pair<const char *, double>> phases = {
      {"input parsing", parsing - start},
      {"cost model", cost_model - parsing},
      {"convert inputs", convert_inputs - cost_model},
      {"optimization", optimizations - convert_inputs},
      {"compilation", compilation - optimizations},
      {"running", (running - compilation) / a.reps},
      {"verify", end - running},
  };
  double total = 0;
  for (const auto &[name, ms] : phases)
    total += ms;
  if (a.show_times)
    print_times(phases);
  fprintf(stderr, "[prisma] end-to-end: %.4f ms\n", total);
  return 0;
}
