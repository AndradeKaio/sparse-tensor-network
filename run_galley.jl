# Galley runner for the einsum experiment (SDDMM-SpMM-SpMM).
# Loads the SHARED inputs (op0=A sparse, op1..4 = B,C,D,E dense), lets
# galley_scheduler pick + cache the plan, writes R_galley.bin (column-major),
# prints best-of-K ms, and dumps the chosen plan to galley_plan.txt.
#   usage: julia run_galley.jl <datadir> <N> [K=20]
using Galley

function read_pbm(path)
    io = open(path); @assert String(read(io, 4)) == "PBM1"
    fmt = read(io, Int32); rows = read(io, Int64); cols = read(io, Int64); nnz = read(io, Int64)
    if fmt == 1
        pos = Vector{Int64}(undef, rows + 1); read!(io, pos)
        crd = Vector{Int32}(undef, nnz);      read!(io, crd)
        val = Vector{Float64}(undef, nnz);    read!(io, val)
        close(io); return (:csr, rows, cols, pos, crd, val)
    else
        d = Vector{Float64}(undef, rows * cols); read!(io, d)
        close(io); return (:dense, rows, cols, reshape(d, (cols, rows)))  # row-major file -> (cols,rows) col-major
    end
end

dir = ARGS[1]; N = parse(Int, ARGS[2]); K = length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 20

a0 = read_pbm("$dir/op0.pbm"); rows = a0[2]
ri = Int[]; ci = Int[]; vv = Float64[]
pos, crd, val = a0[4], a0[5], a0[6]
for i in 1:rows, p in (pos[i] + 1):pos[i + 1]
    push!(ri, i); push!(ci, Int(crd[p]) + 1); push!(vv, val[p])
end
A = lazy(Tensor(Dense(SparseList(Element(0.0))), fsparse(ri, ci, vv, (N, N))))
function loadd(k)
    t = read_pbm("$dir/op$k.pbm")           # (:dense, rows, cols, (cols,rows))
    lazy(Tensor(Dense(Dense(Element(0.0))), permutedims(t[4])))  # -> (rows,cols)
end
b = loadd(1); c = loadd(2); d = loadd(3); e = loadd(4)

ctx = galley_scheduler(verbose = false, cache = true)
run1() = compute((@einsum out[i, m] += A[i, j] * b[i, k] * c[j, k] * d[j, l] * e[l, m]); ctx = ctx)

r = run1(); r = run1()                       # warm + cache
Rt = r isa Tuple ? r[1] : r
open("$dir/R_galley.bin", "w") do io; write(io, Array(Rt)); end   # column-major

# dump the chosen plan FIRST (verbose -> file), so nothing leaks after the time
open("$dir/galley_plan.txt", "w") do io
    redirect_stdout(io) do
        redirect_stderr(io) do
            compute((@einsum out[i, m] += A[i, j] * b[i, k] * c[j, k] * d[j, l] * e[l, m]);
                    ctx = galley_scheduler(verbose = true))
        end
    end
end

for _ in 1:K                                     # print EVERY execution (marker-tagged)
    println("RESULT ", round(@elapsed(run1()) * 1000, digits = 4))
end
