using Galley

function sparse_fmt(nd)
    lvl = Element(0.0)
    for _ in 1:(nd - 1); lvl = SparseList(lvl); end
    Dense(lvl)
end
dense_fmt(nd) = (lvl = Element(0.0); for _ in 1:nd; lvl = Dense(lvl); end; lvl)

function load_operand(base)
    mtx = base * ".mtx"
    if isfile(mtx)
        lines = readlines(mtx)
        if occursin("array", lines[1])                        # dense 2-D
            r, c = parse.(Int, split(lines[2]))
            vals = parse.(Float64, lines[3:(2 + r * c)])
            return lazy(Tensor(dense_fmt(2), reshape(vals, r, c)))  # col-major on disk
        end
        li = 2; while startswith(lines[li], "%"); li += 1; end  # sparse 2-D coordinate
        r, c, nnz = parse.(Int, split(lines[li]))
        I = Int[]; J = Int[]; V = Float64[]
        for k in 1:nnz
            p = split(lines[li + k])
            push!(I, parse(Int, p[1])); push!(J, parse(Int, p[2])); push!(V, parse(Float64, p[3]))
        end
        return lazy(Tensor(sparse_fmt(2), fsparse(I, J, V, (r, c))))
    end
    lines = readlines(base * ".tns")                          # sparse N-D (FROSTT)
    nd = parse(Int, lines[1]); dims = parse.(Int, split(lines[2]))
    coords = [Int[] for _ in 1:nd]; V = Float64[]
    for ln in lines[3:end]
        isempty(strip(ln)) && continue
        p = split(ln)
        for d in 1:nd; push!(coords[d], parse(Int, p[d])); end
        push!(V, parse(Float64, p[end]))
    end
    lazy(Tensor(sparse_fmt(nd), fsparse(coords..., V, Tuple(dims))))
end

dir = ARGS[1]; einsum = ARGS[2]; N = parse(Int, ARGS[3])
K = length(ARGS) >= 4 ? parse(Int, ARGS[4]) : 10
lhs_rhs = split(einsum, "->")
operands = split(lhs_rhs[1], ","); output = length(lhs_rhs) > 1 ? lhs_rhs[2] : ""

tensors = [load_operand("$dir/op$(k-1)") for k in 1:length(operands)]

terms = [:( $(tensors[t])[$(map(Symbol, collect(String(operands[t])))...)] ) for t in 1:length(operands)]
rhs = foldl((x, y) -> :($x * $y), terms)
lhs = length(output) == 0 ? :( o[] ) : :( o[$(map(Symbol, collect(String(output)))...)] )
query = eval(:( @einsum $lhs += $rhs ))

# dump the chosen PHYSICAL PLAN once (verbose) only when SAVE_PLANS is set,
# captured for the benchmark's galley.json (parsed by plans/galley_parse.py).
# Separate ctx so it doesn't touch the timed/cached runs.
if haskey(ENV, "SAVE_PLANS")
    open("$dir/galley_plan.txt", "w") do io
        redirect_stdout(io) do
            try
                compute(query; ctx = galley_scheduler(verbose = true))
            catch e
                println("#### ERROR: $e ####")
            end
        end
    end
end

ctx = galley_scheduler(verbose = false, cache = true)
run1() = compute(query; ctx = ctx)

run1(); run1()                                               # JIT compile + plan cache

# ---- galley optimizer (planning) time ---------------------------------------
# A warm verbose re-plan (JIT already paid above); parse the reported opt time
# and hand it to the harness on stderr as PLAN_MS (so stdout stays timing-only).
let tmp = tempname()
    try
        open(tmp, "w") do io
            redirect_stdout(io) do
                compute(query; ctx = galley_scheduler(verbose = true, cache = false))
            end
        end
    catch
    end
    s = isfile(tmp) ? read(tmp, String) : ""
    rm(tmp; force = true)
    m = match(r"Physical Opt Time:\s*([\d.eE+-]+)", s)
    m === nothing && (m = match(r"FAQ Opt Time:\s*([\d.eE+-]+)", s))
    # galley reports the optimizer time in seconds; emit milliseconds to match plan_ms
    m !== nothing && println(stderr, "PLAN_MS $(parse(Float64, m.captures[1]) * 1000)")
end

# ---- timed reps (execution only) --------------------------------------------
r = nothing
for _ in 1:K
    t0 = time_ns()
    global r = run1()
    println("GALLEY_MS ", (time_ns() - t0) / 1e6)            # marked, one per line
end

# ---- write result row-major (densified), matching the numpy oracle ----------
arr = Array(r)                                                # Finch tensor -> dense Julia array
println("NNZ_OUT ", count(!iszero, arr))                      # actual output nnz (real-matrix bench)
outrank = length(output)
flat = outrank == 0 ? Float64[Float64(arr[])] :
       vec(permutedims(arr, collect(outrank:-1:1)))           # col-major -> row-major
write("$dir/R_galley.bin", flat)
