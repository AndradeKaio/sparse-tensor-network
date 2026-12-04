# Dump Galley's chosen PHYSICAL PLAN (not timings) for a batch of einsum cells, so
# the plan parser (plans/galley_parse.py) can lift them into prisma plan-IR with
# explicit transpose nodes. Reads a jobs file: one "tag|datadir|einsum|N" per line;
# prints each plan between "#### PLAN <tag> ####" and "#### END <tag> ####".
#   usage: julia galley_dump.jl <jobs_file>
using Galley

# ---- PBM2 reader (byte-matches common/pbm.py) -------------------------------
function read_pbm2(path)
    io = open(path)
    @assert String(read(io, 4)) == "PBM2" "bad magic in $path"
    ndim = Int(read(io, Int32)); read(io, Int32)              # flags
    dims = [read(io, Int64) for _ in 1:ndim]
    levels = [Char(read(io, UInt8)) for _ in 1:ndim]
    pos = Vector{Vector{Int64}}(undef, ndim)
    crd = Vector{Vector{Int32}}(undef, ndim)
    for d in 1:ndim
        if levels[d] == 's'
            pl = read(io, Int64); pos[d] = Vector{Int64}(undef, pl); read!(io, pos[d])
            cl = read(io, Int64); crd[d] = Vector{Int32}(undef, cl); read!(io, crd[d])
        end
    end
    vl = read(io, Int64); val = Vector{Float64}(undef, vl); read!(io, val)
    close(io)
    (ndim, dims, levels, pos, crd, val)
end

# Finch level type from a per-level format string, e.g. "ds" -> Dense(SparseList(Element))
function fmt_of(levels)
    lvl = Element(0.0)
    for c in reverse(levels)
        lvl = c == 's' ? SparseList(lvl) : Dense(lvl)
    end
    lvl
end

# Build a (lazy) Finch tensor from one PBM2 operand.
function load_operand(path)
    ndim, dims, levels, pos, crd, val = read_pbm2(path)
    if all(==('d'), levels)                                   # dense: row-major -> col-major
        A = permutedims(reshape(val, reverse(Tuple(dims))...), collect(ndim:-1:1))
        return lazy(Tensor(fmt_of(levels), A))
    end
    # sparse: walk the CSF to coordinate vectors (1-based) + values
    coords = [Int[] for _ in 1:ndim]
    vi = Ref(0)
    function rec(d, fiber, idx)
        if d > ndim
            vi[] += 1
            for k in 1:ndim; push!(coords[k], idx[k] + 1); end
            return
        end
        if levels[d] == 's'
            for p in (pos[d][fiber] + 1):pos[d][fiber + 1]
                rec(d + 1, p, (idx..., Int(crd[d][p])))
            end
        else
            for c in 0:(dims[d] - 1)
                rec(d + 1, (d == 1 ? c + 1 : fiber), (idx..., c))
            end
        end
    end
    rec(1, 1, ())
    vals = val[1:vi[]]
    sp = fsparse(coords..., vals, Tuple(dims))
    lazy(Tensor(fmt_of(levels), sp))
end

# ---- build one query from loaded operands (same shape as galley_bench.jl) -----
function build_query(dir, einsum)
    lhs_rhs = split(einsum, "->")
    operands = split(lhs_rhs[1], ",")
    output = length(lhs_rhs) > 1 ? lhs_rhs[2] : ""
    tensors = [load_operand("$dir/op$(k-1).pbm") for k in 1:length(operands)]
    terms = [:( $(tensors[t])[$(map(Symbol, collect(String(operands[t])))...)] )
             for t in 1:length(operands)]
    rhs = foldl((x, y) -> :($x * $y), terms)
    lhs = length(output) == 0 ? :( o[] ) :
          :( o[$(map(Symbol, collect(String(output)))...)] )
    eval(:( @einsum $lhs += $rhs ))
end

# ---- run each job, printing the verbose physical plan between markers ---------
jobs = ARGS[1]
for line in eachline(jobs)
    isempty(strip(line)) && continue
    tag, dir, einsum, Ns = split(strip(line), "|")
    println("#### PLAN $tag ####")
    try
        q = build_query(String(dir), String(einsum))
        compute(q; ctx = galley_scheduler(verbose = true))   # verbose prints the plan
    catch e
        println("#### ERROR $tag: $e ####")
    end
    println("#### END $tag ####")
    flush(stdout)
end
