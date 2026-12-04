import numpy as np


def ext(rank):
    return ".mtx" if rank == 2 else ".tns"


def write(path_noext, A, sparse):
    """A: dense ndarray. sparse: write only nonzeros (coordinate/tns) vs all (array)."""
    A = np.ascontiguousarray(A, dtype=np.float64)
    nd = A.ndim
    if nd == 2:
        r, c = A.shape
        with open(path_noext + ".mtx", "w") as f:
            if sparse:
                nz = np.argwhere(A != 0.0)
                f.write("%%MatrixMarket matrix coordinate real general\n")
                f.write(f"{r} {c} {len(nz)}\n")
                for i, j in nz:
                    f.write(f"{i + 1} {j + 1} {float(A[i, j])!r}\n")
            else:
                f.write("%%MatrixMarket matrix array real general\n")
                f.write(f"{r} {c}\n")
                for j in range(c):  # column-major, MM convention
                    for i in range(r):
                        f.write(f"{float(A[i, j])!r}\n")
    else:
        # FROSTT .tns (coordinate, any rank). Header lines: ndim, then dims.
        with open(path_noext + ".tns", "w") as f:
            f.write(f"{nd}\n")
            f.write(" ".join(str(d) for d in A.shape) + "\n")
            nz = np.argwhere(A != 0.0)
            for idx in nz:
                f.write(
                    " ".join(str(x + 1) for x in idx) + f" {float(A[tuple(idx)])!r}\n"
                )


def read_dense(path):
    """Read .mtx (coordinate or array) / .tns back into a dense ndarray."""
    if path.endswith(".mtx"):
        with open(path) as f:
            hdr = f.readline()
            arr = "array" in hdr
            line = f.readline()
            while line.startswith("%"):
                line = f.readline()
            if arr:
                r, c = map(int, line.split())
                vals = np.array([float(f.readline()) for _ in range(r * c)])
                return vals.reshape((c, r)).T.copy()  # column-major -> (r,c)
            r, c, nnz = map(int, line.split())
            M = np.zeros((r, c))
            for _ in range(nnz):
                i, j, v = f.readline().split()
                M[int(i) - 1, int(j) - 1] = float(v)
            return M
    else:  # .tns
        with open(path) as f:
            nd = int(f.readline())
            dims = tuple(int(x) for x in f.readline().split())
            M = np.zeros(dims)
            for line in f:
                if not line.strip():
                    continue
                *idx, v = line.split()
                M[tuple(int(x) - 1 for x in idx)] = float(v)
            return M
