FROM ubuntu:24.04
ENV DEBIAN_FRONTEND=noninteractive LLVM_VER=21

RUN apt-get update && apt-get install -y --no-install-recommends \
      wget gnupg ca-certificates lsb-release software-properties-common \
      build-essential python3 python3-pip python3-numpy libopenblas-dev \
 && rm -rf /var/lib/apt/lists/*

# LLVM / MLIR 21 from apt.llvm.org
RUN wget -qO /tmp/llvm.sh https://apt.llvm.org/llvm.sh && chmod +x /tmp/llvm.sh \
 && /tmp/llvm.sh 21 \
 && apt-get update && apt-get install -y --no-install-recommends \
      llvm-21-dev libmlir-21-dev mlir-21-tools libomp-21-dev clang-21 \
 && rm -rf /var/lib/apt/lists/*

# z3-solver + regex + bitarray + tqdm
RUN pip3 install --no-cache-dir --break-system-packages sparse opt_einsum z3-solver regex bitarray tqdm

# TACO
RUN apt-get update && apt-get install -y --no-install-recommends git cmake \
 && git clone https://github.com/tensor-compiler/taco.git /opt/taco \
 && git -C /opt/taco checkout 0e79acb56cb5f3d1785179536256e206790b2a9e \
 && cmake -S /opt/taco -B /opt/taco/build -DCMAKE_BUILD_TYPE=Release -DOPENMP=ON \
 && cmake --build /opt/taco/build -j"$(nproc)" --target taco \
 && rm -rf /var/lib/apt/lists/*

# SparseLNR 
RUN git clone https://github.com/adhithadias/SparseLNR.git /opt/SparseLNR \
 && git -C /opt/SparseLNR checkout b211a551a0d4d2650d24be10d31eab5488b39b2b \
 && cmake -S /opt/SparseLNR -B /opt/SparseLNR/build -DCMAKE_BUILD_TYPE=Release -DOPENMP=ON \
 && cmake --build /opt/SparseLNR/build -j"$(nproc)" --target taco

# SparseAuto 
RUN git clone -b permute-inputs https://github.com/adhithadias/tensor-schedules.git /opt/tensor-schedules \
 && git -C /opt/tensor-schedules checkout d74a016040244a38537978b218681e1f1e86788f

# Julia + Finch + Galley
ENV JULIA_VERSION=1.13.0 JULIA_DEPOT_PATH=/opt/julia-depot JULIA=julia
RUN wget -qO /tmp/julia.tgz \
      https://julialang-s3.julialang.org/bin/linux/x64/1.13/julia-${JULIA_VERSION}-linux-x86_64.tar.gz \
 && tar -xzf /tmp/julia.tgz -C /opt && rm /tmp/julia.tgz \
 && ln -s /opt/julia-${JULIA_VERSION}/bin/julia /usr/local/bin/julia \
 && julia -e 'using Pkg; Pkg.add(["Finch","Galley"]); using Finch, Galley'

COPY prisma /opt/prisma
COPY prisma-bench /opt/prisma-bench
COPY docker/build_prisma.sh docker/build_taco.sh docker/build_sparselnr.sh docker/run.sh /opt/

# Build contenders
RUN bash /opt/build_prisma.sh /opt/prisma /opt/prisma-bench /opt/prisma-bench/einsum/build \
 && bash /opt/build_taco.sh /opt/taco /opt/prisma-bench /opt/prisma-bench/einsum/build \
 && bash /opt/build_sparselnr.sh /opt/SparseLNR /opt/prisma-bench /opt/prisma-bench/einsum/build

ENV RUN_PRISMA=/opt/prisma-bench/einsum/build/einsum_run_prisma \
    RUN_TACO=/opt/prisma-bench/einsum/build/taco_runner \
    SPARSEAUTO_LIB=/opt/SparseLNR/build/lib \
    SPARSEAUTO_FRAMEWORK=/opt/tensor-schedules \
    LLVM_LIB=/usr/lib/llvm-21/lib \
    LIBOMP_PATH=/usr/lib/x86_64-linux-gnu/libomp.so.5 \
    OUT_DIR=/out
WORKDIR /opt/prisma-bench/einsum
ENTRYPOINT ["bash", "/opt/run.sh"]
