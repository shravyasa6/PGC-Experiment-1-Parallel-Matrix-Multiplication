# Parallel & GPU Computing Lab
## Performance Evaluation of 4000 × 4000 Matrix Multiplication

### Project Overview

This project explores and compares four different approaches to performing large-scale matrix multiplication. The same 4000 × 4000 matrix multiplication workload is implemented using Sequential C, OpenMP, MPI and NVIDIA CUDA.

The primary goal is to understand how different computing architectures influence execution time, processing speed and computational performance.

### 1. Project Objectives

- Develop a sequential matrix multiplication program using C.
- Implement CPU-based parallel processing using OpenMP.
- Distribute computation using MPI.
- Perform GPU-accelerated computation using CUDA.
- Measure and compare execution times.
- Calculate speedup using sequential execution as the baseline.
- Evaluate computational throughput in GFLOPS.
- Verify the correctness of the computed matrix.
- Analyse performance through graphs and experimental screenshots.

### 2. Problem Description

Matrix multiplication is a fundamental operation used in scientific computing, machine learning and several engineering applications.

For two matrices A and B, the resulting matrix C is calculated as:

\[
C = A \times B
\]

Each element is obtained using:

\[
C[i][j] = \sum_{k=0}^{N-1} A[i][k] \times B[k][j]
\]

For a matrix size of 4000 × 4000, the computation involves approximately:

\[
2N^3 = 128 \times 10^9
\]

floating-point operations.

This experiment examines how different parallel programming techniques can reduce the time required for this computation.

### 3. Implementation Approaches

#### 3.1 Sequential C

The sequential implementation performs the complete matrix multiplication using a single CPU execution path.

**Features:**
- Serves as the baseline implementation.
- Executes calculations sequentially.
- Does not use parallel processing.
- Provides the reference execution time for speedup calculations.

**Compilation:**
```bash
gcc -O2 src/sequential/matrix_sequential.c -o sequential
```

**Execution:**
```bash
./sequential
```

#### 3.2 OpenMP

OpenMP is used to parallelise matrix multiplication through multiple threads running on a shared-memory CPU architecture.

**Configuration:** 8 threads.

**Compilation:**
```bash
gcc -O2 -fopenmp src/openmp/matrix_openmp.c -o openmp
```

**Execution:**
```bash
export OMP_NUM_THREADS=8
./openmp
```

#### 3.3 MPI

MPI (Message Passing Interface) distributes the computation across multiple processes. Each process performs a portion of the overall workload.

**Configuration:** 4 MPI processes.

**Compilation:**
```bash
mpicc -O2 src/mpi/matrix_mpi.c -o mpi_matrix_mul
```

**Execution:**
```bash
mpirun -np 4 ./mpi_matrix_mul
```

For host-file configuration:
```bash
mpirun --hostfile hostfile -np 4 ./mpi_matrix_mul
```

The project also includes MPI communication experiments using message passing and ping tests.

#### 3.4 CUDA

CUDA is used to execute matrix multiplication on an NVIDIA GPU. It allows multiple matrix calculations to run concurrently using GPU parallelism.

**Compilation:**
```bash
nvcc -O2 src/cuda/matrix_cuda.cu -o cuda_matrix_mul
```

**Execution:**
```bash
./cuda_matrix_mul
```

### 4. Experimental Configuration

| Parameter | Configuration |
|---|---|
| Matrix dimensions | 4000 × 4000 |
| Operation | Matrix multiplication |
| Sequential implementation | C |
| CPU parallel implementation | OpenMP |
| Distributed implementation | MPI |
| GPU implementation | CUDA |
| OpenMP threads | 8 |
| MPI processes | 4 |
| Verification value | C[0][0] = 4000.00 |

### 5. Performance Results

The following values were obtained during the experiment.

| Implementation | Execution Time (s) | Speedup | GFLOPS |
|---|---:|---:|---:|
| Sequential C | 348.02 | 1.00× | 0.37 |
| OpenMP | 132.46 | 2.63× | 0.97 |
| MPI | 92.98 | 3.74× | 1.38 |
| CUDA | 0.165 | 2109.18× | 775.74 |

All implementations reported the verification result:

**C[0][0] = 4000.00**

### 6. Performance Evaluation

#### Execution Time

The measured execution times indicate that parallel processing reduced the computation time compared with sequential execution.

- Sequential C: 348.02 seconds
- OpenMP: 132.46 seconds
- MPI: 92.98 seconds
- CUDA: 0.165 seconds

CUDA recorded the lowest execution time in this experiment.

#### Speedup

Speedup represents the improvement in execution time relative to the sequential implementation.

\[
Speedup = \frac{T_{sequential}}{T_{parallel}}
\]

Recorded speedups:

- OpenMP: 2.63×
- MPI: 3.74×
- CUDA: 2109.18×

#### Computational Throughput

GFLOPS (Giga Floating Point Operations Per Second) measures computational throughput.

Recorded values:

- Sequential C: 0.37 GFLOPS
- OpenMP: 0.97 GFLOPS
- MPI: 1.38 GFLOPS
- CUDA: 775.74 GFLOPS

The results show substantial differences in measured throughput between CPU-based and GPU-based implementations.

### 7. Graphical Analysis

The experiment includes visual representations of the measured performance.

The `images/` directory contains:

| Image | Description |
|---|---|
| `execution_time_chart.png` | Execution time comparison |
| `speedup_chart.png` | Speedup comparison |
| `gflops_throughput_chart.png` | Computational throughput |
| `matrix_scaling_chart.png` | Matrix scaling comparison |
| `performance_comparison_charts.png` | Combined performance analysis |
| `sequential.png` | Sequential execution |
| `openmp.png` | OpenMP execution |
| `openmp_htop.png` | CPU thread utilisation |
| `mpi_ping.png` | MPI ping experiment |
| `mpi_send_recv.png` | MPI communication |
| `mpi_result.png` | MPI execution result |
| `cuda_environment.png` | CUDA environment |
| `cuda_source_code.png` | CUDA source code |
| `cuda_result.png` | CUDA execution result |

### 8. Repository Organisation

```text
PGC-Experiment-1-Parallel-Matrix-Multiplication/
│
├── README.md
├── .gitignore
├── generate_charts.py
│
├── images/
│   ├── execution_time_chart.png
│   ├── speedup_chart.png
│   ├── gflops_throughput_chart.png
│   ├── matrix_scaling_chart.png
│   ├── performance_comparison_charts.png
│   ├── sequential.png
│   ├── openmp.png
│   ├── openmp_htop.png
│   ├── mpi_ping.png
│   ├── mpi_send_recv.png
│   ├── mpi_result.png
│   ├── cuda_environment.png
│   ├── cuda_source_code.png
│   └── cuda_result.png
│
└── src/
    ├── cuda/
    │   └── matrix_cuda.cu
    │
    ├── mpi/
    │   ├── matrix_mpi.c
    │   └── mpi_send_recv.c
    │
    ├── openmp/
    │   └── matrix_openmp.c
    │
    └── sequential/
        └── matrix_sequential.c
```

### 9. Result Verification

The implementations were evaluated using the same matrix multiplication workload.

The expected verification value was:

```text
C[0][0] = 4000.00
```

The reported results indicate that all four approaches produced the expected verification value.

### 10. Architecture Comparison

| Feature | Sequential C | OpenMP | MPI | CUDA |
|---|---|---|---|---|
| Execution model | Sequential | Shared memory | Distributed memory | GPU parallel |
| Processing unit | CPU | CPU threads | MPI processes | GPU threads |
| Parallelism | None | Thread-level | Process-level | Massive parallelism |
| Memory model | CPU memory | Shared memory | Distributed memory | GPU memory |
| Main technology | GCC | OpenMP | MPI | CUDA |
| Speedup | 1.00× | 2.63× | 3.74× | 2109.18× |

### 11. Reproducing the Experiment

Clone the repository:

```bash
git clone https://github.com/shravyasa6/PGC-Experiment-1-Parallel-Matrix-Multiplication.git
cd PGC-Experiment-1-Parallel-Matrix-Multiplication
```

Compile and execute the implementations using the commands described in Section 3.

To regenerate the performance graphs:

```bash
python3 generate_charts.py
```

**Requirements:**
- GCC compiler
- OpenMP support
- MPI implementation
- NVIDIA CUDA Toolkit
- Compatible NVIDIA GPU
- Python

### 12. Key Observations

The experiment highlights the differences between four computing approaches:

1. **Sequential C:** Provides a baseline for measuring performance.
2. **OpenMP:** Improves CPU performance by distributing work across multiple threads.
3. **MPI:** Uses multiple processes to divide computational tasks.
4. **CUDA:** Utilises GPU parallelism to achieve high computational throughput.

The measured results demonstrate that the choice of computing architecture can significantly influence the performance of large matrix operations.

### 13. Conclusion

This experiment provided a comparative study of sequential processing, shared-memory parallelism, distributed-memory computing and GPU acceleration.

For the 4000 × 4000 matrix multiplication workload, CUDA recorded the highest measured performance, followed by MPI, OpenMP and Sequential C.

The experiment helped demonstrate the practical applications of C programming, OpenMP, MPI and CUDA in parallel and GPU computing.

### Technologies Used

- C Programming
- OpenMP
- MPI
- NVIDIA CUDA
- GCC Compiler
- NVIDIA CUDA Toolkit
- Python
- Git and GitHub

---

**Project Category:** Parallel and GPU Computing Laboratory

**Experiment:** 4000 × 4000 Matrix Multiplication Performance Analysis

**Implementation Models:** Sequential C, OpenMP, MPI and CUDA
