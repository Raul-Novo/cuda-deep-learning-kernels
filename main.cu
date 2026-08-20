#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cuda_runtime.h>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#define CUDA_CHECK(x)                                                                              \
  do {                                                                                             \
    cudaError_t err = (x);                                                                         \
    if (err != cudaSuccess) {                                                                      \
      std::cerr << "CUDA error: " << cudaGetErrorString(err) << " at " << __FILE__ << ":"          \
                << __LINE__ << "\n";                                                               \
      std::exit(1);                                                                                \
    }                                                                                              \
  } while (0)

static const int BLOCK = 256;
static const int TILE = 16;

__global__ void vector_add_kernel(const float* a, const float* b, float* c, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    c[i] = a[i] + b[i];
}

__global__ void relu_kernel(float* x, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n && x[i] < 0.0f)
    x[i] = 0.0f;
}

__global__ void reduce_sum_kernel(const float* x, float* out, int n) {
  extern __shared__ float temp[];

  int tid = threadIdx.x;
  int i = blockIdx.x * blockDim.x * 2 + tid;

  float v = 0.0f;
  if (i < n)
    v += x[i];
  if (i + blockDim.x < n)
    v += x[i + blockDim.x];

  temp[tid] = v;
  __syncthreads();

  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (tid < s)
      temp[tid] += temp[tid + s];
    __syncthreads();
  }

  if (tid == 0)
    atomicAdd(out, temp[0]);
}

__global__ void matmul_naive_kernel(const float* a, const float* b, float* c, int m, int n, int k) {
  int row = blockIdx.y * blockDim.y + threadIdx.y;
  int col = blockIdx.x * blockDim.x + threadIdx.x;

  if (row >= m || col >= n)
    return;

  float sum = 0.0f;

  for (int i = 0; i < k; i++)
    sum += a[row * k + i] * b[i * n + col];

  c[row * n + col] = sum;
}

__global__ void matmul_tiled_kernel(const float* a, const float* b, float* c, int m, int n, int k) {
  __shared__ float ta[TILE][TILE];
  __shared__ float tb[TILE][TILE];

  int row = blockIdx.y * TILE + threadIdx.y;
  int col = blockIdx.x * TILE + threadIdx.x;

  float sum = 0.0f;

  for (int t = 0; t < (k + TILE - 1) / TILE; t++) {
    int a_col = t * TILE + threadIdx.x;
    int b_row = t * TILE + threadIdx.y;

    ta[threadIdx.y][threadIdx.x] = (row < m && a_col < k) ? a[row * k + a_col] : 0.0f;

    tb[threadIdx.y][threadIdx.x] = (b_row < k && col < n) ? b[b_row * n + col] : 0.0f;

    __syncthreads();

    for (int i = 0; i < TILE; i++)
      sum += ta[threadIdx.y][i] * tb[i][threadIdx.x];

    __syncthreads();
  }

  if (row < m && col < n)
    c[row * n + col] = sum;
}

__global__ void softmax_rows_kernel(float* x, int rows, int cols) {
  extern __shared__ float shared[];

  int row = blockIdx.x;
  int tid = threadIdx.x;

  if (row >= rows)
    return;

  float local_max = -INFINITY;

  for (int col = tid; col < cols; col += blockDim.x)
    local_max = fmaxf(local_max, x[row * cols + col]);

  shared[tid] = local_max;
  __syncthreads();

  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (tid < s)
      shared[tid] = fmaxf(shared[tid], shared[tid + s]);
    __syncthreads();
  }

  float max_value = shared[0];
  float local_sum = 0.0f;

  for (int col = tid; col < cols; col += blockDim.x) {
    float e = expf(x[row * cols + col] - max_value);
    x[row * cols + col] = e;
    local_sum += e;
  }

  shared[tid] = local_sum;
  __syncthreads();

  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (tid < s)
      shared[tid] += shared[tid + s];
    __syncthreads();
  }

  float sum = shared[0];

  for (int col = tid; col < cols; col += blockDim.x)
    x[row * cols + col] /= sum;
}

__global__ void layernorm_rows_kernel(const float* x,
                                      const float* gamma,
                                      const float* beta,
                                      float* out,
                                      int rows,
                                      int cols,
                                      float eps) {
  extern __shared__ float shared[];

  int row = blockIdx.x;
  int tid = threadIdx.x;

  if (row >= rows)
    return;

  float sum = 0.0f;

  for (int col = tid; col < cols; col += blockDim.x)
    sum += x[row * cols + col];

  shared[tid] = sum;
  __syncthreads();

  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (tid < s)
      shared[tid] += shared[tid + s];
    __syncthreads();
  }

  float mean = shared[0] / cols;
  float variance = 0.0f;

  for (int col = tid; col < cols; col += blockDim.x) {
    float d = x[row * cols + col] - mean;
    variance += d * d;
  }

  shared[tid] = variance;
  __syncthreads();

  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (tid < s)
      shared[tid] += shared[tid + s];
    __syncthreads();
  }

  float inv_std = rsqrtf(shared[0] / cols + eps);

  for (int col = tid; col < cols; col += blockDim.x) {
    float norm = (x[row * cols + col] - mean) * inv_std;
    out[row * cols + col] = norm * gamma[col] + beta[col];
  }
}

__global__ void rmsnorm_rows_kernel(const float* x,
                                    const float* weight,
                                    float* out,
                                    int rows,
                                    int cols,
                                    float eps) {
  extern __shared__ float shared[];

  int row = blockIdx.x;
  int tid = threadIdx.x;

  if (row >= rows)
    return;

  float sum_sq = 0.0f;

  for (int col = tid; col < cols; col += blockDim.x) {
    float v = x[row * cols + col];
    sum_sq += v * v;
  }

  shared[tid] = sum_sq;
  __syncthreads();

  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (tid < s)
      shared[tid] += shared[tid + s];
    __syncthreads();
  }

  float scale = rsqrtf(shared[0] / cols + eps);

  for (int col = tid; col < cols; col += blockDim.x)
    out[row * cols + col] = x[row * cols + col] * scale * weight[col];
}

__global__ void qk_scores_kernel(const float* q, const float* k, float* scores, int seq, int dim) {
  int key = blockIdx.x * blockDim.x + threadIdx.x;
  int query = blockIdx.y * blockDim.y + threadIdx.y;

  if (query >= seq || key >= seq)
    return;

  if (key > query) {
    scores[query * seq + key] = -INFINITY;
    return;
  }

  float sum = 0.0f;

  for (int d = 0; d < dim; d++)
    sum += q[query * dim + d] * k[key * dim + d];

  scores[query * seq + key] = sum / sqrtf((float)dim);
}

__global__ void
attention_value_kernel(const float* probs, const float* v, float* out, int seq, int dim) {
  int d = blockIdx.x * blockDim.x + threadIdx.x;
  int row = blockIdx.y * blockDim.y + threadIdx.y;

  if (row >= seq || d >= dim)
    return;

  float sum = 0.0f;

  for (int token = 0; token < seq; token++)
    sum += probs[row * seq + token] * v[token * dim + d];

  out[row * dim + d] = sum;
}

float random_float(std::mt19937& rng) {
  static std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  return dist(rng);
}

void fill_random(std::vector<float>& x, std::mt19937& rng) {
  for (float& v : x)
    v = random_float(rng);
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
  float result = 0.0f;

  for (size_t i = 0; i < a.size(); i++)
    result = std::max(result, std::fabs(a[i] - b[i]));

  return result;
}

template <typename F> float time_cuda(F fn, int repeats = 20) {
  cudaEvent_t start;
  cudaEvent_t stop;

  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&stop));

  fn();
  CUDA_CHECK(cudaDeviceSynchronize());

  CUDA_CHECK(cudaEventRecord(start));

  for (int i = 0; i < repeats; i++)
    fn();

  CUDA_CHECK(cudaEventRecord(stop));
  CUDA_CHECK(cudaEventSynchronize(stop));

  float ms = 0.0f;
  CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));

  CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaEventDestroy(stop));

  return ms / repeats;
}

void cpu_matmul(const std::vector<float>& a,
                const std::vector<float>& b,
                std::vector<float>& c,
                int m,
                int n,
                int k) {
  for (int row = 0; row < m; row++) {
    for (int col = 0; col < n; col++) {
      float sum = 0.0f;
      for (int i = 0; i < k; i++)
        sum += a[row * k + i] * b[i * n + col];
      c[row * n + col] = sum;
    }
  }
}

void cpu_softmax(std::vector<float>& x, int rows, int cols) {
  for (int row = 0; row < rows; row++) {
    float max_value = -INFINITY;

    for (int col = 0; col < cols; col++)
      max_value = std::max(max_value, x[row * cols + col]);

    float sum = 0.0f;

    for (int col = 0; col < cols; col++) {
      float e = std::exp(x[row * cols + col] - max_value);
      x[row * cols + col] = e;
      sum += e;
    }

    for (int col = 0; col < cols; col++)
      x[row * cols + col] /= sum;
  }
}

void cpu_layernorm(const std::vector<float>& x,
                   const std::vector<float>& gamma,
                   const std::vector<float>& beta,
                   std::vector<float>& out,
                   int rows,
                   int cols,
                   float eps) {
  for (int row = 0; row < rows; row++) {
    float mean = 0.0f;

    for (int col = 0; col < cols; col++)
      mean += x[row * cols + col];

    mean /= cols;

    float var = 0.0f;

    for (int col = 0; col < cols; col++) {
      float d = x[row * cols + col] - mean;
      var += d * d;
    }

    var /= cols;
    float scale = 1.0f / std::sqrt(var + eps);

    for (int col = 0; col < cols; col++)
      out[row * cols + col] = (x[row * cols + col] - mean) * scale * gamma[col] + beta[col];
  }
}

void cpu_rmsnorm(const std::vector<float>& x,
                 const std::vector<float>& weight,
                 std::vector<float>& out,
                 int rows,
                 int cols,
                 float eps) {
  for (int row = 0; row < rows; row++) {
    float sum = 0.0f;

    for (int col = 0; col < cols; col++) {
      float v = x[row * cols + col];
      sum += v * v;
    }

    float scale = 1.0f / std::sqrt(sum / cols + eps);

    for (int col = 0; col < cols; col++)
      out[row * cols + col] = x[row * cols + col] * scale * weight[col];
  }
}

void cpu_attention(const std::vector<float>& q,
                   const std::vector<float>& k,
                   const std::vector<float>& v,
                   std::vector<float>& out,
                   int seq,
                   int dim) {
  std::vector<float> scores(seq * seq);

  for (int i = 0; i < seq; i++) {
    for (int j = 0; j < seq; j++) {
      if (j > i) {
        scores[i * seq + j] = -INFINITY;
        continue;
      }

      float sum = 0.0f;
      for (int d = 0; d < dim; d++)
        sum += q[i * dim + d] * k[j * dim + d];

      scores[i * seq + j] = sum / std::sqrt((float)dim);
    }
  }

  cpu_softmax(scores, seq, seq);

  for (int i = 0; i < seq; i++) {
    for (int d = 0; d < dim; d++) {
      float sum = 0.0f;
      for (int j = 0; j < seq; j++)
        sum += scores[i * seq + j] * v[j * dim + d];
      out[i * dim + d] = sum;
    }
  }
}

void run_vector_add(int n, std::mt19937& rng) {
  std::vector<float> a(n);
  std::vector<float> b(n);
  std::vector<float> got(n);
  std::vector<float> expected(n);

  fill_random(a, rng);
  fill_random(b, rng);

  for (int i = 0; i < n; i++)
    expected[i] = a[i] + b[i];

  float* da;
  float* db;
  float* dc;

  CUDA_CHECK(cudaMalloc(&da, n * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&db, n * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&dc, n * sizeof(float)));

  CUDA_CHECK(cudaMemcpy(da, a.data(), n * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(db, b.data(), n * sizeof(float), cudaMemcpyHostToDevice));

  int blocks = (n + BLOCK - 1) / BLOCK;

  float ms = time_cuda([&]() {
    vector_add_kernel<<<blocks, BLOCK>>>(da, db, dc, n);
  });

  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaMemcpy(got.data(), dc, n * sizeof(float), cudaMemcpyDeviceToHost));

  std::cout << "vector add       " << std::setw(9) << std::fixed << std::setprecision(4) << ms
            << " ms"
            << "   diff " << max_abs_diff(got, expected) << "\n";

  CUDA_CHECK(cudaFree(da));
  CUDA_CHECK(cudaFree(db));
  CUDA_CHECK(cudaFree(dc));
}

void run_relu(int n, std::mt19937& rng) {
  std::vector<float> x(n);
  std::vector<float> got(n);
  std::vector<float> expected(n);

  fill_random(x, rng);

  for (int i = 0; i < n; i++)
    expected[i] = std::max(0.0f, x[i]);

  float* dx;
  CUDA_CHECK(cudaMalloc(&dx, n * sizeof(float)));
  CUDA_CHECK(cudaMemcpy(dx, x.data(), n * sizeof(float), cudaMemcpyHostToDevice));

  int blocks = (n + BLOCK - 1) / BLOCK;

  float ms = time_cuda([&]() {
    relu_kernel<<<blocks, BLOCK>>>(dx, n);
  });

  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaMemcpy(got.data(), dx, n * sizeof(float), cudaMemcpyDeviceToHost));

  std::cout << "ReLU             " << std::setw(9) << ms << " ms"
            << "   diff " << max_abs_diff(got, expected) << "\n";

  CUDA_CHECK(cudaFree(dx));
}

void run_reduction(int n, std::mt19937& rng) {
  std::vector<float> x(n);
  fill_random(x, rng);

  float expected = 0.0f;
  for (float v : x)
    expected += v;

  float* dx;
  float* dout;

  CUDA_CHECK(cudaMalloc(&dx, n * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&dout, sizeof(float)));
  CUDA_CHECK(cudaMemcpy(dx, x.data(), n * sizeof(float), cudaMemcpyHostToDevice));

  int blocks = (n + BLOCK * 2 - 1) / (BLOCK * 2);

  auto launch = [&]() {
    CUDA_CHECK(cudaMemset(dout, 0, sizeof(float)));
    reduce_sum_kernel<<<blocks, BLOCK, BLOCK * sizeof(float)>>>(dx, dout, n);
  };

  float ms = time_cuda(launch);

  CUDA_CHECK(cudaGetLastError());

  float got = 0.0f;
  CUDA_CHECK(cudaMemcpy(&got, dout, sizeof(float), cudaMemcpyDeviceToHost));

  std::cout << "reduction        " << std::setw(9) << ms << " ms"
            << "   abs error " << std::fabs(got - expected) << "\n";

  CUDA_CHECK(cudaFree(dx));
  CUDA_CHECK(cudaFree(dout));
}

void run_matmul(int size, std::mt19937& rng) {
  int m = size;
  int n = size;
  int k = size;

  std::vector<float> a(m * k);
  std::vector<float> b(k * n);
  std::vector<float> expected(m * n);
  std::vector<float> got(m * n);

  fill_random(a, rng);
  fill_random(b, rng);
  cpu_matmul(a, b, expected, m, n, k);

  float* da;
  float* db;
  float* dc;

  CUDA_CHECK(cudaMalloc(&da, a.size() * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&db, b.size() * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&dc, got.size() * sizeof(float)));

  CUDA_CHECK(cudaMemcpy(da, a.data(), a.size() * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(db, b.data(), b.size() * sizeof(float), cudaMemcpyHostToDevice));

  dim3 block(TILE, TILE);
  dim3 grid((n + TILE - 1) / TILE, (m + TILE - 1) / TILE);

  float naive_ms = time_cuda(
      [&]() {
        matmul_naive_kernel<<<grid, block>>>(da, db, dc, m, n, k);
      },
      10);

  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaMemcpy(got.data(), dc, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
  float naive_diff = max_abs_diff(got, expected);

  float tiled_ms = time_cuda(
      [&]() {
        matmul_tiled_kernel<<<grid, block>>>(da, db, dc, m, n, k);
      },
      10);

  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaMemcpy(got.data(), dc, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
  float tiled_diff = max_abs_diff(got, expected);

  std::cout << "matmul naive     " << std::setw(9) << naive_ms << " ms"
            << "   diff " << naive_diff << "\n";

  std::cout << "matmul tiled     " << std::setw(9) << tiled_ms << " ms"
            << "   diff " << tiled_diff << "\n";

  CUDA_CHECK(cudaFree(da));
  CUDA_CHECK(cudaFree(db));
  CUDA_CHECK(cudaFree(dc));
}

void run_softmax(int rows, int cols, std::mt19937& rng) {
  std::vector<float> x(rows * cols);
  std::vector<float> expected;
  std::vector<float> got(rows * cols);

  fill_random(x, rng);
  expected = x;
  cpu_softmax(expected, rows, cols);

  float* dx;
  CUDA_CHECK(cudaMalloc(&dx, x.size() * sizeof(float)));
  CUDA_CHECK(cudaMemcpy(dx, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice));

  float ms = time_cuda([&]() {
    softmax_rows_kernel<<<rows, BLOCK, BLOCK * sizeof(float)>>>(dx, rows, cols);
  });

  CUDA_CHECK(cudaGetLastError());

  // put the original values back before checking the answer
  CUDA_CHECK(cudaMemcpy(dx, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice));
  softmax_rows_kernel<<<rows, BLOCK, BLOCK * sizeof(float)>>>(dx, rows, cols);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());

  CUDA_CHECK(cudaMemcpy(got.data(), dx, got.size() * sizeof(float), cudaMemcpyDeviceToHost));

  std::cout << "softmax          " << std::setw(9) << ms << " ms"
            << "   diff " << max_abs_diff(got, expected) << "\n";

  CUDA_CHECK(cudaFree(dx));
}

void run_norms(int rows, int cols, std::mt19937& rng) {
  std::vector<float> x(rows * cols);
  std::vector<float> gamma(cols, 1.0f);
  std::vector<float> beta(cols, 0.0f);
  std::vector<float> weight(cols, 1.0f);
  std::vector<float> expected(rows * cols);
  std::vector<float> got(rows * cols);

  fill_random(x, rng);

  float* dx;
  float* dgamma;
  float* dbeta;
  float* dweight;
  float* dout;

  CUDA_CHECK(cudaMalloc(&dx, x.size() * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&dgamma, gamma.size() * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&dbeta, beta.size() * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&dweight, weight.size() * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&dout, got.size() * sizeof(float)));

  CUDA_CHECK(cudaMemcpy(dx, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(
      cudaMemcpy(dgamma, gamma.data(), gamma.size() * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dbeta, beta.data(), beta.size() * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(
      cudaMemcpy(dweight, weight.data(), weight.size() * sizeof(float), cudaMemcpyHostToDevice));

  cpu_layernorm(x, gamma, beta, expected, rows, cols, 1e-5f);

  float layer_ms = time_cuda([&]() {
    layernorm_rows_kernel<<<rows, BLOCK, BLOCK * sizeof(float)>>>(dx,
                                                                  dgamma,
                                                                  dbeta,
                                                                  dout,
                                                                  rows,
                                                                  cols,
                                                                  1e-5f);
  });

  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaMemcpy(got.data(), dout, got.size() * sizeof(float), cudaMemcpyDeviceToHost));

  std::cout << "LayerNorm        " << std::setw(9) << layer_ms << " ms"
            << "   diff " << max_abs_diff(got, expected) << "\n";

  cpu_rmsnorm(x, weight, expected, rows, cols, 1e-5f);

  float rms_ms = time_cuda([&]() {
    rmsnorm_rows_kernel<<<rows, BLOCK, BLOCK * sizeof(float)>>>(dx,
                                                                dweight,
                                                                dout,
                                                                rows,
                                                                cols,
                                                                1e-5f);
  });

  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaMemcpy(got.data(), dout, got.size() * sizeof(float), cudaMemcpyDeviceToHost));

  std::cout << "RMSNorm          " << std::setw(9) << rms_ms << " ms"
            << "   diff " << max_abs_diff(got, expected) << "\n";

  CUDA_CHECK(cudaFree(dx));
  CUDA_CHECK(cudaFree(dgamma));
  CUDA_CHECK(cudaFree(dbeta));
  CUDA_CHECK(cudaFree(dweight));
  CUDA_CHECK(cudaFree(dout));
}

void run_attention(int seq, int dim, std::mt19937& rng) {
  std::vector<float> q(seq * dim);
  std::vector<float> k(seq * dim);
  std::vector<float> v(seq * dim);
  std::vector<float> expected(seq * dim);
  std::vector<float> got(seq * dim);

  fill_random(q, rng);
  fill_random(k, rng);
  fill_random(v, rng);

  cpu_attention(q, k, v, expected, seq, dim);

  float* dq;
  float* dk;
  float* dv;
  float* dscores;
  float* dout;

  CUDA_CHECK(cudaMalloc(&dq, q.size() * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&dk, k.size() * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&dv, v.size() * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&dscores, seq * seq * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&dout, got.size() * sizeof(float)));

  CUDA_CHECK(cudaMemcpy(dq, q.data(), q.size() * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dk, k.data(), k.size() * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dv, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice));

  dim3 block2d(TILE, TILE);
  dim3 qk_grid((seq + TILE - 1) / TILE, (seq + TILE - 1) / TILE);
  dim3 out_grid((dim + TILE - 1) / TILE, (seq + TILE - 1) / TILE);

  float ms = time_cuda(
      [&]() {
        qk_scores_kernel<<<qk_grid, block2d>>>(dq, dk, dscores, seq, dim);
        softmax_rows_kernel<<<seq, BLOCK, BLOCK * sizeof(float)>>>(dscores, seq, seq);
        attention_value_kernel<<<out_grid, block2d>>>(dscores, dv, dout, seq, dim);
      },
      20);

  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaMemcpy(got.data(), dout, got.size() * sizeof(float), cudaMemcpyDeviceToHost));

  std::cout << "causal attention " << std::setw(9) << ms << " ms"
            << "   diff " << max_abs_diff(got, expected) << "\n";

  CUDA_CHECK(cudaFree(dq));
  CUDA_CHECK(cudaFree(dk));
  CUDA_CHECK(cudaFree(dv));
  CUDA_CHECK(cudaFree(dscores));
  CUDA_CHECK(cudaFree(dout));
}

int read_int_arg(int argc, char** argv, const std::string& name, int fallback) {
  for (int i = 1; i + 1 < argc; i++) {
    if (argv[i] == name)
      return std::stoi(argv[i + 1]);
  }

  return fallback;
}

int main(int argc, char** argv) {
  int vector_size = read_int_arg(argc, argv, "--vector", 1 << 20);
  int matrix_size = read_int_arg(argc, argv, "--matrix", 256);
  int rows = read_int_arg(argc, argv, "--rows", 256);
  int cols = read_int_arg(argc, argv, "--cols", 1024);
  int seq = read_int_arg(argc, argv, "--seq", 64);
  int dim = read_int_arg(argc, argv, "--dim", 64);

  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));

  std::cout << "CUDA Deep Learning Kernels\n";
  std::cout << "==========================\n";
  std::cout << "GPU: " << prop.name << "\n";
  std::cout << "Compute capability: " << prop.major << "." << prop.minor << "\n\n";

  std::mt19937 rng(1234);

  run_vector_add(vector_size, rng);
  run_reduction(vector_size, rng);
  run_relu(vector_size, rng);
  run_matmul(matrix_size, rng);
  run_softmax(rows, cols, rng);
  run_norms(rows, cols, rng);
  run_attention(seq, dim, rng);

  std::cout << "\nAll results are checked against small CPU implementations.\n";
  std::cout << "The kernels are educational and are not supposed to beat cuBLAS/cuDNN.\n";

  return 0;
}
