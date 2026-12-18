#include <hip/hip_runtime.h>

#include <cstdio>
#include <cstdlib>

#ifndef FIR_COEFFLEN
#define FIR_COEFFLEN (16)
#endif

constexpr int threads_per_team = 256;
constexpr int iend = 1000000;

__global__ void fir_kernel(const double *in, double *out, const double *coeff,
                           const int coefflen)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < iend) {
    double sum = 0.0;
    for (int j = 0; j < coefflen; ++j) {
      sum += coeff[j] * in[i+j];
    }
    out[i] = sum;
  }
}

__global__ void fir_kernel_var(const double *in, double *out, const double *coeff)
{
  int coefflen = FIR_COEFFLEN;
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < iend) {
    double sum = 0.0;
    for (int j = 0; j < coefflen; ++j) {
      sum += coeff[j] * in[i+j];
    }
    out[i] = sum;
  }
}

__global__ void fir_kernel_constant(const double *in, double *out, const double *coeff)
{
  const int coefflen = FIR_COEFFLEN;
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < iend) {
    double sum = 0.0;
    for (int j = 0; j < coefflen; ++j) {
      sum += coeff[j] * in[i+j];
    }
    out[i] = sum;
  }
}

__global__ void fir_kernel_macro(const double *in, double *out, const double *coeff)
{
  
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < iend) {
    double sum = 0.0;
    for (int j = 0; j < FIR_COEFFLEN; ++j) {
      sum += coeff[j] * in[i+j];
    }
    out[i] = sum;
  }
}

int main()
{
  double *in = nullptr;
  double *out = nullptr;
  double *coeff = nullptr;
  hipMalloc(&in, (iend + FIR_COEFFLEN) * sizeof(double));
  hipMalloc(&out, iend * sizeof(double));
  hipMalloc(&coeff, FIR_COEFFLEN * sizeof(double));

  const dim3 grid_size((iend + threads_per_team - 1) / threads_per_team, 1, 1);
  const dim3 block_size(threads_per_team, 1, 1);

  fir_kernel<<<grid_size, block_size>>>(in, out, coeff, FIR_COEFFLEN);
  hipGetLastError();
  hipDeviceSynchronize();

  fir_kernel_var<<<grid_size, block_size>>>(in, out, coeff);
  hipGetLastError();
  hipDeviceSynchronize();

  fir_kernel_constant<<<grid_size, block_size>>>(in, out, coeff);
  hipGetLastError();
  hipDeviceSynchronize();

  fir_kernel_macro<<<grid_size, block_size>>>(in, out, coeff);
  hipGetLastError();
  hipDeviceSynchronize();

  hipFree(coeff);
  hipFree(in);
  hipFree(out);
}
