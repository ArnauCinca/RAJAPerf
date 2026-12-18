#include <omp.h>

#include <cstdio>
#include <cstdlib>

#ifndef FIR_COEFFLEN
#define FIR_COEFFLEN (16)
#endif

constexpr int threads_per_team = 256;
constexpr int iend = 1000000;

void fir(const double *in, double *out, const double *coeff, const int coefflen, int did )
{
  const int grid_size = (iend + threads_per_team - 1) / threads_per_team;

  #pragma omp target teams distribute parallel for num_teams(grid_size) \
	thread_limit(threads_per_team) \
	is_device_ptr(in, out, coeff) device( did )
  for (int i = 0; i < iend; ++i) {
    double sum = 0.0;
#pragma omp unroll partial(4)
    for (int j = 0; j < coefflen; ++j) {
      sum += coeff[j] * in[i+j];
    }
    out[i] = sum;
  }
}

void fir_var(const double *in, double *out, const double *coeff, int did )
{
  const int grid_size = (iend + threads_per_team - 1) / threads_per_team;
  int coefflen = FIR_COEFFLEN;

  #pragma omp target teams distribute parallel for num_teams(grid_size) \
	thread_limit(threads_per_team) \
	is_device_ptr(in, out, coeff) device( did )
  for (int i = 0; i < iend; ++i) {
    double sum = 0.0;
#pragma omp unroll partial(4)
    for (int j = 0; j < coefflen; ++j) {
      sum += coeff[j] * in[i+j];
    }
    out[i] = sum;
  }
}

void fir_constant(const double *in, double *out, const double *coeff, int did )
{
  const int grid_size = (iend + threads_per_team - 1) / threads_per_team;
  const int coefflen = FIR_COEFFLEN;

  #pragma omp target teams distribute parallel for num_teams(grid_size) \
	thread_limit(threads_per_team) \
	is_device_ptr(in, out, coeff) device( did )
  for (int i = 0; i < iend; ++i) {
    double sum = 0.0;
    for (int j = 0; j < coefflen; ++j) {
      sum += coeff[j] * in[i+j];
    }
    out[i] = sum;
  }
}

void fir_macro(const double *in, double *out, const double *coeff, int did )
{
  const int grid_size = (iend + threads_per_team - 1) / threads_per_team;

  #pragma omp target teams distribute parallel for num_teams(grid_size) \
	thread_limit(threads_per_team) \
	is_device_ptr(in, out, coeff) device( did )
  for (int i = 0; i < iend; ++i) {
    double sum = 0.0;
    for (int j = 0; j < FIR_COEFFLEN; ++j) {
      sum += coeff[j] * in[i+j];
    }
    out[i] = sum;
  }
}
int main()
{

  fprintf(stderr, "Num devies %d\n", omp_get_num_devices());
  int did = omp_get_default_device();

  double *in = (double *)omp_target_alloc((iend+FIR_COEFFLEN)*sizeof(double), did);
  double *out = (double *)omp_target_alloc(iend*sizeof(double), did);
  double *coeff = (double *)omp_target_alloc(FIR_COEFFLEN*sizeof(double), did);
  if (!in || !out || !coeff) {
    std::fprintf(stderr, "omp_target_alloc failed\n");
    return EXIT_FAILURE;
  }

  fir(in, out, coeff, FIR_COEFFLEN, did);
  fir_var(in, out, coeff, did);
  fir_constant(in, out, coeff, did);
  fir_macro(in, out, coeff, did);

  omp_target_free( coeff, did );
  omp_target_free( in, did );
  omp_target_free( out, did );
}
