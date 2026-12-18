CXX = ${LLVM_HOME}/bin/clang++
NVCC = ${CUDA_HOME}/bin/nvcc
HIPCC = hipcc
OMP_FLAGS = -O3 -fopenmp --offload-arch=native -Xcuda-ptxas -v -Xcuda-ptxas --warn-on-spills # -fnoopenmp-relocatable-target
LTO_FLAGS = -O3 -fopenmp --offload-arch=native -foffload-lto=full  -Xcuda-ptxas -v -Xcuda-ptxas --warn-on-spills # -fnoopenmp-relocatable-target
CUDA_FLAGS = -O3 -x cuda --offload-arch=native -lcudart -Xcuda-ptxas -v -Xcuda-ptxas --warn-on-spills -L${CUDA_HOME}/lib64
NVCC_FLAGS = -O3 -arch=native
HIP_FLAGS = -O3 -x hip --offload-arch=native
HIPCC_FLAGS = -O3 -x hip --offload-arch=native

#-mllvm -print-before-all chatGPT?

cuda: omp_cuda_default cuda_default cuda_nvcc omp_cuda_lto
amd: omp_amd_default hip_default hip_hipcc


omp_cuda_default:
	${CXX} ${OMP_FLAGS} fir.cpp -o fir_omp_cuda_default -mllvm -print-before-all -mllvm -print-module-scope 2> compilation
	${CXX} ${OMP_FLAGS} --offload-device-only -S -emit-llvm fir.cpp -o fir_omp_cuda_default.ll
	${CXX} ${OMP_FLAGS} --offload-device-only -S fir.cpp -o fir_omp_cuda_default.s

omp_cuda_lto:
	${CXX} ${LTO_FLAGS} fir.cpp -o fir_omp_cuda_lto
	${CXX} ${LTO_FLAGS} --offload-device-only -S -emit-llvm fir.cpp -o fir_omp_cuda_lto.ll
	${CXX} ${LTO_FLAGS} --offload-device-only -S fir.cpp -o fir_omp_cuda_lto.s

omp_amd_default:
	${CXX} ${OMP_FLAGS} fir.cpp -o fir_omp_amd_default
	${CXX} ${OMP_FLAGS} --offload-device-only -S -emit-llvm fir.cpp -o fir_omp_amd_default.ll
	${CXX} ${OMP_FLAGS} --offload-device-only -S fir.cpp -o fir_omp_amd_default.s

cuda_default:
	${CXX} ${CUDA_FLAGS} fir_cuda.cu -o fir_cuda_default
	${CXX} ${CUDA_FLAGS} --offload-device-only -S -emit-llvm fir_cuda.cu -o fir_cuda_default.ll
	${CXX} ${CUDA_FLAGS} --offload-device-only -S fir_cuda.cu -o fir_cuda_default.s

cuda_nvcc:
	${NVCC} ${NVCC_FLAGS} fir_cuda.cu -o fir_cuda_nvcc
	${NVCC} ${NVCC_FLAGS} --ptx fir_cuda.cu -o fir_cuda_nvcc.s

hip_default:
	${CXX} ${HIP_FLAGS} fir_hip.cpp -o fir_hip_default
	${CXX} ${HIP_FLAGS} --offload-device-only -S -emit-llvm fir_hip.cpp -o fir_hip_default.ll
	${CXX} ${HIP_FLAGS} --offload-device-only -S fir_hip.cpp -o fir_hip_default.s

hip_hipcc:
	${HIPCC} ${HIPCC_FLAGS} fir_hip.cpp -o fir_hip_hipcc
	${HIPCC} ${HIPCC_FLAGS} --offload-device-only -S fir_hip.cpp -o fir_hip_hipcc.s

clean:
	rm -f *.ll *.s fir_cuda_nvcc fir_cuda_default fir_omp_cuda_default fir_omp_amd_default fir_hip_default fir_hip_hipcc
