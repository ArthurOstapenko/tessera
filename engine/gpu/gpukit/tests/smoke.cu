extern "C" __global__ void saxpy(float *y, const float *x, float a, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        y[i] = a * x[i] + y[i];
    }
}

extern "C" __global__ void high_shared(float *out, unsigned index) {
    extern __shared__ float buf[];
    if (threadIdx.x == 0) {
        buf[index] = 42.0f;
        *out = buf[index];
    }
}

extern "C" __global__ void static_shared(float *out, unsigned index) {
    __shared__ float fixed[6764];
    extern __shared__ float dyn[];
    fixed[threadIdx.x] = float(threadIdx.x) + 1.0f;
    __syncthreads();
    if (threadIdx.x == 0) {
        dyn[index] = 42.0f;
        *out = fixed[0] + dyn[index];
    }
}
