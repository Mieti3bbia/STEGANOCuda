#include <cuda_runtime.h>

#include <iostream>

int main() {
    int count = 0;
    const auto status = cudaGetDeviceCount(&count);
    if (status == cudaErrorNoDevice || (status == cudaSuccess && count == 0)) {
        std::cout << "SKIPPED: 0 visible CUDA devices\n";
        return 77;
    }
    if (status == cudaErrorInsufficientDriver) {
        std::cout << "SKIPPED: CUDA driver unavailable or incompatible\n";
        return 77;
    }
    if (status != cudaSuccess) {
        std::cerr << "cudaGetDeviceCount: " << cudaGetErrorString(status) << '\n';
        return 1;
    }

    std::cout << "CUDA runtime device count: " << count << '\n';
    for (int id = 0; id < count; ++id) {
        cudaDeviceProp device{};
        const auto result = cudaGetDeviceProperties(&device, id);
        if (result != cudaSuccess) {
            std::cerr << "cudaGetDeviceProperties(" << id << "): "
                      << cudaGetErrorString(result) << '\n';
            return 1;
        }
        std::cout << id << ": " << device.name << " (compute capability "
                  << device.major << '.' << device.minor << ")\n";
    }
    if (count < 2) {
        std::cout << "Multi-GPU unavailable: fewer than two visible devices\n";
    }
    return 0;
}
