// CUDA implementation: one thread per chain (generation) and one thread per
// (target, table, position) candidate (lookup). The math is the shared
// __host__ __device__ code from include/toy_cipher.hpp and include/reduction.hpp.
#include <cuda_runtime.h>

#include <chrono>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "rainbow_cuda.hpp"

namespace rainbow {
namespace cuda {
namespace {

void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
    }
}

__global__ void generate_kernel(const uint32_t* start_keys, ChainRecord* records,
                                uint32_t total_chains, uint32_t chains_per_table,
                                uint32_t chain_length, uint32_t master_seed, uint32_t mask) {
    uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= total_chains) return;

    const uint32_t table_id = index / chains_per_table;
    const uint32_t start_key = start_keys[index];
    records[index] = ChainRecord{start_key,
                                 generate_chain(start_key, table_id, chain_length, master_seed,
                                                mask)};
}

__device__ __forceinline__ TaskResult lookup_task_device(const ChainRecord* records,
                                                         uint32_t record_count,
                                                         uint32_t table_id, uint32_t target,
                                                         uint32_t position, uint32_t chain_length,
                                                         uint32_t master_seed, uint32_t mask) {
    TaskResult result{0u, 0u, 0u, 0u};

    // Candidate endpoint.
    uint32_t candidate =
        reduce_ciphertext(target, table_id, position, master_seed, mask);
    for (uint32_t i = position + 1; i < chain_length; ++i) {
        candidate = chain_step(candidate, table_id, i, master_seed, mask);
    }

    // lower_bound(endpoint >= candidate)
    uint32_t lo = 0;
    uint32_t hi = record_count;
    while (lo < hi) {
        uint32_t mid = lo + (hi - lo) / 2;
        if (records[mid].endpoint < candidate) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    const uint32_t first = lo;

    // upper_bound(endpoint > candidate)
    lo = 0;
    hi = record_count;
    while (lo < hi) {
        uint32_t mid = lo + (hi - lo) / 2;
        if (records[mid].endpoint <= candidate) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    const uint32_t last = lo;

    for (uint32_t k = first; k < last; ++k) {
        ++result.endpoint_matches;
        ++result.verifications;

        uint32_t key = records[k].start_key;
        for (uint32_t i = 0; i < position; ++i) {
            key = chain_step(key, table_id, i, master_seed, mask);
        }
        if (toy_encrypt(key, kPlaintext) == target) {
            if (result.successes == 0) result.recovered_key = key;
            ++result.successes;
        }
    }
    return result;
}

__global__ void lookup_kernel(const ChainRecord* records, uint32_t chains_per_table,
                              const uint32_t* targets, uint32_t batch_size, uint32_t table_count,
                              uint32_t chain_length, uint32_t master_seed, uint32_t mask,
                              TaskResult* results) {
    const uint64_t tasks_per_target =
        static_cast<uint64_t>(table_count) * chain_length;
    const uint64_t total = tasks_per_target * batch_size;
    uint64_t index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= total) return;

    const uint32_t target_index = static_cast<uint32_t>(index / tasks_per_target);
    const uint32_t within = static_cast<uint32_t>(index % tasks_per_target);
    const uint32_t table_id = within / chain_length;
    const uint32_t position = within % chain_length;

    const ChainRecord* table_records =
        records + static_cast<uint64_t>(table_id) * chains_per_table;

    results[index] = lookup_task_device(table_records, chains_per_table, table_id,
                                        targets[target_index], position, chain_length,
                                        master_seed, mask);
}

}  // namespace

struct DeviceTables {
    ChainRecord* records = nullptr;
    uint32_t table_count = 0;
    uint32_t chains_per_table = 0;
    uint32_t chain_length = 0;
    uint32_t master_seed = 0;
    uint32_t mask = 0;
};

bool available() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    return count > 0;
}

std::string device_name() {
    int device = 0;
    cudaDeviceProp properties{};
    if (cudaGetDevice(&device) != cudaSuccess ||
        cudaGetDeviceProperties(&properties, device) != cudaSuccess) {
        cudaGetLastError();
        return "unknown CUDA device";
    }
    return properties.name;
}

void generate_records(const std::vector<uint32_t>& start_keys, const Config& cfg,
                      std::vector<ChainRecord>& records, int block_size, double& kernel_ms,
                      double& end_to_end_ms) {
    const uint32_t total = cfg.table_count * cfg.chains_per_table;
    if (start_keys.size() != total) {
        throw std::invalid_argument("start-key count does not match table_count * chains_per_table");
    }
    const uint32_t mask = keyspace_mask(cfg.keyspace_bits);

    uint32_t* device_starts = nullptr;
    ChainRecord* device_records = nullptr;
    cudaEvent_t kernel_start;
    cudaEvent_t kernel_stop;
    auto wall_start = std::chrono::steady_clock::now();

    check(cudaMalloc(reinterpret_cast<void**>(&device_starts), total * sizeof(uint32_t)), "cudaMalloc(start keys)");
    check(cudaMalloc(reinterpret_cast<void**>(&device_records), total * sizeof(ChainRecord)), "cudaMalloc(records)");
    check(cudaMemcpy(device_starts, start_keys.data(), total * sizeof(uint32_t),
                     cudaMemcpyHostToDevice),
          "cudaMemcpy(start keys)");
    check(cudaEventCreate(&kernel_start), "cudaEventCreate");
    check(cudaEventCreate(&kernel_stop), "cudaEventCreate");

    if (block_size < 1) throw std::invalid_argument("block size must be positive");
    const int grid = static_cast<int>((total + block_size - 1) / block_size);
    check(cudaEventRecord(kernel_start), "cudaEventRecord");
    generate_kernel<<<grid, block_size>>>(device_starts, device_records, total,
                                     cfg.chains_per_table, cfg.chain_length, cfg.seed, mask);
    check(cudaGetLastError(), "generate_kernel launch");
    check(cudaEventRecord(kernel_stop), "cudaEventRecord");
    check(cudaEventSynchronize(kernel_stop), "cudaEventSynchronize");

    records.resize(total);
    check(cudaMemcpy(records.data(), device_records, total * sizeof(ChainRecord),
                     cudaMemcpyDeviceToHost),
          "cudaMemcpy(records)");
    auto wall_stop = std::chrono::steady_clock::now();

    float kernel_ms_float = 0.0f;
    check(cudaEventElapsedTime(&kernel_ms_float, kernel_start, kernel_stop), "cudaEventElapsedTime");
    kernel_ms = kernel_ms_float;
    end_to_end_ms =
        std::chrono::duration<double, std::milli>(wall_stop - wall_start).count();

    cudaEventDestroy(kernel_start);
    cudaEventDestroy(kernel_stop);
    cudaFree(device_starts);
    cudaFree(device_records);
}

DeviceTables* upload_tables(const std::vector<Table>& tables, const Config& cfg,
                            double& upload_ms) {
    auto start = std::chrono::steady_clock::now();
    auto* device_tables = new DeviceTables();
    device_tables->table_count = static_cast<uint32_t>(tables.size());
    device_tables->chains_per_table = cfg.chains_per_table;
    device_tables->chain_length = cfg.chain_length;
    device_tables->master_seed = cfg.seed;
    device_tables->mask = keyspace_mask(cfg.keyspace_bits);

    const size_t total = static_cast<size_t>(cfg.table_count) * cfg.chains_per_table;
    check(cudaMalloc(reinterpret_cast<void**>(&device_tables->records), total * sizeof(ChainRecord)),
          "cudaMalloc(sorted records)");

    for (size_t table_id = 0; table_id < tables.size(); ++table_id) {
        const size_t offset = table_id * cfg.chains_per_table;
        check(cudaMemcpy(device_tables->records + offset, tables[table_id].records.data(),
                         cfg.chains_per_table * sizeof(ChainRecord), cudaMemcpyHostToDevice),
              "cudaMemcpy(sorted table)");
    }
    auto stop = std::chrono::steady_clock::now();
    upload_ms = std::chrono::duration<double, std::milli>(stop - start).count();
    return device_tables;
}

void free_tables(DeviceTables* tables) {
    if (!tables) return;
    if (tables->records) cudaFree(tables->records);
    delete tables;
}

std::vector<TaskResult> lookup_batch(DeviceTables* tables, const std::vector<uint32_t>& targets,
                                     const Config& cfg, int block_size, double& kernel_ms,
                                     double& end_to_end_ms) {
    if (!tables) throw std::invalid_argument("lookup_batch called with null tables");
    if (block_size < 1) throw std::invalid_argument("block size must be positive");

    const uint32_t batch = static_cast<uint32_t>(targets.size());
    const uint64_t total = static_cast<uint64_t>(batch) * cfg.table_count * cfg.chain_length;

    uint32_t* device_targets = nullptr;
    TaskResult* device_results = nullptr;
    cudaEvent_t end_start;
    cudaEvent_t end_stop;
    cudaEvent_t kernel_start;
    cudaEvent_t kernel_stop;

    check(cudaMalloc(reinterpret_cast<void**>(&device_targets), targets.size() * sizeof(uint32_t)), "cudaMalloc(targets)");
    check(cudaMalloc(reinterpret_cast<void**>(&device_results), total * sizeof(TaskResult)), "cudaMalloc(results)");

    check(cudaEventCreate(&end_start), "cudaEventCreate");
    check(cudaEventCreate(&end_stop), "cudaEventCreate");
    check(cudaEventCreate(&kernel_start), "cudaEventCreate");
    check(cudaEventCreate(&kernel_stop), "cudaEventCreate");

    // End-to-end: host->device target upload, kernel, device->host results.
    check(cudaEventRecord(end_start), "cudaEventRecord");
    check(cudaMemcpy(device_targets, targets.data(), targets.size() * sizeof(uint32_t),
                     cudaMemcpyHostToDevice),
          "cudaMemcpy(targets)");

    const int grid = static_cast<int>((total + block_size - 1) / block_size);
    check(cudaEventRecord(kernel_start), "cudaEventRecord");
    lookup_kernel<<<grid, block_size>>>(tables->records, tables->chains_per_table, device_targets,
                                        batch, tables->table_count, tables->chain_length,
                                        tables->master_seed, tables->mask, device_results);
    check(cudaGetLastError(), "lookup_kernel launch");
    check(cudaEventRecord(kernel_stop), "cudaEventRecord");

    std::vector<TaskResult> results(total);
    check(cudaMemcpy(results.data(), device_results, total * sizeof(TaskResult),
                     cudaMemcpyDeviceToHost),
          "cudaMemcpy(results)");
    check(cudaEventRecord(end_stop), "cudaEventRecord");
    check(cudaEventSynchronize(end_stop), "cudaEventSynchronize");

    float kernel_ms_float = 0.0f;
    float end_to_end_ms_float = 0.0f;
    check(cudaEventElapsedTime(&kernel_ms_float, kernel_start, kernel_stop), "cudaEventElapsedTime");
    check(cudaEventElapsedTime(&end_to_end_ms_float, end_start, end_stop),
          "cudaEventElapsedTime");
    kernel_ms = kernel_ms_float;
    end_to_end_ms = end_to_end_ms_float;

    cudaEventDestroy(end_start);
    cudaEventDestroy(end_stop);
    cudaEventDestroy(kernel_start);
    cudaEventDestroy(kernel_stop);
    cudaFree(device_targets);
    cudaFree(device_results);

    return results;
}

}  // namespace cuda
}  // namespace rainbow
