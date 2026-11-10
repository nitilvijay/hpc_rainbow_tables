#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "config.hpp"
#include "rainbow_common.hpp"

namespace rainbow {
namespace cuda {

bool available();
std::string device_name();

// Generate every chain with one GPU thread per chain. `records` receives the
// unsorted table-major records. `kernel_ms` covers the kernel; `end_to_end_ms`
// also includes host->device start keys and device->host records.
void generate_records(const std::vector<uint32_t>& start_keys, const Config& cfg,
                      std::vector<ChainRecord>& records, int block_size, double& kernel_ms,
                      double& end_to_end_ms);

// Device-resident sorted table set.
struct DeviceTables;

DeviceTables* upload_tables(const std::vector<Table>& tables, const Config& cfg,
                            double& upload_ms);
void free_tables(DeviceTables* tables);

// One thread per (target, table, position). Returns B * L * T task results.
std::vector<TaskResult> lookup_batch(DeviceTables* tables, const std::vector<uint32_t>& targets,
                                     const Config& cfg, int block_size, double& kernel_ms,
                                     double& end_to_end_ms);

}  // namespace cuda
}  // namespace rainbow
