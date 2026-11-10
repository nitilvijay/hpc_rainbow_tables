#include "benchmark.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "rainbow_common.hpp"

#ifdef RAINBOW_HAS_CUDA
#include "rainbow_cuda.hpp"
#endif

namespace rainbow {
namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

struct Row {
    std::string timestamp;
    std::string hardware;
    std::string mode;
    std::string operation;
    std::string target_mode;
    uint32_t keyspace_size = 0;
    uint32_t chain_length = 0;
    uint32_t chains_per_table = 0;
    uint32_t table_count = 0;
    uint32_t batch_size = 0;
    std::optional<int> thread_count;
    std::optional<int> block_size;
    int repetition = 0;
    std::optional<double> generation_ms;
    std::optional<double> sort_ms;
    std::optional<double> upload_ms;
    std::optional<double> lookup_ms;
    std::optional<double> kernel_ms;
    std::optional<double> end_to_end_ms;
    std::optional<double> transfer_ms;
    uint64_t successful_recoveries = 0;
    uint64_t total_targets = 0;
    std::optional<double> success_rate;
    uint64_t endpoint_matches = 0;
    uint64_t false_alarms = 0;
    std::optional<uint64_t> original_key_matches;
};

std::string timestamp_now() {
    auto now = std::chrono::system_clock::now();
    std::time_t t = std::chrono::system_clock::to_time_t(now);
    std::tm tm{};
    localtime_r(&t, &tm);
    char buffer[32];
    std::strftime(buffer, sizeof(buffer), "%Y-%m-%dT%H:%M:%S", &tm);
    return buffer;
}

std::string csv_double(const std::optional<double>& value, int precision = 3) {
    if (!value) return "";
    std::ostringstream out;
    out << std::fixed << std::setprecision(precision) << *value;
    return out.str();
}

std::string csv_int(const std::optional<int>& value) {
    return value ? std::to_string(*value) : std::string();
}

std::string csv_uint(const std::optional<uint64_t>& value) {
    return value ? std::to_string(*value) : std::string();
}

const char* kHeader =
    "timestamp,hardware,mode,operation,target_mode,keyspace_size,chain_length,"
    "chains_per_table,table_count,batch_size,thread_count,block_size,repetition,"
    "generation_time_ms,sort_time_ms,upload_time_ms,lookup_time_ms,kernel_time_ms,"
    "end_to_end_time_ms,transfer_time_ms,successful_recoveries,total_targets,"
    "success_rate,endpoint_matches,false_alarms,original_key_matches";

void append_row(std::ofstream& out, const Row& row) {
    out << row.timestamp << ',' << row.hardware << ',' << row.mode << ',' << row.operation << ','
        << row.target_mode << ',' << row.keyspace_size << ',' << row.chain_length << ','
        << row.chains_per_table << ',' << row.table_count << ',' << row.batch_size << ','
        << csv_int(row.thread_count) << ',' << csv_int(row.block_size) << ',' << row.repetition << ','
        << csv_double(row.generation_ms) << ',' << csv_double(row.sort_ms) << ','
        << csv_double(row.upload_ms) << ',' << csv_double(row.lookup_ms) << ','
        << csv_double(row.kernel_ms) << ',' << csv_double(row.end_to_end_ms) << ','
        << csv_double(row.transfer_ms) << ',' << row.successful_recoveries << ','
        << row.total_targets << ',' << csv_double(row.success_rate, 6) << ','
        << row.endpoint_matches << ',' << row.false_alarms << ','
        << csv_uint(row.original_key_matches) << '\n';
}

void fill_common(Row& row, const Config& cfg, const std::string& hardware,
                 const std::string& mode, const std::string& operation) {
    row.timestamp = timestamp_now();
    row.hardware = hardware;
    row.mode = mode;
    row.operation = operation;
    row.target_mode = cfg.target_mode;
    row.keyspace_size = 1u << cfg.keyspace_bits;
    row.chain_length = cfg.chain_length;
    row.chains_per_table = cfg.chains_per_table;
    row.table_count = cfg.table_count;
    row.batch_size = cfg.batch_size;
}

void fill_batch(Row& row, const BatchResult& batch) {
    row.successful_recoveries = batch.recovered_targets;
    row.total_targets = batch.targets.size();
    row.success_rate = batch.success_rate();
    row.endpoint_matches = batch.endpoint_matches;
    row.false_alarms = batch.false_alarms;
}

uint64_t count_original_key_matches(const BatchResult& batch,
                                    const std::vector<uint32_t>& original_keys) {
    uint64_t matches = 0;
    for (size_t i = 0; i < batch.targets.size() && i < original_keys.size(); ++i) {
        if (batch.targets[i].recovered && batch.targets[i].recovered_key == original_keys[i]) {
            ++matches;
        }
    }
    return matches;
}

// No benchmark row may report a recovery that fails the original equation.
void check_recoveries(const BatchResult& batch) {
    for (const TargetResult& result : batch.targets) {
        if (!result.recovered) continue;
        if (toy_encrypt(result.recovered_key, kPlaintext) != result.target_ciphertext) {
            throw std::runtime_error("internal error: reported key does not satisfy E_K(P)=C");
        }
    }
}

#ifdef RAINBOW_HAS_CUDA
std::vector<Table> tables_from_records(const std::vector<ChainRecord>& records, const Config& cfg) {
    std::vector<Table> tables(cfg.table_count);
    for (uint32_t table_id = 0; table_id < cfg.table_count; ++table_id) {
        tables[table_id].table_id = table_id;
        const size_t base = static_cast<size_t>(table_id) * cfg.chains_per_table;
        tables[table_id].records.assign(records.begin() + base,
                                        records.begin() + base + cfg.chains_per_table);
    }
    return tables;
}
#endif

struct Targets {
    std::vector<uint32_t> ciphertexts;
    std::vector<uint32_t> original_keys;
    std::vector<uint8_t> is_hit;
};

Targets build_targets(const Config& cfg, const std::vector<uint32_t>& start_keys) {
    Targets targets;
    targets.ciphertexts = make_targets(cfg, start_keys, &targets.original_keys, &targets.is_hit);
    return targets;
}

void print_summary(const Row& row) {
    std::cout << std::left << std::setw(11) << row.mode << std::setw(9) << row.operation;
    if (row.thread_count) std::cout << "threads=" << *row.thread_count << "  ";
    if (row.block_size) std::cout << "block=" << *row.block_size << "  ";
    if (row.generation_ms) std::cout << "gen=" << csv_double(row.generation_ms) << " ms  ";
    if (row.sort_ms) std::cout << "sort=" << csv_double(row.sort_ms) << " ms  ";
    if (row.lookup_ms) std::cout << "lookup=" << csv_double(row.lookup_ms) << " ms  ";
    if (row.end_to_end_ms && row.operation == "lookup") {
        std::cout << "(e2e=" << csv_double(row.end_to_end_ms) << " ms, kernel="
                  << csv_double(row.kernel_ms) << " ms)  ";
    }
    if (row.total_targets) {
        std::cout << "success=" << row.successful_recoveries << "/" << row.total_targets;
    }
    std::cout << '\n';
}

}  // namespace

std::string detect_hardware() {
#if defined(__linux__)
    std::ifstream cpuinfo("/proc/cpuinfo");
    std::string line;
    while (std::getline(cpuinfo, line)) {
        auto pos = line.find("model name");
        if (pos != std::string::npos) {
            auto colon = line.find(':', pos);
            if (colon != std::string::npos) {
                std::string name = line.substr(colon + 1);
                size_t start = name.find_first_not_of(" \t");
                return start == std::string::npos ? "unknown" : name.substr(start);
            }
        }
    }
#endif
    return "unknown";
}

int run_benchmark(const Config& cfg) {
    const std::string hardware = cfg.hardware_label.empty() ? detect_hardware() : cfg.hardware_label;

    // Starting keys are generated once and reused by every configuration.
    std::vector<uint32_t> start_keys;
    const uint32_t expected_keys = cfg.table_count * cfg.chains_per_table;
    if (!cfg.start_keys_path.empty() && std::filesystem::exists(cfg.start_keys_path)) {
        start_keys = load_start_keys(cfg.start_keys_path, expected_keys);
    } else {
        start_keys = generate_start_keys(expected_keys, cfg.keyspace_bits, cfg.seed);
        if (!cfg.start_keys_path.empty()) {
            std::filesystem::create_directories(
                std::filesystem::path(cfg.start_keys_path).parent_path());
            save_start_keys(cfg.start_keys_path, start_keys);
        }
    }

    const Targets targets = build_targets(cfg, start_keys);
    const bool do_generate = cfg.operation != "lookup";
    const bool do_lookup = cfg.operation != "generate";

    const std::filesystem::path raw_dir = std::filesystem::path(cfg.output_dir) / "raw";
    std::filesystem::create_directories(raw_dir);
    const std::string slug = cfg.mode + "_" + std::to_string(cfg.table_count) + "t";
    const std::filesystem::path csv_path =
        raw_dir / (slug + "_" + std::to_string(std::time(nullptr)) + ".csv");
    std::ofstream csv(csv_path);
    if (!csv) throw std::runtime_error("cannot create CSV: " + csv_path.string());
    csv << kHeader << '\n';

    const int reps = std::max(1, cfg.repetitions);
    std::cout << "hardware: " << hardware << "\n"
              << "CSV: " << csv_path.string() << "\n";

    auto run_cpu = [&](const std::string& mode, int threads) {
        const bool use_omp = (mode == "openmp") && openmp_enabled();
        auto generate = [&](std::vector<Table>& tables) {
            if (use_omp) {
                generate_tables_openmp(start_keys, cfg, tables, threads);
            } else {
                generate_tables_sequential(start_keys, cfg, tables);
            }
        };
        auto lookup = [&](const std::vector<Table>& tables) {
            return use_omp ? lookup_openmp(tables, targets.ciphertexts, cfg, threads)
                           : lookup_sequential(tables, targets.ciphertexts, cfg);
        };

        // Tables built once for lookup-only benchmarks.
        std::vector<Table> tables;
        if (cfg.operation == "lookup") {
            auto t0 = Clock::now();
            generate(tables);
            sort_tables(tables);
            auto t1 = Clock::now();
            std::cout << "[" << mode << "] table setup (excluded from lookup): "
                      << elapsed_ms(t0, t1) << " ms\n";
        }

        // Warm-up run, not recorded.
        if (do_lookup && cfg.operation == "lookup") {
            check_recoveries(lookup(tables));
        } else if (do_generate) {
            std::vector<Table> warm;
            generate(warm);
            sort_tables(warm);
            if (do_lookup) check_recoveries(lookup(warm));
        }

        for (int rep = 0; rep < reps; ++rep) {
            if (do_generate) {
                tables.clear();
                auto t0 = Clock::now();
                generate(tables);
                auto t1 = Clock::now();
                sort_tables(tables);
                auto t2 = Clock::now();

                Row row;
                fill_common(row, cfg, hardware, mode, "generate");
                row.thread_count = (mode == "openmp") ? std::optional<int>(threads) : std::nullopt;
                row.repetition = rep;
                row.generation_ms = elapsed_ms(t0, t1);
                row.sort_ms = elapsed_ms(t1, t2);
                append_row(csv, row);
                print_summary(row);
            }

            if (do_lookup) {
                auto t0 = Clock::now();
                BatchResult result = lookup(tables);
                auto t1 = Clock::now();
                check_recoveries(result);

                Row row;
                fill_common(row, cfg, hardware, mode, "lookup");
                row.thread_count = (mode == "openmp") ? std::optional<int>(threads) : std::nullopt;
                row.repetition = rep;
                row.lookup_ms = elapsed_ms(t0, t1);
                fill_batch(row, result);
                row.original_key_matches = count_original_key_matches(result, targets.original_keys);
                append_row(csv, row);
                print_summary(row);
            }
        }
    };

    if (cfg.mode == "sequential" || cfg.mode == "benchmark") {
        run_cpu("sequential", 0);
    }
    if (cfg.mode == "openmp" || cfg.mode == "benchmark") {
        if (!openmp_enabled()) {
            std::cout << "OpenMP is not enabled in this build; skipping OpenMP benchmarks.\n";
        } else {
            for (int threads : cfg.threads) {
                if (threads >= 1) run_cpu("openmp", threads);
            }
        }
    }

#ifdef RAINBOW_HAS_CUDA
    if (cfg.mode == "cuda" || cfg.mode == "benchmark") {
        if (!cuda::available()) {
            std::cout << "No CUDA device available; skipping GPU benchmarks.\n";
        } else {
            const std::string gpu_hardware = hardware + " + " + cuda::device_name();
            for (int block_size : cfg.block_sizes) {
                if (block_size < 1) continue;

                // One-time table construction + upload (setup), also serves as warm-up.
                std::vector<ChainRecord> setup_records;
                double setup_kernel = 0;
                double setup_e2e = 0;
                cuda::generate_records(start_keys, cfg, setup_records, block_size, setup_kernel,
                                       setup_e2e);
                std::vector<Table> setup_tables = tables_from_records(setup_records, cfg);
                sort_tables(setup_tables);
                double setup_upload = 0;
                cuda::DeviceTables* device_tables =
                    cuda::upload_tables(setup_tables, cfg, setup_upload);
                if (do_lookup) {
                    double k = 0;
                    double e = 0;
                    auto tasks = cuda::lookup_batch(device_tables, targets.ciphertexts, cfg,
                                                    block_size, k, e);
                    check_recoveries(
                        aggregate_tasks(tasks, targets.ciphertexts, cfg.table_count,
                                        cfg.chain_length));
                }
                std::cout << "[cuda] one-time table upload: " << setup_upload << " ms\n";

                for (int rep = 0; rep < reps; ++rep) {
                    if (do_generate) {
                        std::vector<ChainRecord> records;
                        double generation_kernel_ms = 0;
                        double generation_e2e_ms = 0;
                        auto t0 = Clock::now();
                        cuda::generate_records(start_keys, cfg, records, block_size,
                                               generation_kernel_ms, generation_e2e_ms);
                        auto t1 = Clock::now();
                        std::vector<Table> tables = tables_from_records(records, cfg);
                        sort_tables(tables);
                        auto t2 = Clock::now();

                        Row row;
                        fill_common(row, cfg, gpu_hardware, "cuda", "generate");
                        row.block_size = block_size;
                        row.repetition = rep;
                        row.generation_ms = elapsed_ms(t0, t1);
                        row.sort_ms = elapsed_ms(t1, t2);
                        row.upload_ms = (rep == 0) ? std::optional<double>(setup_upload)
                                                   : std::nullopt;
                        row.kernel_ms = generation_kernel_ms;
                        row.end_to_end_ms = generation_e2e_ms;
                        row.transfer_ms = generation_e2e_ms - generation_kernel_ms;
                        append_row(csv, row);
                        print_summary(row);
                    }

                    if (do_lookup) {
                        double kernel_ms = 0;
                        double end_to_end_ms = 0;
                        auto tasks = cuda::lookup_batch(device_tables, targets.ciphertexts, cfg,
                                                        block_size, kernel_ms, end_to_end_ms);
                        BatchResult result =
                            aggregate_tasks(tasks, targets.ciphertexts, cfg.table_count,
                                            cfg.chain_length);
                        check_recoveries(result);

                        Row row;
                        fill_common(row, cfg, gpu_hardware, "cuda", "lookup");
                        row.block_size = block_size;
                        row.repetition = rep;
                        row.lookup_ms = end_to_end_ms;
                        row.kernel_ms = kernel_ms;
                        row.end_to_end_ms = end_to_end_ms;
                        row.transfer_ms = end_to_end_ms - kernel_ms;
                        fill_batch(row, result);
                        row.original_key_matches =
                            count_original_key_matches(result, targets.original_keys);
                        append_row(csv, row);
                        print_summary(row);
                    }
                }
                cuda::free_tables(device_tables);
            }
        }
    }
#else
    if (cfg.mode == "cuda") {
        std::cout << "This build has no CUDA support. Configure with -DENABLE_CUDA=ON on an "
                     "NVIDIA host.\n";
        return 1;
    }
#endif

    csv.flush();
    return 0;
}

}  // namespace rainbow
