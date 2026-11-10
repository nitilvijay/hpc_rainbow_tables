#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "benchmark.hpp"
#include "config.hpp"
#include "rainbow_common.hpp"

namespace {

uint32_t parse_u32(const std::string& text) {
    size_t consumed = 0;
    unsigned long value = std::stoul(text, &consumed, 0);  // base 0: decimal or 0x...
    if (consumed != text.size() || value > 0xFFFFFFFFul) {
        throw std::invalid_argument("invalid 32-bit value: " + text);
    }
    return static_cast<uint32_t>(value);
}

int parse_int(const std::string& text) {
    size_t consumed = 0;
    long value = std::stol(text, &consumed, 10);
    if (consumed != text.size()) throw std::invalid_argument("invalid integer: " + text);
    return static_cast<int>(value);
}

std::vector<int> parse_int_list(const std::string& text) {
    std::vector<int> values;
    size_t begin = 0;
    while (begin <= text.size()) {
        size_t comma = text.find(',', begin);
        std::string token = text.substr(begin, comma == std::string::npos ? std::string::npos
                                                                         : comma - begin);
        if (!token.empty()) values.push_back(parse_int(token));
        if (comma == std::string::npos) break;
        begin = comma + 1;
    }
    if (values.empty()) throw std::invalid_argument("empty list: " + text);
    return values;
}

void print_usage() {
    std::cout
        << "Rainbow table parallel benchmark\n"
        << "Usage: rainbow [options]\n\n"
        << "  --mode sequential|openmp|cuda|benchmark   (default: benchmark)\n"
        << "  --operation generate|lookup|all           (default: all)\n"
        << "  --keyspace-bits N        key space is [0, 2^N)     (default 20)\n"
        << "  --chain-length T         transformations per chain (default 256)\n"
        << "  --chains-per-table M     chains per table          (default 4096)\n"
        << "  --tables L               number of tables          (default 4)\n"
        << "  --batch-size B           lookup targets            (default 256)\n"
        << "  --threads 1,2,4,8        OpenMP thread counts      (default 1,2,4,8)\n"
        << "  --block-size 256,128,512 CUDA block sizes          (default 256,128,512)\n"
        << "  --seed 0xC0FFEE12        start-key and reduction seed\n"
        << "  --target-mode random|hit|mixed  target ciphertexts (default random)\n"
        << "  --repetitions R          measured repetitions      (default 5)\n"
        << "  --output DIR             CSV output directory      (default results)\n"
        << "  --start-keys FILE        load if present, else generate and save\n"
        << "  --hardware-label TEXT    label stored in CSV rows\n"
        << "  --help                   show this message\n";
}

}  // namespace

int main(int argc, char** argv) {
    rainbow::Config cfg;
    try {
        for (int i = 1; i < argc; ++i) {
            std::string arg = argv[i];
            auto next = [&](const char* name) -> std::string {
                if (i + 1 >= argc) throw std::invalid_argument(std::string("missing value for ") + name);
                return argv[++i];
            };

            if (arg == "--help" || arg == "-h") {
                print_usage();
                return 0;
            } else if (arg == "--mode") {
                cfg.mode = next("--mode");
            } else if (arg == "--operation") {
                cfg.operation = next("--operation");
            } else if (arg == "--keyspace-bits") {
                cfg.keyspace_bits = parse_u32(next("--keyspace-bits"));
            } else if (arg == "--chain-length") {
                cfg.chain_length = parse_u32(next("--chain-length"));
            } else if (arg == "--chains-per-table") {
                cfg.chains_per_table = parse_u32(next("--chains-per-table"));
            } else if (arg == "--tables") {
                cfg.table_count = parse_u32(next("--tables"));
            } else if (arg == "--batch-size") {
                cfg.batch_size = parse_u32(next("--batch-size"));
            } else if (arg == "--threads") {
                cfg.threads = parse_int_list(next("--threads"));
            } else if (arg == "--block-size") {
                cfg.block_sizes = parse_int_list(next("--block-size"));
            } else if (arg == "--seed") {
                cfg.seed = parse_u32(next("--seed"));
            } else if (arg == "--repetitions") {
                cfg.repetitions = parse_int(next("--repetitions"));
            } else if (arg == "--output") {
                cfg.output_dir = next("--output");
            } else if (arg == "--start-keys") {
                cfg.start_keys_path = next("--start-keys");
            } else if (arg == "--target-mode") {
                cfg.target_mode = next("--target-mode");
            } else if (arg == "--hardware-label") {
                cfg.hardware_label = next("--hardware-label");
            } else {
                std::cerr << "unknown option: " << arg << "\n";
                print_usage();
                return 2;
            }
        }

        if (cfg.mode != "sequential" && cfg.mode != "openmp" && cfg.mode != "cuda" &&
            cfg.mode != "benchmark") {
            throw std::invalid_argument("--mode must be sequential, openmp, cuda or benchmark");
        }
        if (cfg.operation != "generate" && cfg.operation != "lookup" && cfg.operation != "all") {
            throw std::invalid_argument("--operation must be generate, lookup or all");
        }
        if (cfg.keyspace_bits == 0 || cfg.keyspace_bits > 32) {
            throw std::invalid_argument("--keyspace-bits must be in [1, 32]");
        }
        if (cfg.chain_length == 0) throw std::invalid_argument("--chain-length must be positive");
        if (cfg.table_count == 0) throw std::invalid_argument("--tables must be positive");
        if (cfg.chains_per_table == 0) {
            throw std::invalid_argument("--chains-per-table must be positive");
        }
        const uint64_t total_chains = static_cast<uint64_t>(cfg.table_count) * cfg.chains_per_table;
        const uint64_t keyspace_size =
            (cfg.keyspace_bits >= 32) ? (1ull << 32) : (1ull << cfg.keyspace_bits);
        if (total_chains > keyspace_size) {
            throw std::invalid_argument("total chains exceed the key space");
        }
        if (cfg.batch_size == 0) throw std::invalid_argument("--batch-size must be positive");
        if (cfg.repetitions < 1) throw std::invalid_argument("--repetitions must be >= 1");
        if (cfg.target_mode != "random" && cfg.target_mode != "hit" &&
            cfg.target_mode != "mixed") {
            throw std::invalid_argument("--target-mode must be random, hit or mixed");
        }
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << "\n";
        return 2;
    }

    try {
        return rainbow::run_benchmark(cfg);
    } catch (const std::exception& error) {
        std::cerr << "fatal: " << error.what() << "\n";
        return 1;
    }
}
