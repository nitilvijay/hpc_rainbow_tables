#pragma once

#include <algorithm>
#include <cstdint>
#include <utility>

#include "rainbow_common.hpp"

namespace rainbow {

// All records in a sorted table whose endpoint equals `endpoint`.
inline std::pair<std::vector<ChainRecord>::const_iterator, std::vector<ChainRecord>::const_iterator>
endpoint_range(const Table& table, uint32_t endpoint) {
    const ChainRecord probe{0u, endpoint};
    auto less = [](const ChainRecord& a, const ChainRecord& b) { return a.endpoint < b.endpoint; };
    auto lower = std::lower_bound(table.records.begin(), table.records.end(), probe, less);
    auto upper = std::upper_bound(lower, table.records.end(), probe, less);
    return {lower, upper};
}

}  // namespace rainbow
