// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#include "litnicelm_utils/process_run_id.hpp"

#include <ctime>
#include <iomanip>
#include <random>
#include <sstream>

namespace {

std::string make_process_run_id() {
  const std::time_t now = std::time(nullptr);
  std::tm local{};
  localtime_r(&now, &local);
  std::random_device rd;
  std::ostringstream id;
  id << std::put_time(&local, "%Y%m%d-%H%M%S") << "-" << std::hex << std::setw(4)
     << std::setfill('0') << (rd() & 0xffffu);
  return id.str();
}

} // namespace

const std::string &ProcessRunId::get() {
  static const std::string id = make_process_run_id();
  return id;
}
