#ifndef AUTOQC_AFFINITY_HPP
#define AUTOQC_AFFINITY_HPP

#include <algorithm>
#include <array>
#include <cerrno>
#include <charconv>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <new>
#include <span>
#include <string_view>
#include <system_error>
#include <utility>

#include "utils/allocator.hpp"
#include "utils/cast.hpp"

#if defined(__linux__)
#include <fcntl.h>
#include <stdlib.h>
#include <unistd.h>

#include <linux/mempolicy.h>
#include <sys/syscall.h>
#endif
#if defined(_OPENMP)
#include <omp.h>
#endif

namespace autoqc {

struct CpuBindingInfo {
  int socket = -1;
  int cores = 0;
  int logical_cpus = 0;
  int threads = 0;
  int numa_nodes = 0;
  bool memory_bound = false;
};

class CpuBindingBackend {
 public:
  // Startup configuration, before MPI/OpenMP/BLAS initialization. Temporary
  // metadata uses allocator; the kernel copies masks and owns the final policy.
  static CpuBindingInfo Bind(int socket, Allocator allocator, int threads,
                             bool memory) {
    ArrayRequire(socket >= 0 && threads >= 0, ArrayErrorCode::kThread);
#if defined(__linux__)
    ArrayRequire(syscall(SYS_gettid) == getpid() && ThreadCount() == 1,
                 ArrayErrorCode::kThread);
    auto original = Mask(allocator);
    auto selected = Take<std::byte>(allocator, original.Size());
    auto single = Take<std::byte>(allocator, original.Size());
    auto core_ids = Take<int>(allocator, ArrayMultiply(original.Size(), 8));
    CpuBindingInfo info;
    info.socket = socket;
    for (std::size_t cpu = 0; cpu < core_ids.Size(); ++cpu) {
      if (!Has(original.Span(), cpu) ||
          CpuInteger(cpu, "/topology/physical_package_id") != socket) {
        continue;
      }
      // A sibling-set representative stays unique across dies in one socket.
      const auto core = CpuInteger(cpu, "/topology/core_cpus_list");
      bool seen = false;
      for (std::size_t other = 0; other < cpu; ++other) {
        seen |= Has(selected.Span(), other) && core_ids.Span()[other] == core;
      }
      core_ids.Span()[cpu] = core;
      Set(selected.Span(), cpu);
      ++info.logical_cpus;
      info.cores += !seen;
    }
    ArrayRequire(info.cores > 0 && threads <= info.cores,
                 ArrayErrorCode::kThread);
    info.threads = threads ? threads : info.cores;
#if !defined(_OPENMP)
    ArrayRequire(threads <= 1, ArrayErrorCode::kThread);
    info.threads = 1;
#endif
    Buffer<std::byte> old_nodes, nodes;
    int old_policy = MPOL_DEFAULT;
    if (memory) {
      std::size_t bytes = original.Size();
      for (;;) {
        old_nodes = Take<std::byte>(allocator, bytes);
        if (syscall(SYS_get_mempolicy, &old_policy, old_nodes.Data(),
                    ArrayMultiply(bytes, 8), nullptr, 0) == 0) {
          break;
        }
        ArrayRequire(errno == EINVAL, ArrayErrorCode::kBackend);
        bytes = ArrayMultiply(bytes, 2);
      }
      nodes = Take<std::byte>(allocator, old_nodes.Size());
    }
    constexpr std::array kNames{"OMP_PLACES", "OMP_PROC_BIND",
                                "OMP_NUM_THREADS"};
    std::array<Buffer<char>, kNames.size()> old_env;
    for (std::size_t i = 0; i < kNames.size(); ++i) {
      if (const auto* value = std::getenv(kNames[i])) {
        old_env[i] = Take<char>(allocator, ArraySizeAdd(std::strlen(value), 1));
        std::copy_n(value, old_env[i].Size(), old_env[i].Data());
      }
    }
    // Allocate OpenMP place-query backing before changing process state.
    auto place = Take<int>(allocator, core_ids.Size());
    std::array<char, 32> thread_text{};
    const auto text = std::to_chars(thread_text.data(),
                                    thread_text.data() + thread_text.size() - 1,
                                    info.threads);
    ArrayRequire(text.ec == std::errc{}, ArrayErrorCode::kThread);
    bool cpu_changed = false, memory_changed = false, env_changed = false;
    try {
      if (memory) {
        // getcpu avoids allocating directory-iterator/string metadata. These
        // startup migrations affect only this single-threaded process.
        for (std::size_t cpu = 0; cpu < core_ids.Size(); ++cpu) {
          if (!Has(selected.Span(), cpu)) {
            continue;
          }
          std::ranges::fill(single.Span(), std::byte{});
          Set(single.Span(), cpu);
          Apply(single.Span());
          cpu_changed = true;
          unsigned actual = 0, node = 0;
          ArrayRequire(syscall(SYS_getcpu, &actual, &node, nullptr) == 0 &&
                           actual == cpu && node < nodes.Size() * 8,
                       ArrayErrorCode::kBackend);
          if (!Has(nodes.Span(), node)) {
            ++info.numa_nodes;
            Set(nodes.Span(), node);
          }
        }
      }
      Apply(selected.Span());
      cpu_changed = true;
      if (memory) {
        ArrayRequire(syscall(SYS_set_mempolicy, MPOL_BIND, nodes.Data(),
                             ArrayMultiply(nodes.Size(), 8)) == 0,
                     ArrayErrorCode::kBackend);
        memory_changed = true;
      }
      env_changed = true;
      ArrayRequire(setenv(kNames[0], "cores", 1) == 0 &&
                       setenv(kNames[1], "close", 1) == 0 &&
                       setenv(kNames[2], thread_text.data(), 1) == 0,
                   ArrayErrorCode::kBackend);
#if defined(_OPENMP)
      ArrayRequire(omp_get_level() == 0 && omp_get_num_places() == info.cores &&
                       omp_get_proc_bind() == omp_proc_bind_close,
                   ArrayErrorCode::kThread);
      std::ranges::fill(single.Span(), std::byte{});
      for (int p = 0; p < omp_get_num_places(); ++p) {
        const auto count = omp_get_place_num_procs(p);
        ArrayRequire(count > 0 && as<std::size_t>(count) <= place.Size(),
                     ArrayErrorCode::kThread);
        omp_get_place_proc_ids(p, place.Data());
        for (const auto cpu : place.Span().first(count)) {
          ArrayRequire(cpu >= 0 && as<std::size_t>(cpu) < selected.Size() * 8 &&
                           Has(selected.Span(), cpu) &&
                           !Has(single.Span(), cpu),
                       ArrayErrorCode::kThread);
          Set(single.Span(), cpu);
        }
      }
      ArrayRequire(std::ranges::equal(single.Span(), selected.Span()),
                   ArrayErrorCode::kThread);
#endif
      // OpenMP may pin its primary thread while initializing places. Keep the
      // whole chosen mask for subsequently created threads or exec children.
      Apply(selected.Span());
#if defined(_OPENMP)
      omp_set_dynamic(0);
      omp_set_num_threads(info.threads);
#endif
      info.memory_bound = memory;
      return info;
    } catch (...) {
      bool restored = true;
      if (memory_changed) {
        const auto mode = old_policy & ~MPOL_MODE_FLAGS;
        const bool no_mask = mode == MPOL_DEFAULT || mode == MPOL_LOCAL;
        restored &= syscall(SYS_set_mempolicy, old_policy,
                            no_mask ? nullptr : old_nodes.Data(),
                            no_mask ? 0 : old_nodes.Size() * 8) == 0;
      }
      if (cpu_changed) {
        restored &= syscall(SYS_sched_setaffinity, 0, original.Size(),
                            original.Data()) == 0;
      }
      if (env_changed) {
        for (std::size_t i = 0; i < kNames.size(); ++i) {
          restored &= old_env[i].Size()
                          ? setenv(kNames[i], old_env[i].Data(), 1) == 0
                          : unsetenv(kNames[i]) == 0;
        }
      }
      if (!restored) {
        std::terminate();
      }
      throw;
    }
#else
    (void)allocator;
    (void)memory;
    throw ArrayError(ArrayErrorCode::kBackend);
#endif
  }

 private:
  template <class T>
  static Buffer<T> Take(Allocator allocator, std::size_t count) {
    auto result = Buffer<T>::Create(allocator, count);
    if (!result) {
      throw std::bad_alloc();
    }
    return std::move(result).Value();
  }
#if defined(__linux__)
  static bool Has(std::span<const std::byte> mask, std::size_t bit) {
    return (std::to_integer<unsigned>(mask[bit / 8]) & (1U << (bit % 8))) != 0;
  }
  static void Set(std::span<std::byte> mask, std::size_t bit) {
    mask[bit / 8] |= std::byte(1U << (bit % 8));
  }
  static void Apply(std::span<const std::byte> mask) {
    ArrayRequire(
        syscall(SYS_sched_setaffinity, 0, mask.size(), mask.data()) == 0,
        ArrayErrorCode::kThread);
  }
  static Buffer<std::byte> Mask(Allocator allocator) {
    for (std::size_t bytes = 128;; bytes = ArrayMultiply(bytes, 2)) {
      auto result = Take<std::byte>(allocator, bytes);
      if (syscall(SYS_sched_getaffinity, 0, bytes, result.Data()) >= 0) {
        return result;
      }
      ArrayRequire(errno == EINVAL, ArrayErrorCode::kBackend);
    }
  }
  static int ReadInteger(const char* path, std::string_view field = {}) {
    const int file = open(path, O_RDONLY | O_CLOEXEC);
    ArrayRequire(file >= 0, ArrayErrorCode::kBackend);
    std::array<char, 8192> text{};
    const auto bytes = read(file, text.data(), text.size());
    const auto closed = close(file);
    ArrayRequire(bytes > 0 && closed == 0, ArrayErrorCode::kBackend);
    auto value = std::string_view(text.data(), as<std::size_t>(bytes));
    if (!field.empty()) {
      const auto start = value.find(field);
      ArrayRequire(start != std::string_view::npos, ArrayErrorCode::kBackend);
      value.remove_prefix(start + field.size());
    }
    while (!value.empty() && (value.front() == ' ' || value.front() == '\t')) {
      value.remove_prefix(1);
    }
    int result = -1;
    const auto parsed =
        std::from_chars(value.data(), value.data() + value.size(), result);
    ArrayRequire(parsed.ec == std::errc{} && result >= 0,
                 ArrayErrorCode::kBackend);
    return result;
  }
  static int ThreadCount() {
    return ReadInteger("/proc/self/status", "\nThreads:");
  }
  static int CpuInteger(std::size_t cpu, std::string_view suffix) {
    constexpr std::string_view kPrefix = "/sys/devices/system/cpu/cpu";
    std::array<char, 128> path{};
    auto* end = std::copy(kPrefix.begin(), kPrefix.end(), path.begin());
    const auto number = std::to_chars(end, path.data() + path.size(), cpu);
    ArrayRequire(number.ec == std::errc{} &&
                     suffix.size() < as<std::size_t>(path.data() + path.size() -
                                                     number.ptr),
                 ArrayErrorCode::kBackend);
    std::copy(suffix.begin(), suffix.end(), number.ptr);
    return ReadInteger(path.data());
  }
#endif
};

inline CpuBindingInfo BindCpuSocket(int socket, Allocator allocator,
                                    int threads = 0, bool bind_memory = true) {
  return CpuBindingBackend::Bind(socket, allocator, threads, bind_memory);
}

}  // namespace autoqc

#endif  // AUTOQC_AFFINITY_HPP
