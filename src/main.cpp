#include <fcntl.h>
#include <signal.h>
#include <stdlib.h>
#include <time.h>
#include <unistd.h>

#include <array>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <initializer_list>
#include <iterator>
#include <memory>
#include <memory_resource>
#include <new>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include <sys/file.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>

#if defined(__APPLE__)
#include <mach-o/dyld.h>
#endif

#include "mol/basis.hpp"
#include "utils/cast.hpp"
#include "utils/msg.hpp"

namespace autoqc {

struct CliFailure {
  int code;
};
using CliFile = std::unique_ptr<std::FILE, decltype(&std::fclose)>;
using CliArguments = std::pmr::vector<std::pmr::string>;

static void Fail(const char* reason, const char* path = "") {
  autoqc::msg::print<0>(stderr, "autoqc: {}{}{}\n", reason, *path ? ": " : "",
                        path);
  throw CliFailure{2};
}
static std::string_view Environment(const char* key) {
  const auto* value = std::getenv(key);
  return value ? value : "";
}
static std::pmr::string Absolute(const char* path,
                                 std::pmr::memory_resource* resource) {
  std::array<char, 32768> resolved{};
  if (!realpath(path, resolved.data())) {
    Fail(std::strerror(errno), path);
  }
  return {resolved.data(), resource};
}
static std::pmr::string ExecutableDirectory(
    std::pmr::memory_resource* resource) {
  std::array<char, 32768> buffer{};
#if defined(__APPLE__)
  auto size = as<std::uint32_t>(buffer.size());
  if (_NSGetExecutablePath(buffer.data(), &size) != 0) {
    Fail("executable path is too long");
  }
#else
  const auto bytes =
      readlink("/proc/self/exe", buffer.data(), buffer.size() - 1);
  if (bytes <= 0 || as<std::size_t>(bytes) == buffer.size() - 1) {
    Fail("cannot locate autoqc executable");
  }
  buffer[as<std::size_t>(bytes)] = '\0';
#endif
  auto path = Absolute(buffer.data(), resource);
  path.resize(path.find_last_of('/') + 1);
  return path;
}
static std::pmr::string OutputPath(const char* path,
                                   std::pmr::memory_resource* resource);
static std::pmr::string ResolveTool(std::string_view tool,
                                    std::pmr::memory_resource* resource,
                                    bool required = true) {
  if (tool.find('/') != std::string_view::npos) {
    const std::pmr::string name(tool, resource);
    // clang++ may be a symlink to clang: its invocation name selects C++
    // linking. Resolve the directory without changing that final component.
    return OutputPath(name.c_str(), resource);
  }
  auto paths = Environment("PATH");
  while (!paths.empty()) {
    const auto end = paths.find(':');
    const auto directory = paths.substr(0, end);
    std::pmr::string candidate(directory.empty() ? "." : directory, resource);
    candidate += '/';
    candidate += tool;
    if (access(candidate.c_str(), X_OK) == 0) {
      return OutputPath(candidate.c_str(), resource);
    }
    paths.remove_prefix(directory.size() +
                        (end == std::string_view::npos ? 0 : 1));
  }
  if (required) {
    Fail("required tool not found on PATH",
         std::pmr::string(tool, resource).c_str());
  }
  return std::pmr::string(resource);
}
static void Directories(const std::pmr::string& path) {
  for (std::size_t i = 1; i <= path.size(); ++i) {
    if (i == path.size() || path[i] == '/') {
      std::pmr::string prefix(path.data(), i, path.get_allocator());
      if (mkdir(prefix.c_str(), 0700) != 0 && errno != EEXIST) {
        Fail(std::strerror(errno), prefix.c_str());
      }
    }
  }
}
static std::pmr::string OutputPath(const char* path,
                                   std::pmr::memory_resource* resource) {
  const std::string_view input(path);
  const auto slash = input.find_last_of('/');
  const std::pmr::string directory(
      slash == std::string_view::npos ? "." : input.substr(0, slash + 1),
      resource);
  auto result = Absolute(directory.c_str(), resource);
  result += '/';
  result += input.substr(slash == std::string_view::npos ? 0 : slash + 1);
  return result;
}
static void HashFile(BasisHash& hash, const char* path) {
  CliFile file(std::fopen(path, "rb"), std::fclose);
  if (!file) {
    Fail(std::strerror(errno), path);
  }
  std::array<unsigned char, 8192> bytes{};
  while (!std::feof(file.get())) {
    const auto count = std::fread(bytes.data(), 1, bytes.size(), file.get());
    if (std::ferror(file.get())) {
      Fail("cannot read identity file", path);
    }
    for (std::size_t b = 0; b < count; ++b) {
      hash.Byte(bytes[b]);
    }
  }
}
static std::pmr::string CmakeString(std::string_view text,
                                    std::pmr::memory_resource* resource) {
  std::pmr::string delimiter("=", resource), close(resource);
  do {
    close = ']';
    close += delimiter;
    close += ']';
    if (text.find(close) == std::string_view::npos) {
      break;
    }
    delimiter += '=';
  } while (true);
  std::pmr::string result("[", resource);
  result += delimiter;
  result += '[';
  result += text;
  result += close;
  return result;
}

// Signal handlers need process-wide sig_atomic_t storage at this OS boundary.
static volatile std::sig_atomic_t cli_child = 0, cli_signal = 0;
static void Interrupt(int signal) {
  const int previous_errno = errno;
  cli_signal = signal;
  if (cli_child > 0) {
    kill(-cli_child, signal);
  }
  errno = previous_errno;
}
static void Foreground(pid_t group) {
  const auto previous = std::signal(SIGTTOU, SIG_IGN);
  tcsetpgrp(STDIN_FILENO, group);
  std::signal(SIGTTOU, previous);
}
static int Process(const CliArguments& arguments, bool build,
                   std::pmr::memory_resource* resource) {
  std::pmr::vector<char*> pointers(resource);
  for (const auto& arg : arguments) {
    pointers.push_back(const_cast<char*>(arg.c_str()));
  }
  pointers.push_back(nullptr);
  // Record early interrupts before there is a child group to forward to.
  cli_signal = 0;
  cli_child = 0;
  const auto old_int = std::signal(SIGINT, Interrupt),
             old_term = std::signal(SIGTERM, Interrupt);
  const auto terminal_group =
      !build && isatty(STDIN_FILENO) ? tcgetpgrp(STDIN_FILENO) : pid_t{-1};
  const auto child = fork();
  if (child == -1) {
    std::signal(SIGINT, old_int);
    std::signal(SIGTERM, old_term);
    Fail("cannot start child process");
  }
  if (!child) {
    setpgid(0, 0);
    std::signal(SIGINT, SIG_DFL);
    std::signal(SIGTERM, SIG_DFL);
    if (cli_signal) {
      _exit(128 + cli_signal);
    }
    if (build) {
      dup2(STDERR_FILENO, STDOUT_FILENO);
    }
    execv(pointers.front(), pointers.data());
    msg::println<0>(stderr, "{}: {}", pointers.front(), std::strerror(errno));
    _exit(127);
  }
  setpgid(child, child);
  if (terminal_group == getpgrp()) {
    Foreground(child);
    kill(child, SIGCONT);
  }
  cli_child = child;
  if (cli_signal) {
    kill(-child, cli_signal);
  }
  int status = 0;
  bool stopping = false;
  auto deadline = std::chrono::steady_clock::time_point::max();
  while (true) {
    const auto waited = waitpid(child, &status, WNOHANG);
    if (waited == child) {
      break;
    }
    if (waited < 0 && errno != EINTR) {
      Fail("cannot wait for child process");
    }
    if (cli_signal && !stopping) {
      stopping = true;
      deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    }
    if (stopping && std::chrono::steady_clock::now() >= deadline) {
      kill(-child, SIGKILL);
    }
    const timespec delay{0, 10000000};
    nanosleep(&delay, nullptr);
  }
  cli_child = 0;
  if (terminal_group == getpgrp()) {
    Foreground(terminal_group);
  }
  std::signal(SIGINT, old_int);
  std::signal(SIGTERM, old_term);
  return WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
}

class CliLock {
 public:
  explicit CliLock(const char* path)
      : fd_(open(path, O_CREAT | O_RDWR | O_CLOEXEC, 0600)) {
    if (fd_ < 0) {
      Fail("cannot lock build cache", path);
    }
    if (flock(fd_, LOCK_EX) != 0) {
      close(fd_);
      Fail("cannot lock build cache", path);
    }
  }
  CliLock(const CliLock&) = delete;
  CliLock& operator=(const CliLock&) = delete;
  ~CliLock() {
    if (fd_ >= 0) {
      close(fd_);
    }
  }

 private:
  int fd_;
};
static int Positive(std::string_view text) {
  int value = 0;
  const auto [end, error] =
      std::from_chars(text.data(), text.data() + text.size(), value);
  if (error != std::errc{} || end != text.data() + text.size() || value < 1) {
    Fail("expected positive integer");
  }
  return value;
}
static void Memory(std::string_view text) {
  std::size_t value = 0;
  const auto [end, error] =
      std::from_chars(text.data(), text.data() + text.size(), value);
  const auto suffix = text.substr(as<std::size_t>(end - text.data()));
  std::size_t scale = 1;
  if (suffix == "KiB") {
    scale = 1024;
  } else if (suffix == "MiB") {
    scale = std::size_t{1024} * 1024;
  } else if (suffix == "GiB") {
    scale = std::size_t{1024} * 1024 * 1024;
  } else if (!suffix.empty() && suffix != "B") {
    Fail("memory expects bytes or KiB/MiB/GiB");
  }
  if (error != std::errc{} || !value || value > kMaxAllocation / scale) {
    Fail("invalid memory budget");
  }
}
static void CopyProgram(const char* source, const std::pmr::string& output,
                        std::pmr::memory_resource* resource) {
  std::array<char, 32> pid{};
  const auto pid_text =
      msg::format_to_n(pid.data(), pid.size() - 1, "{}", as<int>(getpid()));
  *pid_text.out = '\0';
  std::pmr::string temporary(output, resource);
  temporary += ".autoqc-";
  temporary += pid.data();
  CliFile input(std::fopen(source, "rb"), std::fclose);
  if (!input) {
    Fail("cannot open built executable", source);
  }
  CliFile file(std::fopen(temporary.c_str(), "wbx"), std::fclose);
  if (!file) {
    Fail("cannot copy executable", output.c_str());
  }
  std::array<char, 8192> buffer{};
  bool okay = true;
  while (!std::feof(input.get())) {
    const auto bytes = std::fread(buffer.data(), 1, buffer.size(), input.get());
    if (std::ferror(input.get()) ||
        autoqc::msg::write(file.get(), {buffer.data(), bytes}) != bytes) {
      okay = false;
      break;
    }
  }
  okay = std::fflush(file.get()) == 0 && okay;
  file.reset();
  if (!okay || chmod(temporary.c_str(), 0755) ||
      rename(temporary.c_str(), output.c_str())) {
    unlink(temporary.c_str());
    Fail("cannot publish executable", output.c_str());
  }
}

static bool SourceNeedsDmrg(std::string_view text) {
  for (const std::string_view token : std::initializer_list<std::string_view>{
           "ci/dmrg", "ic/dmrg_reference", "ic/mps_integrals",
           "nevpt2/mps_response", "nevpt2/uncontracted", "mrci/mps",
           "block2.hpp", "AUTOQC_USE_BLOCK2", "DMRGSolver", "DMRGSCF",
           "DMRGReference", "BigSite", "MpsNevpt2", "block2::"}) {
    if (text.find(token) != std::string_view::npos) {
      return true;
    }
  }
  return false;
}

static int Cli(std::span<const char* const> arguments) {
  if (arguments.size() == 2 && std::string_view(arguments[1]) == "--help") {
    autoqc::msg::println<0>(
        "{}",
        "autoqc build|run file.cpp [-o program] [--memory 2GiB] [--threads 8]\n"
        "  [--cache-dir path] [--build-type Debug|Release|RelWithDebInfo]\n"
        "  [--compiler path] [--jobs N] [--dmrg] [-- program arguments]");
    return 0;
  }
  if (arguments.size() < 3) {
    Fail("usage: autoqc build|run file.cpp [options] [-- arguments]");
  }
  const std::string_view command(arguments[1]);
  if (command != "build" && command != "run") {
    Fail("expected build or run");
  }
  BudgetAllocator budget(SystemAllocator(), std::size_t{64} * 1024 * 1024);
  PmrResource resource(budget.GetAllocator());
  std::pmr::string cache(Environment("AUTOQC_CACHE_DIR"), &resource),
      compiler(Environment("CXX"), &resource);
  std::pmr::string build_type(Environment("AUTOQC_BUILD_TYPE"), &resource),
      output(&resource), memory(&resource), threads(&resource);
  if (build_type.empty()) {
    build_type = "Release";
  }
  std::pmr::string jobs("1", &resource);
  bool require_dmrg = false;
  CliArguments program_args(&resource);
  for (std::size_t i = 3; i < arguments.size(); ++i) {
    const std::string_view option(arguments[i]);
    if (option == "--") {
      for (++i; i < arguments.size(); ++i) {
        program_args.emplace_back(arguments[i]);
      }
      break;
    }
    if (option == "--dmrg") {
      require_dmrg = true;
      continue;
    }
    if (++i == arguments.size()) {
      Fail("missing option value", arguments[i - 1]);
    }
    const char* value = arguments[i];
    if (option == "-o" || option == "--output") {
      output = OutputPath(value, &resource);
    } else if (option == "--cache-dir") {
      cache = value;
    } else if (option == "--build-type") {
      build_type = value;
    } else if (option == "--compiler") {
      compiler = value;
    } else if (option == "--memory") {
      Memory(value);
      memory = value;
    } else if (option == "--threads") {
      Positive(value);
      threads = value;
    } else if (option == "--jobs") {
      Positive(value);
      jobs = value;
    } else {
      Fail("unknown option", arguments[i - 1]);
    }
  }
  if (command == "build" && !program_args.empty()) {
    Fail("program arguments require run");
  }
  if (build_type != "Release" && build_type != "Debug" &&
      build_type != "RelWithDebInfo") {
    Fail("unsupported build type");
  }
  const auto source = Absolute(arguments[2], &resource);
  if (output == source) {
    Fail("output must not overwrite source");
  }
  bool auto_dmrg = false;
  if (!require_dmrg) {
    auto source_text = ReadBasisText(source.c_str(), budget.GetAllocator(),
                                     std::size_t{16} * 1024 * 1024);
    if (source_text) {
      auto_dmrg = SourceNeedsDmrg(
          {source_text.Value().Data(), source_text.Value().Size()});
    }
  }
  const std::string_view dmrg_mode =
      require_dmrg ? "required" : (auto_dmrg ? "auto" : "none");
  const auto directory = ExecutableDirectory(&resource);
  std::pmr::string config_path(directory, &resource);
  config_path += "autoqc-driver.conf";
  auto config =
      ReadBasisText(config_path.c_str(), budget.GetAllocator(), 65536);
  if (!config) {
    throw std::bad_alloc{};
  }
  std::string_view lines(config.Value().Data(), config.Value().Size());
  const auto line = [&]() {
    const auto end = lines.find('\n');
    const auto result = lines.substr(0, end);
    lines.remove_prefix(result.size() +
                        (end == std::string_view::npos ? 0 : 1));
    return result;
  };
  std::pmr::string package(directory, &resource);
  package += line();
  package = Absolute(package.c_str(), &resource);
  std::pmr::string data(directory, &resource);
  data += line();
  data = Absolute(data.c_str(), &resource);
  const auto configured_compiler = line();
  if (compiler.empty()) {
    compiler = configured_compiler;
  }
  const auto configured_cxx_flags = line();
  compiler = ResolveTool(compiler, &resource);
  const auto cmake = ResolveTool("cmake", &resource);
  std::pmr::string generator(Environment("CMAKE_GENERATOR"), &resource);
  if (generator.empty() && !ResolveTool("ninja", &resource, false).empty()) {
    generator = "Ninja";
  }
  BasisHash identity;
  for (std::string_view value : std::initializer_list<std::string_view>{
           std::string_view(source), std::string_view(package),
           std::string_view(compiler), std::string_view(build_type),
           Environment("CXXFLAGS"), Environment("CFLAGS"),
           Environment("LDFLAGS"), Environment("CMAKE_TOOLCHAIN_FILE"),
           Environment("AUTOQC_USE_PCH"),
           Environment("AUTOQC_USE_PRECOMPILED_SCF"),
           std::string_view(generator), Environment("CMAKE_GENERATOR_PLATFORM"),
           Environment("CMAKE_GENERATOR_TOOLSET"), dmrg_mode}) {
    identity.Word(value.size());
    identity.Text(value);
  }
  if (require_dmrg || auto_dmrg) {
    for (std::string_view value : std::initializer_list<std::string_view>{
             Environment("CMAKE_PREFIX_PATH"), Environment("block2_DIR")}) {
      identity.Word(value.size());
      identity.Text(value);
    }
  }
  struct stat compiler_stat{};
  if (stat(compiler.c_str(), &compiler_stat) != 0) {
    Fail("cannot stat compiler");
  }
  identity.Word(as<std::uint64_t>(compiler_stat.st_size));
  identity.Word(as<std::uint64_t>(compiler_stat.st_mtime));
  std::pmr::string info(data, &resource);
  info += "/autoqc-build-info.txt";
  HashFile(identity, info.c_str());
  info = data;
  info += "/basis/catalog.json";
  HashFile(identity, info.c_str());
  const auto hash = identity.Finish();
  if (cache.empty()) {
    cache = Environment("XDG_CACHE_HOME");
    if (cache.empty()) {
      cache = Environment("HOME");
      cache += "/.cache";
    }
    cache += "/autoqc";
  }
  Directories(cache);
  cache = Absolute(cache.c_str(), &resource);
  cache += '/';
  for (auto byte : hash) {
    msg::format_to(std::back_inserter(cache), "{:02x}", as<unsigned>(byte));
  }
  Directories(cache);
  std::pmr::string lock_path(cache, &resource);
  lock_path += "/build.lock";
  const CliLock lock(lock_path.c_str());
  std::pmr::string project(cache, &resource);
  project += "/project";
  Directories(project);
  std::pmr::string build(cache, &resource);
  build += "/build";
  std::pmr::string cmakelists(project, &resource);
  cmakelists += "/CMakeLists.txt";
  std::pmr::string content(
      "cmake_minimum_required(VERSION 3.28)\nproject(autoqc_user LANGUAGES "
      "CXX)\n"
      "set(CMAKE_FIND_USE_PACKAGE_REGISTRY "
      "FALSE)\nset(CMAKE_FIND_USE_SYSTEM_PACKAGE_REGISTRY FALSE)\n"
      "set(CMAKE_LINK_DEPENDS_USE_LINKER FALSE)\nset(CMAKE_CXX_EXTENSIONS "
      "OFF)\nset(CMAKE_CXX_SCAN_FOR_MODULES "
      "OFF)\nset(CMAKE_EXPORT_COMPILE_COMMANDS ON)\n"
      "find_package(autoqc CONFIG REQUIRED COMPONENTS sdk PATHS ",
      &resource);
  content += CmakeString(package, &resource);
  content += " NO_DEFAULT_PATH)\nadd_executable(program ";
  content += CmakeString(source, &resource);
  content += ")\ntarget_link_libraries(program PRIVATE autoqc::sdk)\n";
  content +=
      "if(autoqc_WITH_NUMERICS)\n"
      "  find_package(autoqc CONFIG REQUIRED COMPONENTS native gto PATHS ";
  content += CmakeString(package, &resource);
  content +=
      " NO_DEFAULT_PATH)\n"
      "  target_link_libraries(program PRIVATE autoqc::native autoqc::gto)\n"
      "endif()\n";
  if (require_dmrg) {
    content += "find_package(autoqc CONFIG REQUIRED COMPONENTS dmrg PATHS ";
    content += CmakeString(package, &resource);
    content +=
        " NO_DEFAULT_PATH)\n"
        "target_link_libraries(program PRIVATE autoqc::dmrg)\n";
  } else if (auto_dmrg) {
    content +=
        "if(autoqc_WITH_BLOCK2)\n"
        "  find_package(autoqc CONFIG QUIET COMPONENTS dmrg PATHS ";
    content += CmakeString(package, &resource);
    content +=
        " NO_DEFAULT_PATH)\n"
        "  if(autoqc_dmrg_FOUND)\n"
        "    target_link_libraries(program PRIVATE autoqc::dmrg)\n"
        "  endif()\n"
        "endif()\n";
  }
  content +=
      "autoqc_precompile_target(program)\n"
      "autoqc_prepare_wick_target(program)\n";
  for (const char* property :
       {"RUNTIME_OUTPUT_DIRECTORY", "RUNTIME_OUTPUT_DIRECTORY_DEBUG",
        "RUNTIME_OUTPUT_DIRECTORY_RELEASE",
        "RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO"}) {
    content += "set_target_properties(program PROPERTIES ";
    content += property;
    content += ' ';
    content += CmakeString(build, &resource);
    content += ")\n";
  }
  CliFile existing(std::fopen(cmakelists.c_str(), "rb"), std::fclose);
  bool write = true;
  if (existing) {
    auto previous = ReadBasisText(cmakelists.c_str(), budget.GetAllocator(),
                                  std::size_t{1024} * 1024);
    write = !previous || std::string_view(previous.Value().Data(),
                                          previous.Value().Size()) != content;
  }
  if (write) {
    CliFile file(std::fopen(cmakelists.c_str(), "wb"), std::fclose);
    if (!file ||
        autoqc::msg::write(file.get(), {content.data(), content.size()}) !=
            content.size() ||
        std::fflush(file.get())) {
      Fail("cannot write cached CMake project");
    }
  }
  CliArguments configure(&resource);
  for (std::string_view value : std::initializer_list<std::string_view>{
           std::string_view(cmake), "-S", std::string_view(project), "-B",
           std::string_view(build)}) {
    configure.emplace_back(value);
  }
  configure.emplace_back("-DCMAKE_CXX_COMPILER=");
  configure.back() += compiler;
  configure.emplace_back("-DCMAKE_BUILD_TYPE=");
  configure.back() += build_type;
  configure.emplace_back("-DCMAKE_CXX_FLAGS=");
  configure.back() += configured_cxx_flags;
  if (!generator.empty()) {
    configure.emplace_back("-G");
    configure.push_back(generator);
  }
  int code = Process(configure, true, &resource);
  if (code) {
    return code;
  }
  CliArguments compile(&resource);
  for (std::string_view value : std::initializer_list<std::string_view>{
           std::string_view(cmake), "--build", std::string_view(build),
           "--config", std::string_view(build_type), "--parallel",
           std::string_view(jobs)}) {
    compile.emplace_back(value);
  }
  code = Process(compile, true, &resource);
  if (code) {
    return code;
  }
  std::pmr::string executable(build, &resource);
  executable += "/program";
  if (!output.empty()) {
    CopyProgram(executable.c_str(), output, &resource);
    executable = output;
  }
  if (command == "build") {
    autoqc::msg::println<0>("{}", executable.c_str());
    return 0;
  }
  if (!memory.empty()) {
    setenv("AUTOQC_MEMORY", memory.c_str(), 1);
  }
  if (!threads.empty()) {
    for (const char* key :
         {"AUTOQC_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"}) {
      setenv(key, threads.c_str(), 1);
    }
    setenv("OMP_MAX_ACTIVE_LEVELS", "1", 1);
    setenv("OMP_DYNAMIC", "FALSE", 1);
    setenv("MKL_DYNAMIC", "FALSE", 1);
  }
  CliArguments execute(&resource);
  execute.push_back(executable);
  for (const auto& arg : program_args) {
    execute.push_back(arg);
  }
  return Process(execute, false, &resource);
}

}  // namespace autoqc

int main(int argc, char** argv) {
  try {
    return autoqc::Cli({argv, autoqc::as<std::size_t>(argc)});
  } catch (const autoqc::CliFailure& error) {
    return error.code;
  } catch (const std::exception& error) {
    const std::array<std::string_view, 3> parts{"autoqc: ", error.what(), "\n"};
    for (const auto part : parts) {
      if (autoqc::msg::write(stderr, part) != part.size()) {
        break;
      }
    }
    return 2;
  }
}
