#ifndef AUTOQC_SCRATCH_HPP
#define AUTOQC_SCRATCH_HPP

#include <algorithm>
#include <array>
#include <cerrno>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <limits>
#include <span>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "utils/allocator.hpp"
#include "utils/parallel.hpp"
#include "utils/storage.hpp"

#if (defined(__unix__) || defined(__APPLE__)) && !defined(__EMSCRIPTEN__) && \
    !defined(__wasm__)
#include <fcntl.h>
#include <stdio.h>
#include <unistd.h>

#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/types.h>
#endif

namespace autoqc {

constexpr bool ScratchFilesystemAvailable() noexcept {
#if (defined(__unix__) || defined(__APPLE__)) && !defined(__EMSCRIPTEN__) && \
    !defined(__wasm__)
  return true;
#else
  return false;
#endif
}
enum class ScratchRetention : std::uint8_t { kDelete, kKeep, kKeepOnFailure };
enum class ScratchUse : std::uint8_t { kTemporary, kRetained, kCheckpoint };
struct ScratchPolicy {
  StorageScope scope = StorageScope::kSerial;
  ScratchRetention retention = ScratchRetention::kKeepOnFailure;
  std::size_t max_files = 16;
  std::uint64_t advisory_bytes = 0;
  bool shared_path = false;
  int root = 0;
};
struct ScratchFaults {
  bool fail_create = false;
  bool fail_cleanup = false;
  bool fail_before_replace = false;
};
struct ScratchStats {
  std::size_t metadata_bytes = 0, registered_files = 0, open_files = 0;
  std::size_t created_files = 0, deleted_files = 0, replacements = 0;
  std::uint64_t advisory_available_bytes = 0;
  bool finished = false;
};
class ScratchSession;
struct ScratchFileId {
  std::uint64_t session = 0;
  std::size_t index = 0;
  const ScratchSession* owner = nullptr;
  bool operator==(const ScratchFileId&) const = default;
};

// Fixed values avoid unbound path/string allocations, including error paths.
// Limits include the terminating zero; logical file names remain <=128 bytes.
class ScratchPath {
 public:
  void Assign(std::string_view value) {
    size_ = 0;
    Append(value);
  }
  void Append(std::string_view value) {
    StorageRequire(
        value.find('\0') == value.npos && value.size() < text_.size() - size_,
        StorageErrorCode::kName);
    std::copy(value.begin(), value.end(), text_.begin() + size_);
    size_ += value.size();
    text_[size_] = '\0';
  }
  void Component(std::string_view value) {
    if (size_ && text_[size_ - 1] != '/') {
      Append("/");
    }
    Append(value);
  }
  void Number(std::uint64_t value) {
    std::array<char, 20> number{};
    const auto result =
        std::to_chars(number.data(), number.data() + number.size(), value);
    StorageRequire(result.ec == std::errc{}, StorageErrorCode::kName);
    Append(
        {number.data(), static_cast<std::size_t>(result.ptr - number.data())});
  }
  std::string_view View() const noexcept {
    return {text_.data(), size_};
  }
  const char* CStr() const noexcept {
    return text_.data();
  }

 private:
  std::array<char, 4096> text_{};
  std::size_t size_ = 0;
};

#if (defined(__unix__) || defined(__APPLE__)) && !defined(__EMSCRIPTEN__) && \
    !defined(__wasm__)
// POSIX-only filesystem boundary. Directory leases never follow symlinks.
class ScratchDirectory {
 public:
  ScratchDirectory() = default;
  explicit ScratchDirectory(int fd) : fd_(fd) {
    StorageRequire(fd >= 0, StorageErrorCode::kIo);
  }
  ScratchDirectory(const ScratchDirectory&) = delete;
  ScratchDirectory& operator=(const ScratchDirectory&) = delete;
  ScratchDirectory(ScratchDirectory&& other) noexcept
      : fd_(std::exchange(other.fd_, -1)) {}
  ScratchDirectory& operator=(ScratchDirectory&& other) noexcept {
    if (this != &other) {
      Reset();
      fd_ = std::exchange(other.fd_, -1);
    }
    return *this;
  }
  ~ScratchDirectory() {
    Reset();
  }
  int Get() const noexcept {
    return fd_;
  }
  bool IsOpen() const noexcept {
    return fd_ >= 0;
  }
  void Close() {
    if (IsOpen()) {
      StorageRequire(close(std::exchange(fd_, -1)) == 0, StorageErrorCode::kIo);
    }
  }
  struct stat Describe() const {
    if (fd_ < 0) {
      throw StorageError(StorageErrorCode::kLifetime);
    }
    struct stat status{};
    StorageRequire(fstat(fd_, &status) == 0, StorageErrorCode::kIo);
    return status;
  }
  static ScratchDirectory OpenAt(int parent, const char* name,
                                 bool private_directory) {
    ScratchDirectory directory(
        openat(parent, name, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC));
    const auto status = directory.Describe();
    const auto uid = geteuid();
    StorageRequire(S_ISDIR(status.st_mode) &&
                       (status.st_uid == uid || status.st_uid == 0) &&
                       (!(status.st_mode & (S_IWGRP | S_IWOTH)) ||
                        (status.st_mode & S_ISVTX)),
                   StorageErrorCode::kName);
    if (private_directory) {
      StorageRequire(
          status.st_uid == uid && !(status.st_mode & (S_IRWXG | S_IRWXO)),
          StorageErrorCode::kName);
    }
    return directory;
  }
  static ScratchDirectory OpenRoot(std::string_view path) {
    StorageRequire(!path.empty() && path.front() == '/',
                   StorageErrorCode::kName);
    auto directory = OpenAt(AT_FDCWD, "/", false);
    for (std::size_t first = 1; first < path.size();) {
      const auto slash = path.find('/', first);
      const auto last = slash == path.npos ? path.size() : slash;
      const auto component = path.substr(first, last - first);
      StorageRequire(component != "..", StorageErrorCode::kName);
      if (!component.empty() && component != ".") {
        ScratchPath name;
        name.Assign(component);
        directory = OpenAt(directory.Get(), name.CStr(), false);
      }
      first = last + 1;
    }
    return directory;
  }
  // Remove only the entry still naming this exact directory. No recursive walk.
  bool RemoveFrom(const ScratchDirectory& parent, const char* name) const {
    struct stat status{};
    if (fstatat(parent.Get(), name, &status, AT_SYMLINK_NOFOLLOW) < 0) {
      StorageRequire(errno == ENOENT, StorageErrorCode::kIo);
      return true;
    }
    const auto expected = Describe();
    StorageRequire(S_ISDIR(status.st_mode) &&
                       status.st_dev == expected.st_dev &&
                       status.st_ino == expected.st_ino,
                   StorageErrorCode::kName);
    if (unlinkat(parent.Get(), name, AT_REMOVEDIR) == 0) {
      return true;
    }
    StorageRequire(errno == ENOTEMPTY || errno == EEXIST,
                   StorageErrorCode::kIo);
    return false;
  }

 private:
  void Reset() noexcept {
    if (IsOpen() && close(std::exchange(fd_, -1)) < 0) {
      std::terminate();
    }
  }
  int fd_ = -1;
};
#endif

class ScratchFile;

// Prepare/Register/Open/Remove/Replace/Finish are Collective, including for
// RankLocal. Path/stats queries and lease destruction are Local. Destruction
// preserves unfinished files; only explicit Finish applies the retention
// policy.
class ScratchSession {
 public:
  ScratchSession(ExecutionContext& context, Allocator allocator,
                 std::string_view root, std::string_view run_key,
                 std::string_view module_key, ScratchPolicy policy = {},
                 ScratchFaults* faults = nullptr)
      : context_(context),
        allocator_(allocator),
        resource_(allocator),
        entries_(&resource_),
        policy_(policy),
        faults_(faults) {
    context_.MatchWords(std::array<std::uint64_t, 7>{
        0x53534352, static_cast<std::uint64_t>(policy.scope),
        static_cast<std::uint64_t>(policy.retention), policy.max_files,
        policy.advisory_bytes, policy.shared_path,
        static_cast<std::uint64_t>(policy.root)});
    context_.Validate([&] {
      StorageRequire(ScratchFilesystemAvailable(),
                     StorageErrorCode::kUnavailable);
      StorageRequire(!root.empty(), StorageErrorCode::kName);
      CheckStorageName(run_key);
      CheckStorageName(module_key);
      StorageRequire(run_key.size() <= 96, StorageErrorCode::kName);
      ArrayRequire(policy.scope <= StorageScope::kShared &&
                       policy.retention <= ScratchRetention::kKeepOnFailure,
                   ArrayErrorCode::kLayout);
      ArrayRequire(policy.max_files > 0 && policy.root >= 0 &&
                       policy.root < context.Size(),
                   ArrayErrorCode::kBounds);
      ArrayRequire(policy.scope != StorageScope::kSerial || context.Size() == 1,
                   ArrayErrorCode::kLayout);
      ArrayRequire(policy.scope != StorageScope::kShared || policy.shared_path,
                   ArrayErrorCode::kLayout);
      if (policy.scope == StorageScope::kShared) {
        ArrayRequire(context.Policy().transfer_bytes >= sizeof(std::uint64_t),
                     ArrayErrorCode::kWorkspace);
      }
      (void)ArrayMultiply(policy.max_files, sizeof(Entry));
      entries_.resize(policy.max_files);
      stats_.metadata_bytes = ArrayMultiply(entries_.capacity(), sizeof(Entry));
      root_path_.Assign(root);
      module_name_.Assign(module_key);
#if (defined(__unix__) || defined(__APPLE__)) && !defined(__EMSCRIPTEN__) && \
    !defined(__wasm__)
      if (root.empty() || root.front() != '/') {
        std::array<char, 4096> cwd{};
        StorageRequire(getcwd(cwd.data(), cwd.size()) != nullptr,
                       StorageErrorCode::kIo);
        root_path_.Assign(cwd.data());
        root_path_.Component(root);
      }
      root_ = ScratchDirectory::OpenRoot(root_path_.View());
#endif
    });
    StorageMatchText(context_, run_key);
    StorageMatchText(context_, module_key);
    if (IsShared()) {
      StorageMatchText(context_, root_path_.View());
    }
    identity_ = context_.NewIdentity();
    Native([&] {
#if (defined(__unix__) || defined(__APPLE__)) && !defined(__EMSCRIPTEN__) && \
    !defined(__wasm__)
      struct statvfs space{};
      StorageRequire(fstatvfs(root_.Get(), &space) == 0, StorageErrorCode::kIo);
      const std::uint64_t blocks = space.f_bavail;
      const std::uint64_t width =
          space.f_frsize ? space.f_frsize : space.f_bsize;
      stats_.advisory_available_bytes =
          width && blocks > std::numeric_limits<std::uint64_t>::max() / width
              ? std::numeric_limits<std::uint64_t>::max()
              : blocks * width;
      ArrayRequire(stats_.advisory_available_bytes >= policy.advisory_bytes,
                   ArrayErrorCode::kWorkspace);
#endif
    });
    if (IsShared()) {
      context_.Broadcast(std::span(&stats_.advisory_available_bytes, 1),
                         policy_.root);
    }
    Native([&] {
#if (defined(__unix__) || defined(__APPLE__)) && !defined(__EMSCRIPTEN__) && \
    !defined(__wasm__)
      CheckFault(&ScratchFaults::fail_create);
      CreateRun(run_key);
#endif
    });
    if (IsShared()) {
      std::array<char, 160> name{};
      if (IsWriter()) {
        std::copy(run_name_.View().begin(), run_name_.View().end(),
                  name.begin());
      }
      context_.Broadcast(std::as_writable_bytes(std::span(name)), policy_.root);
      context_.Validate([&] { run_name_.Assign(name.data()); });
    }
    context_.Validate([&] {
#if (defined(__unix__) || defined(__APPLE__)) && !defined(__EMSCRIPTEN__) && \
    !defined(__wasm__)
      run_ = ScratchDirectory::OpenAt(root_.Get(), run_name_.CStr(), true);
#endif
      directory_path_ = root_path_;
      directory_path_.Component(run_name_.View());
      if (policy.scope == StorageScope::kRankLocal) {
        rank_name_.Assign("rank-");
        rank_name_.Number(static_cast<std::uint64_t>(context_.Rank()));
      }
    });
    Native([&] {
#if (defined(__unix__) || defined(__APPLE__)) && !defined(__EMSCRIPTEN__) && \
    !defined(__wasm__)
      const auto parent = run_.Get();
      if (policy.scope == StorageScope::kRankLocal) {
        StorageRequire(mkdirat(parent, rank_name_.CStr(), 0700) == 0,
                       StorageErrorCode::kIo);
        rank_ = ScratchDirectory::OpenAt(parent, rank_name_.CStr(), true);
      }
      StorageRequire(mkdirat(rank_.IsOpen() ? rank_.Get() : parent,
                             module_name_.CStr(), 0700) == 0,
                     StorageErrorCode::kIo);
#endif
    });
    context_.Validate([&] {
      if (policy.scope == StorageScope::kRankLocal) {
        directory_path_.Component(rank_name_.View());
      }
      directory_path_.Component(module_key);
#if (defined(__unix__) || defined(__APPLE__)) && !defined(__EMSCRIPTEN__) && \
    !defined(__wasm__)
      module_ = ScratchDirectory::OpenAt(
          rank_.IsOpen() ? rank_.Get() : run_.Get(), module_name_.CStr(), true);
#endif
    });
    context_.RetainResource();
    retained_ = true;
  }
  ScratchSession(const ScratchSession&) = delete;
  ScratchSession& operator=(const ScratchSession&) = delete;
  ~ScratchSession() {
    if (stats_.open_files) {
      std::terminate();
    }
    if (retained_) {
      context_.ReleaseResource();
    }
  }
  ScratchFileId Register(std::string_view name,
                         ScratchUse use = ScratchUse::kTemporary) {
    Enter(1);
    context_.Validate([&] {
      CheckActive();
      CheckStorageName(name);
      ArrayRequire(use <= ScratchUse::kCheckpoint, ArrayErrorCode::kLayout);
    });
    StorageMatchText(context_, name);
    context_.MatchWords(
        std::array<std::uint64_t, 1>{static_cast<std::uint64_t>(use)});
    for (std::size_t i = 0; i < stats_.registered_files; ++i) {
      if (EntryName(entries_[i]) == name) {
        context_.Require(entries_[i].use == use, ArrayErrorCode::kLayout);
        return {identity_, i, this};
      }
    }
    context_.Require(stats_.registered_files < entries_.size(),
                     ArrayErrorCode::kWorkspace);
    const auto index = stats_.registered_files;
    auto& entry = entries_[index];
    context_.Validate([&] {
      entry = Entry{};
      std::copy(name.begin(), name.end(), entry.name.begin());
      entry.path = directory_path_;
      entry.path.Component(FileName(entry).View());
      entry.use = use;
    });
    Native([&] { CheckAbsent(entry); });
    ++stats_.registered_files;
    return {identity_, index, this};
  }
#if defined(AUTOQC_USE_HDF5)
  ScratchFile Open(ScratchFileId id, HdfFileMode mode,
                   std::uint64_t generation = 0, HdfCacheLimits limits = {},
                   StorageFaults* faults = nullptr,
                   HdfBackend backend = HdfBackend::kAuto,
                   bool allow_root_streaming = false,
                   HdfFileState state = HdfFileState::kOrdinary);
#endif
  void Remove(ScratchFileId id) {
    Enter(2, id);
    context_.Validate([&] {
      auto& entry = Get(id);
      StorageRequire(!entry.leased, StorageErrorCode::kLifetime);
    });
    auto& entry = Get(id);
    if (!entry.created) {
      return;
    }
    Native([&] {
      CheckFault(&ScratchFaults::fail_cleanup);
      CheckFile(entry);
#if (defined(__unix__) || defined(__APPLE__)) && !defined(__EMSCRIPTEN__) && \
    !defined(__wasm__)
      StorageRequire(unlinkat(module_.Get(), FileName(entry).CStr(), 0) == 0,
                     StorageErrorCode::kIo);
#endif
    });
    entry.created = false;
    ++stats_.deleted_files;
  }
  // Filesystem commit only: the caller must first validate snapshot completion
  // and checked HDF5 flush/close. Never deletes the old formal file first.
  void ReplaceCheckpoint(ScratchFileId staging, ScratchFileId formal) {
    Enter(3, staging);
    context_.MatchWords(
        std::array<std::uint64_t, 2>{formal.session, formal.index});
    context_.Validate([&] {
      const auto& source = Get(staging);
      const auto& target = Get(formal);
      StorageRequire(staging != formal && source.created && !source.leased &&
                         !target.leased &&
                         target.use == ScratchUse::kCheckpoint,
                     StorageErrorCode::kLifetime);
    });
    auto& source = Get(staging);
    auto& target = Get(formal);
    Native([&] {
      CheckFile(source);
      if (target.created) {
        CheckFile(target);
      } else {
        CheckAbsent(target);
      }
      CheckFault(&ScratchFaults::fail_before_replace);
#if (defined(__unix__) || defined(__APPLE__)) && !defined(__EMSCRIPTEN__) && \
    !defined(__wasm__)
      StorageRequire(renameat(module_.Get(), FileName(source).CStr(),
                              module_.Get(), FileName(target).CStr()) == 0,
                     StorageErrorCode::kIo);
      target.device = source.device;
      target.inode = source.inode;
#endif
    });
    target.created = true;
    source.created = false;
    ++stats_.replacements;
  }
  void Finish(bool success) {
    Enter(4);
    context_.MatchWords(std::array<std::uint64_t, 1>{success});
    context_.Validate([&] {
      CheckActive();
      StorageRequire(stats_.open_files == 0, StorageErrorCode::kLifetime);
    });
    if (policy_.retention == ScratchRetention::kDelete ||
        (policy_.retention == ScratchRetention::kKeepOnFailure && success)) {
      for (std::size_t i = 0; i < stats_.registered_files; ++i) {
        if (entries_[i].use == ScratchUse::kTemporary) {
          Remove({identity_, i, this});
        }
      }
    }
    Native([&] {
#if (defined(__unix__) || defined(__APPLE__)) && !defined(__EMSCRIPTEN__) && \
    !defined(__wasm__)
      CheckFault(&ScratchFaults::fail_cleanup);
      if (module_.RemoveFrom(rank_.IsOpen() ? rank_ : run_,
                             module_name_.CStr())) {
        if (!rank_.IsOpen() || rank_.RemoveFrom(run_, rank_name_.CStr())) {
          (void)run_.RemoveFrom(root_, run_name_.CStr());
        }
      }
#endif
    });
    context_.Validate([&] {
#if (defined(__unix__) || defined(__APPLE__)) && !defined(__EMSCRIPTEN__) && \
    !defined(__wasm__)
      module_.Close();
      rank_.Close();
      run_.Close();
      root_.Close();
#endif
    });
    stats_.finished = true;
    context_.ReleaseResource();
    retained_ = false;
  }
  std::string_view Path(ScratchFileId id) const {
    return Get(id).path.View();
  }
  std::string_view Directory() const noexcept {
    return directory_path_.View();
  }
  std::string_view RunId() const noexcept {
    return run_name_.View();
  }
  const ScratchStats& Stats() const noexcept {
    return stats_;
  }
  StorageScope Scope() const noexcept {
    return policy_.scope;
  }

 private:
  friend class ScratchFile;
  friend class CheckpointPlan;
  struct Entry {
    ScratchPath path;
    std::array<char, 129> name{};
    ScratchUse use = ScratchUse::kTemporary;
    bool created = false, leased = false;
#if (defined(__unix__) || defined(__APPLE__)) && !defined(__EMSCRIPTEN__) && \
    !defined(__wasm__)
    dev_t device = 0;
    ino_t inode = 0;
#endif
  };
  static std::string_view EntryName(const Entry& entry) {
    return entry.name.data();
  }
  static ScratchPath FileName(const Entry& entry) {
    ScratchPath name;
    name.Assign(EntryName(entry));
    if (!name.View().ends_with(".chk")) {
      name.Append(".h5");
    }
    return name;
  }
  void CheckActive() const {
    context_.CheckThread();
    StorageRequire(retained_ && !stats_.finished, StorageErrorCode::kLifetime);
  }
  const Entry& Get(ScratchFileId id) const {
    CheckActive();
    StorageRequire(id.owner == this && id.session == identity_ &&
                       id.index < stats_.registered_files,
                   StorageErrorCode::kLifetime);
    return entries_[id.index];
  }
  Entry& Get(ScratchFileId id) {
    CheckActive();
    StorageRequire(id.owner == this && id.session == identity_ &&
                       id.index < stats_.registered_files,
                   StorageErrorCode::kLifetime);
    return entries_[id.index];
  }
  bool IsShared() const noexcept {
    return policy_.scope == StorageScope::kShared;
  }
  bool IsWriter() const noexcept {
    return !IsShared() || context_.Rank() == policy_.root;
  }
  void Enter(std::uint64_t operation, ScratchFileId id = {}) const {
    context_.MatchWords(std::array<std::uint64_t, 5>{
        0x53534352, identity_, operation, id.session, id.index});
  }
  template <class F>
  void Native(F&& function) {
    context_.Validate([&] {
      if (IsWriter()) {
        function();
      }
    });
  }
  void CheckFault(bool ScratchFaults::* member) {
    if (faults_ && std::exchange(faults_->*member, false)) {
      throw StorageError(StorageErrorCode::kIo);
    }
  }
  void CheckAbsent(const Entry& entry) const {
#if (defined(__unix__) || defined(__APPLE__)) && !defined(__EMSCRIPTEN__) && \
    !defined(__wasm__)
    struct stat status{};
    const auto result = fstatat(module_.Get(), FileName(entry).CStr(), &status,
                                AT_SYMLINK_NOFOLLOW);
    StorageRequire(result < 0 && errno == ENOENT, StorageErrorCode::kName);
#else
    (void)entry;
#endif
  }
  void CheckFile(const Entry& entry) const {
#if (defined(__unix__) || defined(__APPLE__)) && !defined(__EMSCRIPTEN__) && \
    !defined(__wasm__)
    struct stat status{};
    StorageRequire(fstatat(module_.Get(), FileName(entry).CStr(), &status,
                           AT_SYMLINK_NOFOLLOW) == 0,
                   StorageErrorCode::kIo);
    StorageRequire(S_ISREG(status.st_mode) && status.st_uid == geteuid() &&
                       status.st_dev == entry.device &&
                       status.st_ino == entry.inode,
                   StorageErrorCode::kName);
#else
    (void)entry;
#endif
  }
#if (defined(__unix__) || defined(__APPLE__)) && !defined(__EMSCRIPTEN__) && \
    !defined(__wasm__)
  void CreateRun(std::string_view key) {
    for (std::uint64_t attempt = 0; attempt < 4096; ++attempt) {
      run_name_.Assign(key);
      if (policy_.scope == StorageScope::kRankLocal) {
        run_name_.Append("-rank-");
        run_name_.Number(static_cast<std::uint64_t>(context_.Rank()));
      }
      if (attempt) {
        run_name_.Append("-");
        run_name_.Number(attempt);
      }
      if (mkdirat(root_.Get(), run_name_.CStr(), 0700) == 0) {
        return;
      }
      StorageRequire(errno == EEXIST, StorageErrorCode::kIo);
    }
    throw StorageError(StorageErrorCode::kName);
  }
#endif
  void Acquire(ScratchFileId id, HdfFileMode mode) {
    Enter(5, id);
    context_.MatchWords(
        std::array<std::uint64_t, 1>{static_cast<std::uint64_t>(mode)});
    context_.Validate([&] {
      const auto& entry = Get(id);
      StorageRequire(!entry.leased && (mode == HdfFileMode::kCreateExclusive
                                           ? !entry.created
                                           : entry.created),
                     StorageErrorCode::kLifetime);
    });
    Native([&] {
      const auto& entry = Get(id);
      if (mode == HdfFileMode::kCreateExclusive) {
        CheckAbsent(entry);
      } else {
        CheckFile(entry);
      }
    });
    Get(id).leased = true;
    ++stats_.open_files;
  }
  void Release(ScratchFileId id) noexcept {
    entries_[id.index].leased = false;
    --stats_.open_files;
  }
  void RecordFile(ScratchFileId id, bool created) {
    Native([&] {
#if (defined(__unix__) || defined(__APPLE__)) && !defined(__EMSCRIPTEN__) && \
    !defined(__wasm__)
      auto& entry = Get(id);
      struct stat status{};
      StorageRequire(fstatat(module_.Get(), FileName(entry).CStr(), &status,
                             AT_SYMLINK_NOFOLLOW) == 0 &&
                         S_ISREG(status.st_mode) && status.st_uid == geteuid(),
                     StorageErrorCode::kName);
      entry.device = status.st_dev;
      entry.inode = status.st_ino;
#endif
    });
    Get(id).created = true;
    if (created) {
      ++stats_.created_files;
    }
  }
  ExecutionContext& context_;
  Allocator allocator_;
  PmrResource resource_;
  std::pmr::vector<Entry> entries_;
  ScratchPolicy policy_;
  ScratchFaults* faults_;
  ScratchPath root_path_, directory_path_, run_name_, rank_name_, module_name_;
  ScratchStats stats_;
  std::uint64_t identity_ = 0;
  bool retained_ = false;
#if (defined(__unix__) || defined(__APPLE__)) && !defined(__EMSCRIPTEN__) && \
    !defined(__wasm__)
  ScratchDirectory root_, run_, rank_, module_;
#endif
};

#if defined(AUTOQC_USE_HDF5)
// The lease precedes HdfFile so a throwing file constructor releases it
// locally.
class ScratchFile {
 public:
  ScratchFile(const ScratchFile&) = delete;
  ScratchFile& operator=(const ScratchFile&) = delete;
  ~ScratchFile() = default;
  template <StorageScalar T, std::size_t rank>
  HdfDataset<T, rank> Create(std::string_view name, HdfDatasetSpec<rank> spec) {
    return file_.Create<T, rank>(name, spec);
  }
  template <StorageScalar T, std::size_t rank>
  HdfDataset<T, rank> Open(std::string_view name) {
    return file_.Open<T, rank>(name);
  }
  void Flush() {
    file_.Flush();
  }
  void Close() {
    file_.Close();
    lease_.Close();
  }
  HdfFile& File() noexcept {
    return file_;
  }

 private:
  friend class ScratchSession;
  class Lease {
   public:
    Lease(ScratchSession& session, ScratchFileId id, HdfFileMode mode)
        : session_(session), id_(id) {
      session_.Acquire(id, mode);
    }
    Lease(const Lease&) = delete;
    Lease& operator=(const Lease&) = delete;
    ~Lease() {
      Close();
    }
    void Close() noexcept {
      if (active_) {
        session_.Release(id_);
        active_ = false;
      }
    }

   private:
    ScratchSession& session_;
    ScratchFileId id_;
    bool active_ = true;
  };
  ScratchFile(ScratchSession& session, ScratchFileId id, HdfFileMode mode,
              std::uint64_t generation, HdfCacheLimits limits,
              StorageFaults* faults, HdfBackend backend,
              bool allow_root_streaming, HdfFileState state)
      : lease_(session, id, mode),
        file_(session.context_, session.allocator_, session.Path(id), mode,
              generation, limits, faults,
              {session.policy_.scope, backend, allow_root_streaming,
               session.policy_.shared_path, session.policy_.root},
              state) {
    try {
      session.RecordFile(id, mode == HdfFileMode::kCreateExclusive);
    } catch (...) {
      file_.Close();
      throw;
    }
  }
  Lease lease_;
  HdfFile file_;
};
inline ScratchFile ScratchSession::Open(
    ScratchFileId id, HdfFileMode mode, std::uint64_t generation,
    HdfCacheLimits limits, StorageFaults* faults, HdfBackend backend,
    bool allow_root_streaming, HdfFileState state) {
  return ScratchFile(*this, id, mode, generation, limits, faults, backend,
                     allow_root_streaming, state);
}
#endif

}  // namespace autoqc
#endif  // AUTOQC_SCRATCH_HPP
