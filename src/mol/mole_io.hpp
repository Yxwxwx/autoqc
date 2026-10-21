#ifndef AUTOQC_MOL_MOLE_IO_HPP
#define AUTOQC_MOL_MOLE_IO_HPP

#include <cstddef>
#include <optional>

#include "mol/mole.hpp"

namespace autoqc {
class ExecutionContext;
class HdfFile;

// Owns a complete immutable input, including radial data. The allocator must
// outlive this object; views and numerical plans must die before it.
class MoleInput {
 public:
  MoleInput(const MoleInput&) = delete;
  MoleInput& operator=(const MoleInput&) = delete;
  ~MoleInput() = default;
  MoleView View() const& {
    return molecule_->View();
  }
  MoleView View() const&& = delete;

  // Collective, FUNNELED. Only root supplies input; other ranks pass nullptr.
  // The caller parses on root inside context.Validate before entering here.
  static MoleInput Broadcast(ExecutionContext& context, const MoleView* input,
                             int root, Allocator allocator,
                             std::size_t byte_limit);
  // Explicit serial-file operations. A caller may read on one rank then
  // Broadcast. Names mole_header/words/values/complete are reserved in file.
  // byte_limit covers this operation's controlled payload and staging, not
  // the caller's file/context or opaque HDF5 allocations/cache.
  static void Write(HdfFile& file, MoleView input, Allocator allocator,
                    std::size_t byte_limit, std::size_t io_bytes);
  static MoleInput Read(HdfFile& file, Allocator allocator,
                        std::size_t byte_limit, std::size_t io_bytes);

 private:
  struct Payload;
  MoleInput(Payload&& payload, Allocator allocator, std::size_t byte_limit,
            ExecutionContext* context);
  void Decode(Payload& payload, Allocator allocator, std::size_t byte_limit);
  Buffer<double> values_;
  Buffer<RadialShell> shells_;
  std::optional<Mole> molecule_;
};
}  // namespace autoqc
#endif
