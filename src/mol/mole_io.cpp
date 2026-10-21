#include "mol/mole_io.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

#include "mol/basis.hpp"
#include "mol/mole.hpp"
#include "utils/allocator.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"
#include "utils/storage.hpp"

namespace autoqc {
static std::size_t InputSize(std::uint64_t value) {
  ArrayRequire(std::in_range<std::size_t>(value), ArrayErrorCode::kOverflow);
  return static_cast<std::size_t>(value);
}
template <class T>
static Buffer<T> InputBuffer(Allocator allocator, std::size_t count) {
  auto result = Buffer<T>::Create(allocator, count);
  ArrayRequire(static_cast<bool>(result), ArrayErrorCode::kWorkspace);
  return std::move(result).Value();
}
static void EncodeDigest(BasisDigest digest, std::span<std::uint64_t> words) {
  for (std::size_t i = 0; i < 4; ++i) {
    words[i] = 0;
    for (std::size_t j = 0; j < 8; ++j) {
      words[i] = (words[i] << 8) | digest[8 * i + j];
    }
  }
}
static BasisDigest DecodeDigest(std::span<const std::uint64_t> words) {
  BasisDigest digest{};
  for (std::size_t i = 0; i < digest.size(); ++i) {
    digest[i] = static_cast<std::uint8_t>(words[i / 8] >> (56 - 8 * (i % 8)));
  }
  return digest;
}

// Schema 1 binds autoqc-ao-v1 and bse-nwchem-v1. All offsets are explicit
// integer fields; no structs, padding, pointers or backend state go on wire.
struct MoleInput::Payload {
  // magic, schema, centers, bases, shells, exponents, coefficients, charge
  // bits.
  std::array<std::uint64_t, 8> header{};
  Buffer<std::uint64_t> words;
  Buffer<double> values;
  std::size_t WordCount() const {
    return ArraySizeAdd(
        8, ArraySizeAdd(ArrayMultiply(InputSize(header[2]), 4),
                        ArraySizeAdd(ArrayMultiply(InputSize(header[3]), 17),
                                     ArrayMultiply(InputSize(header[4]), 6))));
  }
  std::size_t ValueCount() const {
    return ArraySizeAdd(
        ArrayMultiply(InputSize(header[2]), 4),
        ArraySizeAdd(InputSize(header[5]), InputSize(header[6])));
  }
  std::size_t Bytes() const {
    return ArraySizeAdd(ArrayMultiply(WordCount(), sizeof(std::uint64_t)),
                        ArrayMultiply(ValueCount(), sizeof(double)));
  }
  void Allocate(Allocator allocator, std::size_t limit) {
    ArrayRequire(header[0] == 0x4151434d && header[1] == 1 && header[2] > 0 &&
                     header[3] > 0 && header[4] > 0,
                 ArrayErrorCode::kLayout);
    ArrayRequire(Bytes() <= limit, ArrayErrorCode::kWorkspace);
    words = InputBuffer<std::uint64_t>(allocator, WordCount());
    values = InputBuffer<double>(allocator, ValueCount());
  }
  static Payload Pack(MoleView input, Allocator allocator, std::size_t limit) {
    const auto identity = IdentifyMole(input);
    ArrayRequire(identity.layout == input.layout_hash &&
                     identity.state == input.state_hash,
                 ArrayErrorCode::kLayout);
    Payload result;
    auto& h = result.header;
    h = {0x4151434d,
         1,
         input.centers.size(),
         input.bases.size(),
         0,
         0,
         0,
         std::bit_cast<std::uint64_t>(input.charge)};
    for (const auto& basis : input.bases) {
      ArrayRequire(basis.identity.transform <= BasisTransform::kUncontract &&
                       IdentifyBasis(basis) == basis.identity,
                   ArrayErrorCode::kLayout);
      h[4] = ArraySizeAdd(InputSize(h[4]), basis.shells.size());
      h[5] = ArraySizeAdd(InputSize(h[5]), basis.exponents.size());
      h[6] = ArraySizeAdd(InputSize(h[6]), basis.coefficients.size());
    }
    result.Allocate(allocator, limit);
    auto w = result.words.Span();
    EncodeDigest(input.layout_hash, w.first(4));
    EncodeDigest(input.state_hash, w.subspan(4, 4));
    std::size_t wi = 8, vi = 0;
    for (std::size_t i = 0; i < input.centers.size(); ++i) {
      const auto& center = input.centers[i];
      w[wi++] = input.assignments[i].element;
      w[wi++] = input.assignments[i].basis_slot;
      w[wi++] = center.charge;
      w[wi++] = static_cast<std::uint64_t>(center.model);
      for (double x : center.position) {
        result.values.Span()[vi++] = x;
      }
      result.values.Span()[vi++] = center.zeta;
    }
    for (const auto& basis : input.bases) {
      w[wi++] = basis.shells.size();
      w[wi++] = basis.exponents.size();
      w[wi++] = basis.coefficients.size();
      w[wi++] = static_cast<std::uint64_t>(basis.representation);
      w[wi++] = static_cast<std::uint64_t>(basis.identity.transform);
      for (const auto& digest :
           {basis.identity.source_hash, basis.identity.value_hash,
            basis.identity.layout_hash}) {
        EncodeDigest(digest, w.subspan(wi, 4));
        wi += 4;
      }
      for (const auto& shell : basis.shells) {
        for (auto field :
             {static_cast<std::size_t>(shell.element),
              static_cast<std::size_t>(shell.l), shell.nprim, shell.nctr,
              shell.exponent_offset, shell.coefficient_offset}) {
          w[wi++] = field;
        }
      }
      for (auto data : {basis.exponents, basis.coefficients}) {
        std::copy(data.begin(), data.end(),
                  result.values.Span().subspan(vi).begin());
        vi += data.size();
      }
    }
    return result;
  }
};

MoleInput::MoleInput(Payload&& payload, Allocator allocator,
                     std::size_t byte_limit, ExecutionContext* context) {
  if (context != nullptr) {
    context->Validate([&] { Decode(payload, allocator, byte_limit); });
  } else {
    Decode(payload, allocator, byte_limit);
  }
}
void MoleInput::Decode(Payload& payload, Allocator allocator,
                       std::size_t byte_limit) {
  const auto atoms = InputSize(payload.header[2]);
  const auto bases = InputSize(payload.header[3]);
  const auto shells = InputSize(payload.header[4]);
  auto bytes = ArraySizeAdd(
      payload.Bytes(),
      ArraySizeAdd(
          ArrayMultiply(atoms, sizeof(CenterBasis) + sizeof(NuclearCenter)),
          ArraySizeAdd(ArrayMultiply(bases, sizeof(BasisView)),
                       ArrayMultiply(shells, sizeof(RadialShell)))));
  ArrayRequire(bytes <= byte_limit, ArrayErrorCode::kWorkspace);
  auto assignments = InputBuffer<CenterBasis>(allocator, atoms);
  auto centers = InputBuffer<NuclearCenter>(allocator, atoms);
  PmrResource resource(allocator);
  std::pmr::vector<BasisView> basis_views(bases, &resource);
  shells_ = InputBuffer<RadialShell>(allocator, shells);
  values_ = std::move(payload.values);
  auto w = payload.words.Span();
  std::size_t wi = 8, vi = 0, si = 0, exponents = 0, coefficients = 0;
  for (std::size_t i = 0; i < atoms; ++i) {
    ArrayRequire(w[wi] <= 118 && w[wi + 2] <= 118 && w[wi + 3] <= 1,
                 ArrayErrorCode::kLayout);
    assignments.Span()[i] = {static_cast<std::uint32_t>(w[wi]),
                             InputSize(w[wi + 1])};
    auto& center = centers.Span()[i];
    center.charge = static_cast<std::uint32_t>(w[wi + 2]);
    center.model = static_cast<NuclearModel>(w[wi + 3]);
    wi += 4;
    for (double& x : center.position) {
      x = values_.Span()[vi++];
    }
    center.zeta = values_.Span()[vi++];
  }
  for (auto& basis : std::span(basis_views)) {
    ArrayRequire(w.size() - wi >= 17, ArrayErrorCode::kLayout);
    const auto ns = InputSize(w[wi++]), ne = InputSize(w[wi++]),
               nc = InputSize(w[wi++]);
    ArrayRequire(w[wi] <= 1 && w[wi + 1] <= 1, ArrayErrorCode::kLayout);
    basis.representation = static_cast<AoRepresentation>(w[wi++]);
    basis.identity.transform = static_cast<BasisTransform>(w[wi++]);
    basis.identity.source_hash = DecodeDigest(w.subspan(wi, 4));
    basis.identity.value_hash = DecodeDigest(w.subspan(wi + 4, 4));
    basis.identity.layout_hash = DecodeDigest(w.subspan(wi + 8, 4));
    wi += 12;
    ArrayRequire(ns <= shells - si && ArrayMultiply(ns, 6) <= w.size() - wi &&
                     ne <= values_.Span().size() - vi &&
                     nc <= values_.Span().size() - vi - ne,
                 ArrayErrorCode::kBounds);
    auto radial = shells_.Span().subspan(si, ns);
    for (auto& shell : radial) {
      ArrayRequire(w[wi] <= 118 && w[wi + 1] <= 24, ArrayErrorCode::kLayout);
      shell = {static_cast<std::uint32_t>(w[wi]),
               static_cast<std::uint32_t>(w[wi + 1]),
               InputSize(w[wi + 2]),
               InputSize(w[wi + 3]),
               InputSize(w[wi + 4]),
               InputSize(w[wi + 5])};
      wi += 6;
    }
    basis.shells = radial;
    basis.exponents = values_.Span().subspan(vi, ne);
    basis.coefficients = values_.Span().subspan(vi + ne, nc);
    ArrayRequire(IdentifyBasis(basis) == basis.identity,
                 ArrayErrorCode::kLayout);
    si += ns;
    vi += ne + nc;
    exponents = ArraySizeAdd(exponents, ne);
    coefficients = ArraySizeAdd(coefficients, nc);
  }
  ArrayRequire(wi == w.size() && vi == values_.Span().size() && si == shells &&
                   exponents == payload.header[5] &&
                   coefficients == payload.header[6],
               ArrayErrorCode::kLayout);
  bytes = ArraySizeAdd(
      bytes,
      Mole::Plan(assignments.Span(), std::span(basis_views)).payload_bytes);
  ArrayRequire(bytes <= byte_limit, ArrayErrorCode::kWorkspace);
  molecule_.emplace(assignments.Span(), std::span(basis_views), centers.Span(),
                    std::bit_cast<std::int64_t>(payload.header[7]),
                    LengthUnit::kBohr, allocator);
  const auto restored = View();
  ArrayRequire(restored.layout_hash == DecodeDigest(w.first(4)) &&
                   restored.state_hash == DecodeDigest(w.subspan(4, 4)),
               ArrayErrorCode::kLayout);
}

MoleInput MoleInput::Broadcast(ExecutionContext& context, const MoleView* input,
                               int root, Allocator allocator,
                               std::size_t byte_limit) {
  Payload payload;
  context.MatchWords(std::array<std::uint64_t, 2>{
      0x4d4f4c42, static_cast<std::uint64_t>(root)});
  context.Validate([&] {
    ArrayRequire(root >= 0 && root < context.Size(), ArrayErrorCode::kBounds);
    ArrayRequire((context.Rank() == root) == (input != nullptr),
                 ArrayErrorCode::kLayout);
    if (input != nullptr) {
      payload = Payload::Pack(*input, allocator, byte_limit);
    }
  });
  context.Broadcast(std::span(payload.header), root);
  context.Validate([&] {
    if (context.Rank() != root) {
      payload.Allocate(allocator, byte_limit);
    }
  });
  context.Broadcast(payload.words.Span(), root);
  context.Broadcast(payload.values.Span(), root);
  return MoleInput(std::move(payload), allocator, byte_limit, &context);
}

#if defined(AUTOQC_USE_HDF5)
template <StorageScalar T, std::size_t extent>
static void WriteInputField(HdfFile& file, const char* name,
                            std::span<T, extent> values,
                            IOPlan<std::remove_const_t<T>, 1>& plan) {
  const std::array shape{values.size()};
  auto dataset = file.Create<std::remove_const_t<T>, 1>(name, {shape});
  dataset.WriteBlock({0}, NDArray<T, 1>(values, shape), plan);
  dataset.Close();
}
template <StorageScalar T, std::size_t extent>
static void ReadInputField(HdfFile& file, const char* name,
                           std::span<T, extent> values, IOPlan<T, 1>& plan) {
  auto dataset = file.Open<T, 1>(name);
  const std::array shape{values.size()};
  StorageRequire(dataset.Describe().shape == shape, StorageErrorCode::kSchema);
  dataset.ReadBlockInto({0}, NDArray<T, 1>(values, shape), plan);
  dataset.Close();
}
void MoleInput::Write(HdfFile& file, MoleView input, Allocator allocator,
                      std::size_t byte_limit, std::size_t io_bytes) {
  StorageRequire(file.Scope() == StorageScope::kSerial,
                 StorageErrorCode::kSchema);
  const auto staging = ArrayMultiply(io_bytes, 2);
  ArrayRequire(staging <= byte_limit, ArrayErrorCode::kWorkspace);
  auto payload = Payload::Pack(input, allocator, byte_limit - staging);
  IOPlan<std::uint64_t, 1> words(allocator, io_bytes);
  IOPlan<double, 1> values(allocator, io_bytes);
  WriteInputField(file, "mole_header", std::span(payload.header), words);
  WriteInputField(file, "mole_words", payload.words.Span(), words);
  WriteInputField(file, "mole_values", payload.values.Span(), values);
  file.Flush();
  std::array<std::uint64_t, 1> complete{1};
  WriteInputField(file, "mole_complete", std::span(complete), words);
  file.Flush();
}
MoleInput MoleInput::Read(HdfFile& file, Allocator allocator,
                          std::size_t byte_limit, std::size_t io_bytes) {
  StorageRequire(file.Scope() == StorageScope::kSerial,
                 StorageErrorCode::kSchema);
  const auto staging = ArrayMultiply(io_bytes, 2);
  ArrayRequire(staging <= byte_limit, ArrayErrorCode::kWorkspace);
  Payload payload;
  IOPlan<std::uint64_t, 1> words(allocator, io_bytes);
  IOPlan<double, 1> values(allocator, io_bytes);
  std::array<std::uint64_t, 1> complete{};
  ReadInputField(file, "mole_complete", std::span(complete), words);
  StorageRequire(complete[0] == 1, StorageErrorCode::kSchema);
  ReadInputField(file, "mole_header", std::span(payload.header), words);
  payload.Allocate(allocator, byte_limit - staging);
  ReadInputField(file, "mole_words", payload.words.Span(), words);
  ReadInputField(file, "mole_values", payload.values.Span(), values);
  return MoleInput(std::move(payload), allocator, byte_limit - staging,
                   nullptr);
}
#else
void MoleInput::Write(HdfFile&, MoleView, Allocator, std::size_t, std::size_t) {
  throw StorageError(StorageErrorCode::kUnavailable);
}
MoleInput MoleInput::Read(HdfFile&, Allocator, std::size_t, std::size_t) {
  throw StorageError(StorageErrorCode::kUnavailable);
}
#endif
}  // namespace autoqc
