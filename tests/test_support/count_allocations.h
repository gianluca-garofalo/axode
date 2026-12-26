/// @file
/// Counts allocations of memory, to test functions that promise not to allocate any.
///
/// This file replaces the allocation functions of the C library, which also serve `operator new`
/// and Eigen. Only one file of a program may include it.
#ifndef TEST_SUPPORT_COUNT_ALLOCATIONS_H_
#define TEST_SUPPORT_COUNT_ALLOCATIONS_H_

#include <atomic>
#include <cstddef>
#include <cstdlib>

// It needs the C library of GNU, and it is in conflict with the address sanitizer. The macro of GCC
// comes first, because Eigen defines a `__has_feature` that is always false for this compiler.
#if defined(__SANITIZE_ADDRESS__)
#define TEST_SUPPORT_HAS_ADDRESS_SANITIZER
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
#define TEST_SUPPORT_HAS_ADDRESS_SANITIZER
#endif
#endif

namespace test_support {

#if defined(__GLIBC__) && !defined(TEST_SUPPORT_HAS_ADDRESS_SANITIZER)
inline constexpr bool kCanCountAllocations = true;
#else
inline constexpr bool kCanCountAllocations = false;
#endif

inline std::atomic<long> allocation_count = 0;

/// Number of allocations while the function runs. It is zero if allocations cannot be counted.
template <typename Function>
[[nodiscard]] long CountAllocations(const Function& function) {
  const long before = allocation_count;
  function();
  return allocation_count - before;
}

}  // namespace test_support

#if defined(__GLIBC__) && !defined(TEST_SUPPORT_HAS_ADDRESS_SANITIZER)
// NOLINTBEGIN(*-reserved-identifier, cert-dcl37-c, cert-dcl51-cpp, misc-definitions-in-headers)
// NOLINTBEGIN(readability-identifier-naming): these are the names of the C library
extern "C" {
void* __libc_malloc(std::size_t size);
void* __libc_calloc(std::size_t nmemb, std::size_t size);
void* __libc_realloc(void* ptr, std::size_t size);

void* malloc(std::size_t size) {
  ++test_support::allocation_count;
  return __libc_malloc(size);
}
void* calloc(std::size_t nmemb, std::size_t size) {
  ++test_support::allocation_count;
  return __libc_calloc(nmemb, size);
}
void* realloc(void* ptr, std::size_t size) {
  ++test_support::allocation_count;
  return __libc_realloc(ptr, size);
}
}
// NOLINTEND(readability-identifier-naming)
// NOLINTEND(*-reserved-identifier, cert-dcl37-c, cert-dcl51-cpp, misc-definitions-in-headers)
#endif

#endif  // TEST_SUPPORT_COUNT_ALLOCATIONS_H_
