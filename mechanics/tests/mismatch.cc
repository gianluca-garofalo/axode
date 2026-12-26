// A program that must not link, because its matrices are aligned or allocated in another way than
// those of the library. See internal/binary_compatibility.h.
#ifdef ALIGNMENT
#define EIGEN_MAX_ALIGN_BYTES 128
#define EIGEN_MAX_STATIC_ALIGN_BYTES 128
#endif

#include <Eigen/Core>  // NOLINT: finds out how the library allocates memory

#ifdef ALLOCATION
constexpr bool kMallocAligns = EIGEN_MALLOC_ALREADY_ALIGNED != 0;
#undef EIGEN_MALLOC_ALREADY_ALIGNED
#define EIGEN_MALLOC_ALREADY_ALIGNED (kMallocAligns ? 0 : 1)
#endif

#include HEADER

int main() { (void)axode::OBJECT; }
