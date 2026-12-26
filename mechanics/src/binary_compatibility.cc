#include <axode/mechanics/internal/binary_compatibility.h>

#include <Eigen/Core>

namespace axode::internal {

template <int kEigenWorld, int kEigenMajor, int kEigenMinor, int kStaticAlignment, int kAlignment,
          int kMallocAligns>
void CompileYourProgramWithTheSameEigenAndCompilerFlagsAsAxode() {}

// Nothing but its own numbers, so that the linker finds out if a program differs
template void CompileYourProgramWithTheSameEigenAndCompilerFlagsAsAxode<
    EIGEN_WORLD_VERSION, EIGEN_MAJOR_VERSION, EIGEN_MINOR_VERSION, EIGEN_MAX_STATIC_ALIGN_BYTES,
    EIGEN_MAX_ALIGN_BYTES, EIGEN_MALLOC_ALREADY_ALIGNED>();

}  // namespace axode::internal
