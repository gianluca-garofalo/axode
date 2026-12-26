/// @file
/// A check that a program and the library agree about the matrices of Eigen.
#ifndef AXODE_MECHANICS_INTERNAL_BINARY_COMPATIBILITY_H_
#define AXODE_MECHANICS_INTERNAL_BINARY_COMPATIBILITY_H_

#include <Eigen/Core>

namespace axode::internal {

/// If the linker does not find this function, the program was compiled with another version of
/// Eigen than Axode, or with other flags for the compiler. The numbers are the ones of the
/// program. Use the same headers and the same flags for both, for example `-march=native`, `-mavx`
/// or `-fsanitize=address`.
///
/// Eigen aligns matrices to 16, 32 or 64 bytes, depending on the instructions that the compiler may
/// use. With other flags, a robot model would have another layout in the program than in the
/// library, and the program would read and write in the wrong places. The same happens if only one
/// of them defines `EIGEN_DEFAULT_TO_ROW_MAJOR` or `EIGEN_DEFAULT_DENSE_INDEX_TYPE`, as described
/// in https://gitlab.com/libeigen/eigen/-/issues/422. Another version of Eigen, or a sanitizer, can
/// also change how memory is allocated. The program could then not release a matrix that comes from
/// the library. That is why the library defines this function only for its own numbers.
template <int kEigenWorld, int kEigenMajor, int kEigenMinor, int kStaticAlignment, int kAlignment,
          int kMallocAligns, int kStorageOrder, int kIndexSize>
void CompileYourProgramWithTheSameEigenAndCompilerFlagsAsAxode();

/// To be called by the functions that a program has to begin with: those that return a robot model,
/// and the constructors of the types that take the place of one. All of them have to be inlined, so
/// that the check belongs to the code of the program.
EIGEN_ALWAYS_INLINE void CheckBinaryCompatibility() {
  CompileYourProgramWithTheSameEigenAndCompilerFlagsAsAxode<
      EIGEN_WORLD_VERSION, EIGEN_MAJOR_VERSION, EIGEN_MINOR_VERSION, EIGEN_MAX_STATIC_ALIGN_BYTES,
      EIGEN_MAX_ALIGN_BYTES, EIGEN_MALLOC_ALREADY_ALIGNED,
      EIGEN_DEFAULT_MATRIX_STORAGE_ORDER_OPTION, int{sizeof(Eigen::Index)}>();
}

}  // namespace axode::internal

#endif  // AXODE_MECHANICS_INTERNAL_BINARY_COMPATIBILITY_H_
