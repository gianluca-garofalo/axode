#include "control/src/closest_points.h"

#include "mechanics/tests/sample_system.h"
#include "test_support/expect_derivatives.h"
#include "test_support/is_near.h"
#include "test_support/samples.h"

#include <axode/mechanics/types.h>
#include <overdot/matrix.h>
#include <overdot/number.h>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>

namespace axode {
namespace {

using Eigen::Vector3d;
using internal::ClosestPoints;
using internal::FindClosestPoints;
using overdot::Number;
using overdot::Time;
using overdot::Value;
using test_support::ExpectEqualDerivatives;
using test_support::IsNear;
using test_support::SomeMatrix;

template <int kOrder>
using Vector = Eigen::Vector3<NumberWith<kOrder>>;

/// The points `a + s u` and `b + t w`, where `s` and `t` go from 0 to 1.
template <int kOrder>
struct Segments {
  Vector<kOrder> a, u, b, w;
};

template <int kOrder>
ClosestPoints<kOrder> Solve(const Segments<kOrder>& x) {
  return FindClosestPoints<kOrder>(x.a, x.u, x.b, x.w);
}
ClosestPoints<0> Solve(const Vector3d& a, const Vector3d& u, const Vector3d& b, const Vector3d& w) {
  return FindClosestPoints<0>(a, u, b, w);
}

template <int kOrder>
Segments<kOrder> SomeSegments(int seed) {
  const MatrixWith<kOrder> m = First<kOrder>(SomeMatrix(Time<kOrder>(0.0), 3, 4, seed));
  return {m.col(0), m.col(1), m.col(2), m.col(3)};
}

double DistanceToSegment(const Vector3d& p, const Vector3d& b, const Vector3d& w) {
  return (b + std::clamp(w.dot(p - b) / w.squaredNorm(), 0.0, 1.0) * w - p).norm();
}

/// The distance to a segment is a convex function along the other one.
double SearchDistance(const Vector3d& a, const Vector3d& u, const Vector3d& b, const Vector3d& w) {
  const auto distance_at = [&](double s) { return DistanceToSegment(a + s * u, b, w); };
  double low = 0.0;
  double high = 1.0;
  for (int i = 0; i < 100; ++i) {
    const double third = (high - low) / 3.0;
    if (distance_at(low + third) < distance_at(high - third)) {
      high -= third;
    } else {
      low += third;
    }
  }
  return distance_at(low);
}

TEST(ClosestPointsTest, AreCloserThanAllOthers) {
  for (int i = 0; i < 1000; ++i) {
    const auto x = SomeSegments<0>(i);
    const auto [p, q, are_inner] = Solve(x);
    EXPECT_LT(DistanceToSegment(p, x.a, x.u), 1e-14) << i;
    EXPECT_LT(DistanceToSegment(q, x.b, x.w), 1e-14) << i;
    EXPECT_NEAR((p - q).norm(), SearchDistance(x.a, x.u, x.b, x.w), 1e-7) << i;
  }
}

/// Expects that a point is at the same end of its segment with all derivatives, or that the
/// connection to the other point remains normal to the segment. Returns whether it is an end.
template <int kOrder>
bool ExpectOptimal(const Vector<kOrder>& p, const Vector<kOrder>& q, const Vector<kOrder>& start,
                   const Vector<kOrder>& direction) {
  const auto& u = direction;
  // The point stays on the line
  ExpectEqualDerivatives((p - start).eval().cross(u).eval(), Vector<kOrder>(Vector<kOrder>::Zero()),
                         1e-11);
  for (const Vector<kOrder>& end : {start, Vector<kOrder>(start + u)}) {
    if (IsNear(Value(p), Value(end), 1e-14)) {
      ExpectEqualDerivatives(p, end);
      return true;
    }
  }
  ExpectEqualDerivatives((p - q).eval().dot(u), Number<kOrder>(0.0), 1e-9);
  return false;
}

// Together, these conditions determine the points and all of their derivatives
TEST(ClosestPointsTest, SlideAlongTheSegmentsAndStayAtTheirEnds) {
  std::array<int, 3> count{};
  for (int i = 0; i < 200; ++i) {
    const auto x = SomeSegments<3>(i);
    const auto points = Solve(x);
    const int ends = static_cast<int>(ExpectOptimal<3>(points.a, points.b, x.a, x.u)) +
                     static_cast<int>(ExpectOptimal<3>(points.b, points.a, x.b, x.w));
    EXPECT_EQ(points.are_inner, ends == 0);
    ++count.at(static_cast<std::size_t>(ends));
  }
  EXPECT_GT(*std::ranges::min_element(count), 20);  // every case is covered
}

TEST(ClosestPointsTest, SegmentsWithoutLength) {
  const Vector3d o = Vector3d::Zero();
  const Vector3d x = Vector3d::UnitX();
  const Vector3d y = Vector3d::UnitY();
  const auto two_points = Solve(o, o, x, o);
  EXPECT_EQ(two_points.a, o);
  EXPECT_EQ(two_points.b, x);
  EXPECT_FALSE(two_points.are_inner);
  EXPECT_EQ(Solve(o, o, x - y, 4.0 * y).b, x);
  EXPECT_EQ(Solve(x - y, 4.0 * y, o, o).a, x);
  EXPECT_EQ(Solve(o, o, x + y, y).b, x + y);
}

TEST(ClosestPointsTest, OfParallelSegmentsAreInTheMiddleOfTheCommonRange) {
  const Vector3d o = Vector3d::Zero();
  const Vector3d x = Vector3d::UnitX();
  const Vector3d y = Vector3d::UnitY();
  for (const double sign : {1.0, -1.0}) {
    const Vector3d start = sign > 0.0 ? x : 4.0 * x;
    const auto overlapping = Solve(o, 2.0 * x, start + y, 3.0 * sign * x);
    EXPECT_FALSE(overlapping.are_inner);
    EXPECT_TRUE(IsNear(overlapping.a, 1.5 * x, 1e-14));
    EXPECT_TRUE(IsNear(overlapping.b, 1.5 * x + y, 1e-14));
  }
  const auto one_behind_the_other = Solve(o, x, 4.0 * x, -2.0 * x);
  EXPECT_EQ(one_behind_the_other.a, x);
  EXPECT_EQ(one_behind_the_other.b, 2.0 * x);

  // The second segment slides along the first one, so the middle of the range moves half as fast
  const auto sliding = FindClosestPoints<1>(
      overdot::Constant(o), overdot::Constant(Vector3d(2.0 * x)),
      overdot::WithDerivatives(Vector3d(x + y), x), overdot::Constant(Vector3d(3.0 * x)));
  EXPECT_TRUE(IsNear(overdot::Derivative<1>(sliding.a), 0.5 * x, 1e-14));
  EXPECT_TRUE(IsNear(overdot::Derivative<1>(sliding.b), 0.5 * x, 1e-14));
}

}  // namespace
}  // namespace axode
