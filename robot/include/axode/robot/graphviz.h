/// @file
/// Diagrams of robots.
#ifndef AXODE_ROBOT_GRAPHVIZ_H_
#define AXODE_ROBOT_GRAPHVIZ_H_

#include <axode/robot/robot_model.h>

#include <string>

namespace axode {

/// Description of the tree of bodies in the language DOT of Graphviz. The command
/// `dot -Tsvg robot.dot > robot.svg` turns it into a drawing.
///
/// Every arrow leads from a body to one that it carries. Its label is the name of the joint and
/// its number of degrees of freedom, or the name of the joint that it follows.
[[nodiscard]] std::string ToGraphviz(const RobotModel& model);

}  // namespace axode

#endif  // AXODE_ROBOT_GRAPHVIZ_H_
