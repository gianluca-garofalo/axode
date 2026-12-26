#include <axode/robot/graphviz.h>
#include <axode/robot/robot_model.h>

#include <iomanip>
#include <sstream>
#include <string>

namespace axode {

std::string ToGraphviz(const RobotModel& model) {
  std::ostringstream dot;
  dot << "digraph " << std::quoted(model.name()) << " {\n";
  for (const Body& body : model.bodies()) dot << "  " << std::quoted(body.name) << ";\n";
  for (const Body& body : model.bodies().subspan(1)) {
    const std::string& leader = body.mimic.joint;
    const std::string label =
        body.joint_name + " (" +
        (leader.empty() ? std::to_string(body.joint.nv()) : "follows " + leader) + ")";
    dot << "  " << std::quoted(model.body(body.parent).name) << " -> " << std::quoted(body.name)
        << " [label=" << std::quoted(label) << "];\n";
  }
  dot << "}\n";
  return dot.str();
}

}  // namespace axode
