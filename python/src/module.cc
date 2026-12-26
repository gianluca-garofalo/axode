#include "python/src/module.h"

#include "python/src/arguments.h"

#include <axode/robot/robot_builder.h>
#include <overdot/python/messages.h>

#include <nanobind/nanobind.h>

#include <stdexcept>

NB_MODULE(_axode, m) {
  m.doc() = "The part of the package that is written in C++.";
  m.attr("__version__") = AXODE_VERSION;
  overdot::python::ImportOverdot();
  axode::python::AddSpatial(m);
  axode::python::AddModels(m);
  axode::python::AddUrdf(m);
  axode::python::AddMechanics(m);
  axode::python::AddKinematics(m);
  axode::python::AddConfigurations(m);
  axode::python::AddDynamics(m);
  axode::python::AddTasks(m);
  axode::python::AddConstraints(m);
  axode::python::AddCollisionAvoidance(m);
  axode::python::AddControlLaws(m);
  axode::python::AddEnergies(m);
  axode::python::AddElasticJoints(m);
  axode::python::AddSteeredWheels(m);

  overdot::python::NamesInPython names;
  names.Add(m);
  names.Add(nanobind::module_::import_("overdot"));
  overdot::python::TranslateErrors<std::invalid_argument>(PyExc_ValueError, names);
  overdot::python::TranslateErrors<axode::ModelError>(m.attr("ModelError"), names);
  overdot::python::TranslateErrors<axode::python::SingularityError>(m.attr("SingularityError"),
                                                                    names);
}
