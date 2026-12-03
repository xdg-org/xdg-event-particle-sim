#ifndef PARTICLE_SIM_BOUNDARY_CONDITIONS_H
#define PARTICLE_SIM_BOUNDARY_CONDITIONS_H

#include <cstddef>
#include <string>
#include <vector>

#include "xdg/error.h"
#include "xdg/mesh_manager_interface.h"

namespace particle_sim {

enum class BoundaryCondition : int {
  UNSET = -1,
  TRANSMISSION = 0, // Cross into the next volume
  VACUUM = 1,       // Kill particle on crossing
  REFLECTIVE = 2    // Reflect particle using the surface normal
};

inline BoundaryCondition
parse_boundary_condition(const std::string& value, xdg::MeshID surface)
{
  if (value == "transmission") {
    return BoundaryCondition::TRANSMISSION;
  }
  if (value == "vacuum") {
    return BoundaryCondition::VACUUM;
  }
  if (value == "reflecting" || value == "reflective") {
    return BoundaryCondition::REFLECTIVE;
  }

  fatal_error("Unsupported boundary condition '{}' on surface {}", value, surface);
  return BoundaryCondition::UNSET;
}

inline std::vector<BoundaryCondition>
make_surface_boundary_condition_table(const xdg::MeshManager& mesh_manager)
{
  std::vector<BoundaryCondition> boundary_conditions(
    static_cast<std::size_t>(mesh_manager.next_surface_id()),
    BoundaryCondition::UNSET);

  for (const xdg::MeshID surface : mesh_manager.surfaces()) {
    const auto property = mesh_manager.get_surface_property(
      surface, xdg::PropertyType::BOUNDARY_CONDITION);
    boundary_conditions.at(static_cast<std::size_t>(surface)) =
      parse_boundary_condition(property.value, surface);
  }

  return boundary_conditions;
}

} // namespace particle_sim

#endif // PARTICLE_SIM_BOUNDARY_CONDITIONS_H
