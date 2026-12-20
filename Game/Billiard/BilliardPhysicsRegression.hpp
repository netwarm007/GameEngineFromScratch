#pragma once

#include <filesystem>
#include <map>
#include <string>

#include "AppDescriptor.hpp"
#include "geommath.hpp"

namespace My {

// The physics-regression driver that historically lived inside Billiard's
// main, now driven through the engine's AppDescriptor hooks so the
// application entry point is a description only.
//
// PrepareCommandLine owns "-physicsRegression <dir>" parsing plus marker
// cleanup. OnFrame runs the frame-indexed checks: the pre-loop camera check
// (frameIndex -1), baseline positions and the shot at frame 60, thresholds
// and the marker at frame 180, then the wait for the external capture
// completion on Linux. Failures return the process exit code; the runner
// quits the application on a nonzero result.
class BilliardPhysicsRegression {
   public:
    int PrepareCommandLine(int argc, char** argv);
    int OnFrame(AppFrameContext& context);

   private:
    std::filesystem::path m_Directory;
    int m_Frame = 0;
    int m_Result = 1;
    std::map<std::string, Vector3f> m_InitialPositions;
    float m_CueDisplacement = 0.0f;
    float m_OtherDisplacement = 0.0f;
};

}  // namespace My
