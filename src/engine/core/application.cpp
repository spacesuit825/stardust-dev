#include "core/application.hpp"

#include <cstdlib>
#include <exception>
#include <stdexcept>
#include <vector>

namespace stardust {

    Application::Application(int argc, const char* const* argv) {


        run();

    }

    Application::run() {     
        std::print("Running...\n");
    }

}