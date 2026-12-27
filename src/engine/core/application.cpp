#include "core/application.hpp"

#include <cstdlib>
#include <exception>
#include <stdexcept>
#include <vector>
#include <iostream>

namespace stardust {

    Application::Application(int argc, const char* const* argv) {

    }

    int Application::run() {     
        std::cout << "Running...\n" << std::endl;
        return EXIT_SUCCESS;
    }

}