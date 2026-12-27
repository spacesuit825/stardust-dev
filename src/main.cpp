#include <cstdlib>
#include <exception>

#include "core/application.hpp"

int main(int argc, const char* const* argv) {
    stardust::Application app(argc, argv);
    return app.run();
}