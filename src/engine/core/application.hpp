#pragma once

#include <string>

namespace stardust {

    class Application {

        public:

            Application(int argc, const char* const* argv);

            Application(const Application&) = delete;
            Application& operator=(const Application&) = delete;

            int run();

        
    };

}