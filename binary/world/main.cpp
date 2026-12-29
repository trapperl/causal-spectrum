#include "command.h"
int main(int argc,char** argv) try {
    std::cin.tie(nullptr);
    return world::command(argc,argv);
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
