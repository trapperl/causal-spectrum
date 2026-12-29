#include "swap162_io.h"
#include <algorithm>

int main(int argc,char** argv) try {
    using namespace s162;
    streams();
    if (argc!=2) return 2;
    int n=std::stoi(argv[1]);
    if (std::find(std::begin(lengths),std::end(lengths),n)==std::end(lengths)) return 2;
    Tape t{};
    Pipe<false>().tape(t,n);
    end_input();
    Pipe<true> out;
    Result r=learn(t,n,false);
    out.packet(r);
    if (n==24576) {
        auto b=compile_decoder(t.d,r);
        out.blob(b);
    }
    Result control=learn(t,n,true);
    out.packet(control);
    std::cout.flush();
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
