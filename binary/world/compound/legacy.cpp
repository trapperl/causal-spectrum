// 168 section 8B. Start the existing byte model empty for each world.
// The training and frozen paths receive the same bytes in the same order.
#include "../world.h"
#include <charconv>
#include <iostream>
#include <memory>
#include <numeric>
#include <sstream>
#include <string_view>
#include <sys/resource.h>

namespace {
void require(bool ok) {
    if (!ok) throw std::runtime_error("invalid legacy protocol or mass");
}

std::istringstream line() {
    char buf[128];
    require(bool(std::cin.getline(buf, sizeof buf)));
    require(std::cin.gcount() == std::streamsize(std::string_view(buf).size() + 1));
    return std::istringstream(buf);
}

void finish(std::istream& in) {
    in >> std::ws;
    require(in.eof());
}

unsigned number(std::string_view s, unsigned limit, int base = 10) {
    unsigned v = 0;
    auto end = s.data() + s.size();
    auto result = std::from_chars(s.data(), end, v, base);
    require(result.ec == std::errc{} && result.ptr == end && v <= limit);
    return v;
}

unsigned field(std::istream& in, unsigned limit) {
    std::string s;
    require(bool(in >> s));
    return number(s, limit);
}

world::Dist forecast(const world::Model& model, const world::State& state) {
    auto q = model.predict(state);
    require(std::accumulate(q.begin(), q.end(), uint64_t(0)) == world::UNIT);
    return q;
}

void serve(world::Model& model) {
    bool frozen = false;
    for (;;) {
        auto in = line();
        std::string cmd, hex;
        require(bool(in >> cmd));
        if (cmd == "M") {
            finish(in);
            rusage usage{};
            require(!getrusage(RUSAGE_SELF, &usage));
            std::cout << usage.ru_maxrss << std::endl;
            continue;
        }
        if (cmd == "X" || cmd == "S") {
            finish(in);
            if (cmd == "X") return;
            std::cout << "STATS " << model.observations() << std::endl;
            continue;
        }
        require(cmd == "P" || (cmd == "T" && !frozen));
        require(bool(in >> hex) && hex.size() == 20);
        std::array<uint8_t, 10> cue{};
        for (size_t i = 0; i < cue.size(); ++i)
            cue[i] = uint8_t(number(std::string_view(hex).substr(i * 2, 2), 255, 16));
        const unsigned gap = field(in, 4096);
        const unsigned action = field(in, 255), channel = field(in, 2);
        finish(in);
        auto replay = [&](auto accept) {
            for (auto b : cue) accept(b);
            for (unsigned i = 0; i < gap; ++i) accept(uint8_t(i & 255));
            accept(uint8_t(action));
            accept(uint8_t(channel));
        };
        if (cmd == "T") {
            model.boundary();
            replay([&](uint8_t b) { model.learn(b); });
            const auto locked = forecast(model, model.state());
            std::cout << "READY" << std::endl;
            auto response = line();
            const unsigned answer = field(response, 255);
            finish(response);
            require(locked[answer] <= world::UNIT);
            model.learn(uint8_t(answer));
        } else {
            frozen = true;
            auto state = model.start();
            replay([&](uint8_t b) { model.advance(state, b); });
            const auto q = forecast(model, state);
            std::cout << 0;
            for (auto p : q) std::cout << ' ' << p;
            std::cout << std::endl;
        }
    }
}
}  // namespace

int main() {
    try {
        std::ios::sync_with_stdio(false);
        std::cin.tie(nullptr);
        std::cout.exceptions(std::ios::badbit | std::ios::failbit);
        auto model = std::make_unique<world::Model>();
        serve(*model);
        return 0;
    } catch (const std::exception&) {
        std::cerr << "legacy comparison failed\n";
        return 1;
    }
}
